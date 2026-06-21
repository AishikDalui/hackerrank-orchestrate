"""Conservative local retrieval and persistent inference cache."""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
from collections import Counter
from pathlib import Path

import pandas as pd
from PIL import Image

from config import DATASET_DIR, SAMPLE_CLAIMS_CSV


RESULT_FIELDS = (
    "evidence_standard_met", "evidence_standard_met_reason", "risk_flags",
    "issue_type", "object_part", "claim_status", "claim_status_justification",
    "supporting_image_ids", "valid_image", "severity",
)


def _normalise_text(value: str) -> str:
    return " ".join(re.findall(r"\w+", str(value).lower(), flags=re.UNICODE))


def _features(value: str) -> Counter:
    """Word and character n-gram features for multilingual short claims."""
    text = _normalise_text(value)
    words = text.split()
    features = Counter(f"w:{word}" for word in words)
    features.update(f"b:{a}_{b}" for a, b in zip(words, words[1:]))
    compact = text.replace(" ", "_")
    features.update(f"c:{compact[i:i + 4]}" for i in range(max(0, len(compact) - 3)))
    return features


def _tfidf_cosine(left: str, right: str) -> float:
    a, b = _features(left), _features(right)
    if not a or not b:
        return 0.0
    all_terms = set(a) | set(b)
    va, vb = {}, {}
    for term in all_terms:
        document_count = int(term in a) + int(term in b)
        idf = math.log(3 / (document_count + 1)) + 1
        va[term] = (1 + math.log(a[term])) * idf if a[term] else 0.0
        vb[term] = (1 + math.log(b[term])) * idf if b[term] else 0.0
    dot = sum(va[t] * vb[t] for t in all_terms)
    na = math.sqrt(sum(v * v for v in va.values()))
    nb = math.sqrt(sum(v * v for v in vb.values()))
    return dot / (na * nb) if na and nb else 0.0


def _dhash(path: Path) -> int:
    with Image.open(path) as image:
        resized = image.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
        getter = getattr(resized, "get_flattened_data", resized.getdata)
        pixels = list(getter())
    value = 0
    for row in range(8):
        for col in range(8):
            value = (value << 1) | int(pixels[row * 9 + col] > pixels[row * 9 + col + 1])
    return value


def _image_similarity(left: list[int], right: list[int]) -> float:
    if not left or not right:
        return 0.0

    def directed(source: list[int], target: list[int]) -> float:
        return sum(max(1 - ((value ^ candidate).bit_count() / 64) for candidate in target) for value in source) / len(source)

    similarity = (directed(left, right) + directed(right, left)) / 2
    count_penalty = min(len(left), len(right)) / max(len(left), len(right))
    return similarity * (0.85 + 0.15 * count_penalty)


def resolve_images(image_paths: list[str], base_dir: Path = DATASET_DIR) -> list[Path]:
    return [base_dir / path for path in image_paths if (base_dir / path).is_file()]


def claim_fingerprint(claim_object: str, user_claim: str, image_paths: list[str]) -> str:
    """Hash normalized claim semantics and exact image bytes, excluding user ID."""
    digest = hashlib.sha256()
    digest.update(b"claim-cache-v1\0")
    digest.update(claim_object.strip().lower().encode())
    digest.update(b"\0")
    digest.update(_normalise_text(user_claim).encode())
    for path in resolve_images(image_paths):
        digest.update(b"\0image\0")
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


class InferenceCache:
    """SQLite store for exact repeat requests."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(self.path)
        self.connection.execute(
            """CREATE TABLE IF NOT EXISTS predictions (
                fingerprint TEXT PRIMARY KEY,
                result_json TEXT NOT NULL,
                source TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )"""
        )
        self.connection.commit()

    def get(self, fingerprint: str) -> dict | None:
        row = self.connection.execute(
            "SELECT result_json FROM predictions WHERE fingerprint = ?", (fingerprint,)
        ).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, fingerprint: str, result: dict, source: str) -> None:
        self.connection.execute(
            "INSERT OR REPLACE INTO predictions(fingerprint, result_json, source) VALUES (?, ?, ?)",
            (fingerprint, json.dumps(result, sort_keys=True), source),
        )
        self.connection.commit()

    def close(self) -> None:
        self.connection.close()


class LocalKNNJudge:
    """Dependency-free 1-NN gate over labelled text and perceptual hashes."""

    def __init__(self, sample_path: Path = SAMPLE_CLAIMS_CSV,
                 min_text_similarity: float = 0.88,
                 min_image_similarity: float = 0.95,
                 min_combined_similarity: float = 0.92,
                 min_margin: float = 0.04):
        self.thresholds = (min_text_similarity, min_image_similarity, min_combined_similarity, min_margin)
        self.records = []
        for row in pd.read_csv(sample_path).to_dict("records"):
            paths = [part.strip() for part in str(row["image_paths"]).split(";") if part.strip()]
            resolved = resolve_images(paths)
            if resolved:
                self.records.append({
                    "claim_object": str(row["claim_object"]),
                    "user_claim": str(row["user_claim"]),
                    "image_hashes": [_dhash(path) for path in resolved],
                    "result": {field: row[field] for field in RESULT_FIELDS},
                })

    def predict(self, claim_object: str, user_claim: str, image_paths: list[str]) -> tuple[dict | None, dict]:
        query_paths = resolve_images(image_paths)
        if not query_paths:
            return None, {"reason": "no_readable_images"}
        query_hashes = [_dhash(path) for path in query_paths]
        candidates = []
        for record in self.records:
            if record["claim_object"] != claim_object:
                continue
            text_score = _tfidf_cosine(user_claim, record["user_claim"])
            image_score = _image_similarity(query_hashes, record["image_hashes"])
            combined = 0.45 * text_score + 0.55 * image_score
            candidates.append((combined, text_score, image_score, record))
        candidates.sort(key=lambda item: item[0], reverse=True)
        if not candidates:
            return None, {"reason": "no_same_object_neighbour"}
        best = candidates[0]
        second_score = candidates[1][0] if len(candidates) > 1 else 0.0
        min_text, min_image, min_combined, min_margin = self.thresholds
        accepted = (best[1] >= min_text and best[2] >= min_image and
                    best[0] >= min_combined and best[0] - second_score >= min_margin)
        metadata = {
            "reason": "accepted" if accepted else "below_confidence_gate",
            "combined_similarity": round(best[0], 4),
            "text_similarity": round(best[1], 4),
            "image_similarity": round(best[2], 4),
            "margin": round(best[0] - second_score, 4),
        }
        return (dict(best[3]["result"]), metadata) if accepted else (None, metadata)
