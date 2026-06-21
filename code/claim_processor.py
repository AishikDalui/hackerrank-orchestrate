"""
Main orchestrator for the damage claim verification pipeline.

Loads data, processes each claim row through the VLM pipeline,
validates outputs, and writes results.
"""

import csv
import json
import logging
import time
from pathlib import Path

import pandas as pd

from config import (
    CACHE_DB,
    DATASET_DIR,
    USER_HISTORY_CSV,
    EVIDENCE_REQUIREMENTS_CSV,
    ALLOWED_CLAIM_STATUS,
    ALLOWED_ISSUE_TYPES,
    ALLOWED_OBJECT_PARTS,
    ALLOWED_RISK_FLAGS,
    ALLOWED_SEVERITY,
    OUTPUT_COLUMNS,
    REQUEST_DELAY,
)
from local_retrieval import InferenceCache, LocalKNNJudge, claim_fingerprint
from vlm_client import VLMClient, get_image_id
from prompt_builder import build_system_prompt, build_user_message

logger = logging.getLogger(__name__)


class ClaimProcessor:
    """Processes damage claims through the VLM pipeline."""

    def __init__(self, *, use_cache: bool = True, use_local: bool = True,
                 local_only: bool = False, cache_path: Path = CACHE_DB,
                 vlm_factory=VLMClient):
        self.vlm = None
        self._vlm_factory = vlm_factory
        self.local_only = local_only
        self.cache = InferenceCache(cache_path) if use_cache else None
        self.local_judge = LocalKNNJudge() if use_local else None
        self.route_stats = {"exact_cache_hits": 0, "local_model_hits": 0, "local_misses": 0}
        self.user_history = self._load_user_history()
        self.evidence_requirements = self._load_evidence_requirements()

    def _get_vlm(self):
        """Initialize the paid API client only after both local routes miss."""
        if self.vlm is None:
            self.vlm = self._vlm_factory()
        return self.vlm

    def _load_user_history(self) -> dict:
        """Load user history into a dict keyed by user_id."""
        df = pd.read_csv(USER_HISTORY_CSV)
        history = {}
        for _, row in df.iterrows():
            history[row["user_id"]] = row.to_dict()
        logger.info(f"Loaded user history for {len(history)} users")
        return history

    def _load_evidence_requirements(self) -> list[dict]:
        """Load evidence requirements as a list of dicts."""
        df = pd.read_csv(EVIDENCE_REQUIREMENTS_CSV)
        reqs = df.to_dict("records")
        logger.info(f"Loaded {len(reqs)} evidence requirements")
        return reqs

    def _get_relevant_requirements(self, claim_object: str) -> list[dict]:
        """Get evidence requirements relevant to this claim object."""
        return [
            req for req in self.evidence_requirements
            if req["claim_object"] in (claim_object, "all")
        ]

    def process_claim(self, row: dict, row_index: int) -> dict:
        """
        Process a single claim row through the VLM pipeline.

        Args:
            row: Dict with keys: user_id, image_paths, user_claim, claim_object
            row_index: Index for logging

        Returns:
            Dict with all output columns
        """
        user_id = row["user_id"]
        image_paths_str = row["image_paths"]
        user_claim = row["user_claim"]
        claim_object = row["claim_object"]

        # Parse image paths
        image_paths = [p.strip() for p in image_paths_str.split(";") if p.strip()]

        logger.info(
            f"[{row_index}] Processing claim: user={user_id}, "
            f"object={claim_object}, images={len(image_paths)}"
        )

        # Get context
        user_hist = self.user_history.get(user_id, None)
        relevant_reqs = self._get_relevant_requirements(claim_object)

        history_signature = str(user_hist.get("history_flags", "none")) if user_hist else "none"
        fingerprint = claim_fingerprint(
            claim_object, f"{user_claim}\n[history_flags={history_signature}]", image_paths
        )

        # Route 1: exact request cache. No image encoding and no API client needed.
        if self.cache:
            cached = self.cache.get(fingerprint)
            if cached is not None:
                self.route_stats["exact_cache_hits"] += 1
                logger.info(f"[{row_index}] Route: exact cache")
                return self._build_output(row, self._validate_result(cached, claim_object, image_paths))

        # Route 2: conservative local nearest-neighbour gate.
        result = None
        if self.local_judge:
            result, metadata = self.local_judge.predict(claim_object, user_claim, image_paths)
            if result is not None:
                self.route_stats["local_model_hits"] += 1
                result = self._apply_history_flags(result, user_hist)
                logger.info(f"[{row_index}] Route: local model ({metadata})")
                result = self._validate_result(result, claim_object, image_paths)
                if self.cache:
                    self.cache.put(fingerprint, result, "local_knn")
                return self._build_output(row, result)
            self.route_stats["local_misses"] += 1
            logger.debug(f"[{row_index}] Local model miss: {metadata}")

        if self.local_only:
            result = self._fallback_result(
                "No sufficiently similar local example was found; API use is disabled."
            )
            return self._build_output(row, self._validate_result(result, claim_object, image_paths))

        # Build prompts
        system_prompt = build_system_prompt(
            claim_object=claim_object,
            evidence_requirements=relevant_reqs,
            user_history=user_hist,
        )

        user_content, num_images = build_user_message(
            user_claim=user_claim,
            image_paths=image_paths,
            base_dir=str(DATASET_DIR),
        )

        # Call VLM
        api_succeeded = False
        try:
            result = self._get_vlm().analyze_claim(
                system_prompt=system_prompt,
                user_content=user_content,
                num_images=num_images,
            )
            api_succeeded = True
        except Exception as e:
            logger.error(f"[{row_index}] VLM call failed: {e}")
            result = self._fallback_result()

        # Validate and normalize the result
        result = self._validate_result(result, claim_object, image_paths)

        # Never persist a transient API/system-error fallback.
        if self.cache and api_succeeded:
            self.cache.put(fingerprint, result, "vlm")

        return self._build_output(row, result)

    def _build_output(self, row: dict, result: dict) -> dict:
        """Merge a validated decision with the original required input fields."""
        output = {
            "user_id": row["user_id"],
            "image_paths": row["image_paths"],
            "user_claim": row["user_claim"],
            "claim_object": row["claim_object"],
            "evidence_standard_met": str(result.get("evidence_standard_met", False)).lower(),
            "evidence_standard_met_reason": result.get("evidence_standard_met_reason", "Unable to process"),
            "risk_flags": result.get("risk_flags", "none"),
            "issue_type": result.get("issue_type", "unknown"),
            "object_part": result.get("object_part", "unknown"),
            "claim_status": result.get("claim_status", "not_enough_information"),
            "claim_status_justification": result.get("claim_status_justification", "Processing error"),
            "supporting_image_ids": result.get("supporting_image_ids", "none"),
            "valid_image": str(result.get("valid_image", False)).lower(),
            "severity": result.get("severity", "unknown"),
        }

        logger.info(
            f"Result: status={output['claim_status']}, "
            f"issue={output['issue_type']}, part={output['object_part']}, "
            f"severity={output['severity']}"
        )

        return output

    @staticmethod
    def _apply_history_flags(result: dict, user_history: dict | None) -> dict:
        """Do not transfer one neighbour's user-risk flags to another user."""
        result = dict(result)
        raw = str(result.get("risk_flags", "none"))
        flags = [flag for flag in raw.split(";") if flag not in {
            "none", "user_history_risk", "manual_review_required"
        }]
        history_flags = str((user_history or {}).get("history_flags", "none"))
        flags.extend(flag for flag in history_flags.split(";") if flag != "none")
        if "user_history_risk" in flags and "manual_review_required" not in flags:
            flags.append("manual_review_required")
        result["risk_flags"] = ";".join(dict.fromkeys(flags)) if flags else "none"
        return result

    def _validate_result(self, result: dict, claim_object: str, image_paths: list[str]) -> dict:
        """Validate and normalize VLM output to allowed values."""
        validated = dict(result)

        # Normalize booleans
        for bool_field in ("evidence_standard_met", "valid_image"):
            val = validated.get(bool_field)
            if isinstance(val, str):
                validated[bool_field] = val.lower() in ("true", "1", "yes")
            elif val in (True, False):
                validated[bool_field] = bool(val)
            else:
                validated[bool_field] = False

        # Validate claim_status
        cs = validated.get("claim_status", "").lower().strip()
        if cs not in ALLOWED_CLAIM_STATUS:
            validated["claim_status"] = "not_enough_information"
        else:
            validated["claim_status"] = cs

        # Validate issue_type
        it = validated.get("issue_type", "").lower().strip()
        if it not in ALLOWED_ISSUE_TYPES:
            validated["issue_type"] = "unknown"
        else:
            validated["issue_type"] = it

        # Validate object_part
        op = validated.get("object_part", "").lower().strip()
        allowed_parts = ALLOWED_OBJECT_PARTS.get(claim_object, [])
        if op not in allowed_parts:
            validated["object_part"] = "unknown"
        else:
            validated["object_part"] = op

        # Validate severity
        sev = validated.get("severity", "").lower().strip()
        if sev not in ALLOWED_SEVERITY:
            validated["severity"] = "unknown"
        else:
            validated["severity"] = sev

        # Validate risk_flags
        rf = validated.get("risk_flags", "none")
        if isinstance(rf, list):
            rf = ";".join(rf)
        rf = str(rf).strip()
        if rf:
            flags = [f.strip() for f in rf.split(";") if f.strip()]
            valid_flags = [f for f in flags if f in ALLOWED_RISK_FLAGS]
            validated["risk_flags"] = ";".join(valid_flags) if valid_flags else "none"
        else:
            validated["risk_flags"] = "none"

        # Validate supporting_image_ids
        sid = validated.get("supporting_image_ids", "none")
        if isinstance(sid, list):
            sid = ";".join(str(s) for s in sid)
        sid = str(sid).strip()
        if sid.lower() == "none" or not sid:
            validated["supporting_image_ids"] = "none"
        else:
            # Validate each ID is a real image ID from the submitted set
            valid_ids = {get_image_id(p) for p in image_paths}
            claimed_ids = [i.strip() for i in sid.split(";") if i.strip()]
            valid_claimed = [i for i in claimed_ids if i in valid_ids]
            validated["supporting_image_ids"] = ";".join(valid_claimed) if valid_claimed else "none"

        return validated

    def _fallback_result(self, reason: str = "Unable to process the claim due to a system error.") -> dict:
        """Return a safe fallback result when VLM fails."""
        return {
            "evidence_standard_met": False,
            "evidence_standard_met_reason": reason,
            "risk_flags": "manual_review_required",
            "issue_type": "unknown",
            "object_part": "unknown",
            "claim_status": "not_enough_information",
            "claim_status_justification": f"{reason} Manual review required.",
            "supporting_image_ids": "none",
            "valid_image": False,
            "severity": "unknown",
        }

    def process_csv(self, input_path: str | Path, output_path: str | Path) -> list[dict]:
        """
        Process all claims from an input CSV and write results to output CSV.

        Args:
            input_path: Path to input CSV (claims.csv or sample_claims.csv)
            output_path: Path to write output CSV

        Returns:
            List of output dicts
        """
        input_path = Path(input_path)
        output_path = Path(output_path)

        logger.info(f"Reading claims from: {input_path}")
        df = pd.read_csv(input_path)
        logger.info(f"Loaded {len(df)} claims")

        results = []
        start_time = time.time()

        for idx, row in df.iterrows():
            calls_before = self.vlm.tracker.total_calls if self.vlm else 0
            row_dict = row.to_dict()
            result = self.process_claim(row_dict, idx + 1)
            results.append(result)

            # Delay only after a paid API call, never after local/cache routes.
            calls_after = self.vlm.tracker.total_calls if self.vlm else 0
            if idx < len(df) - 1 and calls_after > calls_before:
                time.sleep(REQUEST_DELAY)

        elapsed = time.time() - start_time
        logger.info(f"Processed {len(results)} claims in {elapsed:.1f}s")

        # Write output CSV
        output_path.parent.mkdir(parents=True, exist_ok=True)
        out_df = pd.DataFrame(results, columns=OUTPUT_COLUMNS)
        out_df.to_csv(output_path, index=False, quoting=csv.QUOTE_ALL)
        logger.info(f"Output written to: {output_path}")

        # Print token usage summary
        summary = self.stats_summary()
        logger.info(f"API Usage Summary: {json.dumps(summary, indent=2)}")

        return results

    def stats_summary(self) -> dict:
        api = self.vlm.tracker.summary() if self.vlm else {
            "total_calls": 0, "total_input_tokens": 0, "total_output_tokens": 0,
            "total_images": 0, "estimated_cost_usd": 0.0,
        }
        return {**api, **self.route_stats}
