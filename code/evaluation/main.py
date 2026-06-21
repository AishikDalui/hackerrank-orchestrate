#!/usr/bin/env python3
"""
Evaluation script for the damage claim verification system.

Runs the pipeline on dataset/sample_claims.csv (which has expected outputs)
and computes per-field accuracy metrics.

Usage:
    python evaluation/main.py
    python evaluation/main.py --verbose
"""

import argparse
import csv
import json
import logging
import sys
from pathlib import Path

# Ensure code/ is on the path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv

# Load .env
load_dotenv(Path(__file__).resolve().parent.parent / ".env")
load_dotenv(Path(__file__).resolve().parent.parent.parent / ".env")

import pandas as pd

from config import SAMPLE_CLAIMS_CSV, DATASET_DIR, OUTPUT_COLUMNS
from claim_processor import ClaimProcessor

logger = logging.getLogger(__name__)


def compute_exact_match(predicted: list[str], expected: list[str], field_name: str) -> dict:
    """Compute exact match accuracy for a single field."""
    correct = sum(1 for p, e in zip(predicted, expected) if str(p).strip().lower() == str(e).strip().lower())
    total = len(expected)
    accuracy = correct / total if total > 0 else 0

    # Find mismatches for debugging
    mismatches = []
    for i, (p, e) in enumerate(zip(predicted, expected)):
        if str(p).strip().lower() != str(e).strip().lower():
            mismatches.append({
                "row": i + 1,
                "predicted": str(p).strip(),
                "expected": str(e).strip(),
            })

    return {
        "field": field_name,
        "accuracy": round(accuracy, 4),
        "correct": correct,
        "total": total,
        "mismatches": mismatches,
    }


def compute_set_f1(predicted: list[str], expected: list[str], field_name: str) -> dict:
    """Compute set-based F1 for semicolon-separated multi-value fields."""
    total_f1 = 0
    mismatches = []

    for i, (p, e) in enumerate(zip(predicted, expected)):
        pred_set = set(s.strip().lower() for s in str(p).split(";") if s.strip())
        exp_set = set(s.strip().lower() for s in str(e).split(";") if s.strip())

        if not pred_set and not exp_set:
            total_f1 += 1.0
            continue

        if not pred_set or not exp_set:
            if pred_set == exp_set:
                total_f1 += 1.0
            else:
                mismatches.append({
                    "row": i + 1,
                    "predicted": str(p).strip(),
                    "expected": str(e).strip(),
                })
            continue

        intersection = pred_set & exp_set
        precision = len(intersection) / len(pred_set) if pred_set else 0
        recall = len(intersection) / len(exp_set) if exp_set else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        total_f1 += f1

        if f1 < 1.0:
            mismatches.append({
                "row": i + 1,
                "predicted": str(p).strip(),
                "expected": str(e).strip(),
                "f1": round(f1, 3),
            })

    avg_f1 = total_f1 / len(expected) if expected else 0

    return {
        "field": field_name,
        "avg_f1": round(avg_f1, 4),
        "total": len(expected),
        "mismatches": mismatches,
    }


def evaluate(predicted_path: str, expected_df: pd.DataFrame) -> dict:
    """
    Compare predicted output against expected output from sample_claims.csv.

    Returns dict with per-field metrics.
    """
    pred_df = pd.read_csv(predicted_path)

    # Ensure same number of rows
    if len(pred_df) != len(expected_df):
        logger.warning(
            f"Row count mismatch: predicted={len(pred_df)}, expected={len(expected_df)}"
        )

    results = {}

    # Exact match fields
    exact_fields = [
        "claim_status",
        "issue_type",
        "object_part",
        "evidence_standard_met",
        "valid_image",
        "severity",
    ]

    for field in exact_fields:
        if field in expected_df.columns and field in pred_df.columns:
            results[field] = compute_exact_match(
                pred_df[field].astype(str).tolist(),
                expected_df[field].astype(str).tolist(),
                field,
            )

    # Set-based F1 fields
    set_fields = ["risk_flags", "supporting_image_ids"]

    for field in set_fields:
        if field in expected_df.columns and field in pred_df.columns:
            results[field] = compute_set_f1(
                pred_df[field].astype(str).tolist(),
                expected_df[field].astype(str).tolist(),
                field,
            )

    return results


def print_report(metrics: dict, api_summary: dict):
    """Print a formatted evaluation report."""
    print("\n" + "=" * 70)
    print("EVALUATION REPORT — Damage Claim Verification System")
    print("=" * 70)

    print("\n--- Per-Field Accuracy (Exact Match) ---")
    print(f"{'Field':<30} {'Accuracy':>10} {'Correct':>10} {'Total':>8}")
    print("-" * 60)

    for field in ["claim_status", "issue_type", "object_part", "evidence_standard_met", "valid_image", "severity"]:
        if field in metrics:
            m = metrics[field]
            print(f"{m['field']:<30} {m['accuracy']:>10.1%} {m['correct']:>10} {m['total']:>8}")

    print("\n--- Per-Field F1 (Set-Based) ---")
    print(f"{'Field':<30} {'Avg F1':>10} {'Total':>8}")
    print("-" * 60)

    for field in ["risk_flags", "supporting_image_ids"]:
        if field in metrics:
            m = metrics[field]
            print(f"{m['field']:<30} {m['avg_f1']:>10.1%} {m['total']:>8}")

    print("\n--- Detailed Mismatches ---")
    for field, m in metrics.items():
        mismatches = m.get("mismatches", [])
        if mismatches:
            print(f"\n  {field} ({len(mismatches)} mismatches):")
            for mm in mismatches[:10]:  # Show first 10
                print(f"    Row {mm['row']}: predicted='{mm['predicted']}' expected='{mm['expected']}'")

    print("\n--- API Usage ---")
    print(f"  Total calls:     {api_summary['total_calls']}")
    print(f"  Total images:    {api_summary['total_images']}")
    print(f"  Input tokens:    {api_summary['total_input_tokens']:,}")
    print(f"  Output tokens:   {api_summary['total_output_tokens']:,}")
    print(f"  Estimated cost:  ${api_summary['estimated_cost_usd']:.4f}")
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(description="Evaluate damage claim verification system")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose logging")
    args = parser.parse_args()

    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    logger.info("=" * 60)
    logger.info("EVALUATION MODE — Processing sample_claims.csv")
    logger.info("=" * 60)

    # Load expected outputs from sample_claims.csv
    expected_df = pd.read_csv(SAMPLE_CLAIMS_CSV)
    logger.info(f"Loaded {len(expected_df)} sample claims with expected outputs")

    # Process sample claims
    eval_output_path = Path(__file__).resolve().parent / "sample_output.csv"
    # Do not train/retrieve from the same labelled rows being evaluated.
    # Cache is also disabled so metrics always represent fresh model inference.
    processor = ClaimProcessor(use_cache=False, use_local=False)
    processor.process_csv(SAMPLE_CLAIMS_CSV, eval_output_path)

    # Evaluate
    metrics = evaluate(str(eval_output_path), expected_df)
    api_summary = processor.stats_summary()

    # Print report
    print_report(metrics, api_summary)

    # Save metrics to JSON
    metrics_path = Path(__file__).resolve().parent / "evaluation_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump({"metrics": metrics, "api_summary": api_summary}, f, indent=2)
    logger.info(f"Metrics saved to: {metrics_path}")

    # Return overall score for automated checks
    claim_status_acc = metrics.get("claim_status", {}).get("accuracy", 0)
    logger.info(f"Overall claim_status accuracy: {claim_status_acc:.1%}")

    return claim_status_acc


if __name__ == "__main__":
    score = main()
    sys.exit(0 if score >= 0.5 else 1)
