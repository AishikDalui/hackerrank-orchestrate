#!/usr/bin/env python3
"""
Main entry point for the damage claim verification system.

Usage:
    python main.py                                    # Default: process claims.csv → output.csv
    python main.py --input path/to/claims.csv         # Custom input
    python main.py --output path/to/output.csv        # Custom output
    python main.py --input dataset/sample_claims.csv --output sample_output.csv
"""

import argparse
import logging
import sys
from pathlib import Path

# Ensure code/ is on the path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dotenv import load_dotenv

# Load .env from code/ directory or repo root
load_dotenv(Path(__file__).resolve().parent / ".env")
load_dotenv(Path(__file__).resolve().parent.parent / ".env")

from config import CLAIMS_CSV, OUTPUT_CSV
from claim_processor import ClaimProcessor


def main():
    parser = argparse.ArgumentParser(
        description="Damage Claim Verification System — Multi-Modal Evidence Review"
    )
    parser.add_argument(
        "--input",
        type=str,
        default=str(CLAIMS_CSV),
        help=f"Input CSV file path (default: {CLAIMS_CSV})",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(OUTPUT_CSV),
        help=f"Output CSV file path (default: {OUTPUT_CSV})",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose debug logging",
    )
    parser.add_argument("--local-only", action="store_true",
                        help="Never call an API; uncertain claims become manual-review fallbacks")
    parser.add_argument("--disable-local", action="store_true",
                        help="Disable nearest-neighbour routing (exact cache remains enabled)")
    parser.add_argument("--no-cache", action="store_true",
                        help="Disable the persistent exact-result cache")
    args = parser.parse_args()

    # Configure logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    logger = logging.getLogger(__name__)
    logger.info("=" * 60)
    logger.info("Damage Claim Verification System")
    logger.info("=" * 60)
    logger.info(f"Input:  {args.input}")
    logger.info(f"Output: {args.output}")

    # Verify input file exists
    input_path = Path(args.input)
    if not input_path.exists():
        logger.error(f"Input file not found: {input_path}")
        sys.exit(1)

    # Process claims
    processor = ClaimProcessor(
        use_cache=not args.no_cache,
        use_local=not args.disable_local,
        local_only=args.local_only,
    )
    results = processor.process_csv(args.input, args.output)

    logger.info(f"Successfully processed {len(results)} claims")
    logger.info(f"Output saved to: {args.output}")

    # Print final summary
    summary = processor.stats_summary()
    logger.info("-" * 40)
    logger.info("FINAL STATISTICS:")
    logger.info(f"  Total API calls:    {summary['total_calls']}")
    logger.info(f"  Total images:       {summary['total_images']}")
    logger.info(f"  Input tokens:       {summary['total_input_tokens']:,}")
    logger.info(f"  Output tokens:      {summary['total_output_tokens']:,}")
    logger.info(f"  Estimated cost:     ${summary['estimated_cost_usd']:.4f}")
    logger.info(f"  Exact cache hits:   {summary['exact_cache_hits']}")
    logger.info(f"  Local model hits:   {summary['local_model_hits']}")
    logger.info("-" * 40)


if __name__ == "__main__":
    main()
