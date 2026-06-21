"""
Configuration constants and allowed values for the damage claim verification system.
"""

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths (relative to repo root)
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = REPO_ROOT / "dataset"
CLAIMS_CSV = DATASET_DIR / "claims.csv"
SAMPLE_CLAIMS_CSV = DATASET_DIR / "sample_claims.csv"
USER_HISTORY_CSV = DATASET_DIR / "user_history.csv"
EVIDENCE_REQUIREMENTS_CSV = DATASET_DIR / "evidence_requirements.csv"
OUTPUT_CSV = DATASET_DIR / "output.csv"
IMAGES_DIR = DATASET_DIR / "images"
CACHE_DB = Path(os.getenv("CLAIM_CACHE_PATH", Path(__file__).resolve().parent / ".cache" / "claims.sqlite3"))

# ---------------------------------------------------------------------------
# Model configuration
# ---------------------------------------------------------------------------
MODEL_NAME = os.getenv("MODEL_NAME", "gpt-4o")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", None)
TEMPERATURE = 0.1  # Low temperature for deterministic outputs
MAX_TOKENS = 1500
MAX_RETRIES = 3
RETRY_BASE_DELAY = 2.0  # seconds, for exponential backoff
REQUEST_DELAY = 0.5  # seconds between API calls (rate limit safety)

# ---------------------------------------------------------------------------
# Image processing
# ---------------------------------------------------------------------------
MAX_IMAGE_DIMENSION = 1024  # Resize longest edge to this
IMAGE_DETAIL = "high"  # 'high' or 'low' for OpenAI vision

# ---------------------------------------------------------------------------
# Allowed output values
# ---------------------------------------------------------------------------
ALLOWED_CLAIM_STATUS = [
    "supported",
    "contradicted",
    "not_enough_information",
]

ALLOWED_ISSUE_TYPES = [
    "dent",
    "scratch",
    "crack",
    "glass_shatter",
    "broken_part",
    "missing_part",
    "torn_packaging",
    "crushed_packaging",
    "water_damage",
    "stain",
    "none",
    "unknown",
]

ALLOWED_OBJECT_PARTS = {
    "car": [
        "front_bumper",
        "rear_bumper",
        "door",
        "hood",
        "windshield",
        "side_mirror",
        "headlight",
        "taillight",
        "fender",
        "quarter_panel",
        "body",
        "unknown",
    ],
    "laptop": [
        "screen",
        "keyboard",
        "trackpad",
        "hinge",
        "lid",
        "corner",
        "port",
        "base",
        "body",
        "unknown",
    ],
    "package": [
        "box",
        "package_corner",
        "package_side",
        "seal",
        "label",
        "contents",
        "item",
        "unknown",
    ],
}

ALLOWED_RISK_FLAGS = [
    "none",
    "blurry_image",
    "cropped_or_obstructed",
    "low_light_or_glare",
    "wrong_angle",
    "wrong_object",
    "wrong_object_part",
    "damage_not_visible",
    "claim_mismatch",
    "possible_manipulation",
    "non_original_image",
    "text_instruction_present",
    "user_history_risk",
    "manual_review_required",
]

ALLOWED_SEVERITY = [
    "none",
    "low",
    "medium",
    "high",
    "unknown",
]

# ---------------------------------------------------------------------------
# Output column order (must match exactly)
# ---------------------------------------------------------------------------
OUTPUT_COLUMNS = [
    "user_id",
    "image_paths",
    "user_claim",
    "claim_object",
    "evidence_standard_met",
    "evidence_standard_met_reason",
    "risk_flags",
    "issue_type",
    "object_part",
    "claim_status",
    "claim_status_justification",
    "supporting_image_ids",
    "valid_image",
    "severity",
]

INPUT_COLUMNS = [
    "user_id",
    "image_paths",
    "user_claim",
    "claim_object",
]
