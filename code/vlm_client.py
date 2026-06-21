"""
OpenAI API wrapper with retry logic, image encoding, and token tracking.
"""

import base64
import io
import os
import time
import json
import logging
from pathlib import Path
from typing import Optional

from openai import OpenAI, APIError, RateLimitError, APIConnectionError, APITimeoutError
from PIL import Image

from config import (
    MODEL_NAME,
    OPENAI_BASE_URL,
    TEMPERATURE,
    MAX_TOKENS,
    MAX_RETRIES,
    RETRY_BASE_DELAY,
    MAX_IMAGE_DIMENSION,
    IMAGE_DETAIL,
)

logger = logging.getLogger(__name__)


class TokenTracker:
    """Tracks cumulative token usage across all API calls."""

    def __init__(self):
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_calls = 0
        self.total_images = 0

    def record(self, input_tokens: int, output_tokens: int, num_images: int = 0):
        self.total_input_tokens += input_tokens
        self.total_output_tokens += output_tokens
        self.total_calls += 1
        self.total_images += num_images

    def summary(self) -> dict:
        return {
            "total_calls": self.total_calls,
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "total_images": self.total_images,
            "estimated_cost_usd": self._estimate_cost(),
        }

    def _estimate_cost(self) -> float:
        """Estimate cost using GPT-4o pricing (as of 2025).
        Input: $2.50/1M tokens, Output: $10.00/1M tokens
        Images: ~765 tokens per 1024px high-detail tile
        """
        input_cost = (self.total_input_tokens / 1_000_000) * 2.50
        output_cost = (self.total_output_tokens / 1_000_000) * 10.00
        return round(input_cost + output_cost, 4)


class VLMClient:
    """Wraps OpenAI API for vision-language model calls."""

    def __init__(self):
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError(
                "OPENAI_API_KEY environment variable is not set. "
                "Please set it in your .env file or environment."
            )

        kwargs = {"api_key": api_key}
        if OPENAI_BASE_URL:
            kwargs["base_url"] = OPENAI_BASE_URL

        self.client = OpenAI(**kwargs)
        self.model = MODEL_NAME
        self.tracker = TokenTracker()

    def analyze_claim(
        self,
        system_prompt: str,
        user_content: list,
        num_images: int = 0,
    ) -> dict:
        """
        Send a vision request to the model and return parsed JSON response.

        Args:
            system_prompt: The system-level instructions
            user_content: List of content blocks (text + image_url dicts)
            num_images: Number of images in this request (for tracking)

        Returns:
            Parsed JSON dict from the model response
        """
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]

        for attempt in range(MAX_RETRIES):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=TEMPERATURE,
                    max_tokens=MAX_TOKENS,
                    response_format={"type": "json_object"},
                )

                # Track usage
                usage = response.usage
                if usage:
                    self.tracker.record(
                        input_tokens=usage.prompt_tokens,
                        output_tokens=usage.completion_tokens,
                        num_images=num_images,
                    )

                # Parse response
                raw = response.choices[0].message.content
                try:
                    result = json.loads(raw)
                except json.JSONDecodeError:
                    logger.warning(f"Failed to parse JSON response: {raw[:200]}")
                    # Try to extract JSON from the response
                    import re
                    match = re.search(r'\{.*\}', raw, re.DOTALL)
                    if match:
                        result = json.loads(match.group())
                    else:
                        raise ValueError(f"Could not parse model response as JSON: {raw[:200]}")

                return result

            except RateLimitError as e:
                delay = RETRY_BASE_DELAY * (2 ** attempt)
                logger.warning(f"Rate limited (attempt {attempt + 1}/{MAX_RETRIES}), waiting {delay}s...")
                time.sleep(delay)

            except (APIError, APIConnectionError, APITimeoutError) as e:
                delay = RETRY_BASE_DELAY * (2 ** attempt)
                logger.warning(f"API error (attempt {attempt + 1}/{MAX_RETRIES}): {e}, waiting {delay}s...")
                time.sleep(delay)

            except Exception as e:
                if attempt == MAX_RETRIES - 1:
                    raise
                delay = RETRY_BASE_DELAY * (2 ** attempt)
                logger.warning(f"Unexpected error (attempt {attempt + 1}/{MAX_RETRIES}): {e}, waiting {delay}s...")
                time.sleep(delay)

        raise RuntimeError(f"Failed after {MAX_RETRIES} retries")


def encode_image(image_path: str | Path, max_dim: int = MAX_IMAGE_DIMENSION) -> str:
    """
    Load an image, resize if needed, and return base64-encoded string.

    Args:
        image_path: Path to the image file
        max_dim: Maximum dimension for the longest edge

    Returns:
        Base64-encoded JPEG string
    """
    image_path = Path(image_path)
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    with Image.open(image_path) as img:
        # Convert to RGB if necessary (handles RGBA, palette, etc.)
        if img.mode not in ("RGB", "L"):
            img = img.convert("RGB")

        # Resize if either dimension exceeds max
        w, h = img.size
        if max(w, h) > max_dim:
            scale = max_dim / max(w, h)
            new_w = int(w * scale)
            new_h = int(h * scale)
            img = img.resize((new_w, new_h), Image.LANCZOS)

        # Encode as JPEG
        buffer = io.BytesIO()
        img.save(buffer, format="JPEG", quality=85)
        return base64.b64encode(buffer.getvalue()).decode("utf-8")


def get_image_id(image_path: str) -> str:
    """Extract image ID from path (filename without extension)."""
    return Path(image_path).stem
