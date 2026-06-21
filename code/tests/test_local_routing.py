import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

CODE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_DIR))

from claim_processor import ClaimProcessor
from config import SAMPLE_CLAIMS_CSV
from local_retrieval import InferenceCache, LocalKNNJudge


class FakeTracker:
    def __init__(self):
        self.total_calls = 0

    def summary(self):
        return {"total_calls": self.total_calls, "total_input_tokens": 0,
                "total_output_tokens": 0, "total_images": 0,
                "estimated_cost_usd": 0.0}


class FakeVLM:
    def __init__(self):
        self.tracker = FakeTracker()

    def analyze_claim(self, **_kwargs):
        self.tracker.total_calls += 1
        return {
            "evidence_standard_met": True,
            "evidence_standard_met_reason": "The submitted image is clear.",
            "risk_flags": "none",
            "issue_type": "dent",
            "object_part": "rear_bumper",
            "claim_status": "supported",
            "claim_status_justification": "img_1 shows the claimed dent.",
            "supporting_image_ids": "img_1",
            "valid_image": True,
            "severity": "medium",
        }


class LocalRoutingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sample = pd.read_csv(SAMPLE_CLAIMS_CSV).iloc[0].to_dict()

    def test_local_knn_accepts_exact_labelled_neighbour(self):
        paths = self.sample["image_paths"].split(";")
        prediction, metadata = LocalKNNJudge().predict(
            self.sample["claim_object"], self.sample["user_claim"], paths
        )
        self.assertIsNotNone(prediction)
        self.assertEqual(metadata["reason"], "accepted")
        self.assertEqual(prediction["claim_status"], self.sample["claim_status"])

    def test_exact_cache_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = InferenceCache(Path(directory) / "cache.sqlite3")
            cache.put("key", {"claim_status": "supported"}, "test")
            self.assertEqual(cache.get("key"), {"claim_status": "supported"})
            cache.close()

    def test_second_identical_claim_skips_api(self):
        with tempfile.TemporaryDirectory() as directory:
            fake = FakeVLM()
            processor = ClaimProcessor(
                use_cache=True,
                use_local=False,
                cache_path=Path(directory) / "cache.sqlite3",
                vlm_factory=lambda: fake,
            )
            first = processor.process_claim(self.sample, 1)
            second = processor.process_claim(self.sample, 2)
            self.assertEqual(first, second)
            self.assertEqual(fake.tracker.total_calls, 1)
            self.assertEqual(processor.route_stats["exact_cache_hits"], 1)


if __name__ == "__main__":
    unittest.main()
