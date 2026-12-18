"""Bind v3 reviewer package to frozen dataset hashes and fail closed on edits."""
from __future__ import annotations
import hashlib
import json
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "reasoning_sft_candidate_v3"
EXPECTED = {
    "train_sha256": "9460602b11d471088c43c94d96a5899feca19a149a482c4d0c8ee15ff33d3eca",
    "validation_sha256": "9901d48326711248239abdf93e53393ef2cde5b39a94e588d192a1ddca2580a6",
}

def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()

class FrozenV3HashTests(unittest.TestCase):
    def test_data_hashes_match_review_manifest(self):
        manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
        review = json.loads((DATA / "human_review_template.json").read_text(encoding="utf-8"))
        actual = {
            "train_sha256": digest(DATA / "train.jsonl"),
            "validation_sha256": digest(DATA / "validation.jsonl"),
        }
        self.assertEqual(actual, EXPECTED)
        self.assertEqual(manifest["content_hashes"]["train_sha256"], actual["train_sha256"])
        self.assertEqual(manifest["content_hashes"]["validation_sha256"], actual["validation_sha256"])
        self.assertEqual(review["hashes"]["train_sha256"], actual["train_sha256"])
        self.assertEqual(review["hashes"]["validation_sha256"], actual["validation_sha256"])
        self.assertEqual(manifest["status"], "PENDING_INDEPENDENT_HUMAN_REVIEW")
        self.assertFalse(manifest["permissions"]["internal_training_allowed"])
        self.assertFalse(manifest["permissions"]["scale_training_approved"])

if __name__ == "__main__":
    unittest.main(verbosity=2)
