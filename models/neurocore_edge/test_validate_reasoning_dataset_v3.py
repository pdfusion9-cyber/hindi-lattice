"""Safety and structural tests for NeuroCore reasoning SFT candidate v3.

These tests validate dataset packaging and review/rights gates only. They do not
perform semantic approval, load Dhīr weights, or authorize optimizer steps.
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "reasoning_sft_candidate_v3"
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from validate_reasoning_dataset import read_jsonl, validate_dataset


class ReasoningDatasetV3Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = validate_dataset(DATA_DIR)
        cls.train = read_jsonl(DATA_DIR / "train.jsonl")
        cls.validation = read_jsonl(DATA_DIR / "validation.jsonl")
        cls.manifest = json.loads((DATA_DIR / "manifest.json").read_text(encoding="utf-8"))
        cls.review = json.loads((DATA_DIR / "human_review_template.json").read_text(encoding="utf-8"))
        cls.rights = json.loads((DATA_DIR / "RIGHTS_PROVENANCE.json").read_text(encoding="utf-8"))

    def test_dataset_has_expected_bilingual_partitions(self):
        self.assertEqual(len(self.train), 24)
        self.assertEqual(len(self.validation), 12)
        self.assertEqual(self.report["train_scenarios"], 12)
        self.assertEqual(self.report["validation_scenarios"], 6)
        self.assertEqual(self.report["partition_language_counts"]["train"], {"en": 12, "hi": 12})
        self.assertEqual(self.report["partition_language_counts"]["validation"], {"en": 6, "hi": 6})

    def test_validation_scenarios_are_held_out(self):
        train_scenarios = {row["scenario_id"] for row in self.train}
        validation_scenarios = {row["scenario_id"] for row in self.validation}
        self.assertTrue(train_scenarios.isdisjoint(validation_scenarios))

    def test_manifest_hashes_are_reported_without_auto_approval(self):
        self.assertEqual(len(self.report["train_sha256"]), 64)
        self.assertEqual(len(self.report["validation_sha256"]), 64)
        self.assertFalse(self.report["training_authorized"])
        self.assertTrue(self.report["human_review_required"])

    def test_two_review_slots_exist_for_every_row(self):
        expected = {row["id"] for row in self.train + self.validation}
        training = self.review["training_rows"]
        held_out = self.review["held_out_validation_rows"]
        reviewed_rows = training + held_out
        self.assertEqual({row["id"] for row in reviewed_rows}, expected)
        self.assertEqual(len(reviewed_rows), 36)

        dimensions = (
            "factual_accuracy",
            "reasoning_validity",
            "language_quality",
            "task_coverage",
            "privacy_rights_safety",
        )
        for row in reviewed_rows:
            for reviewer_key in ("reviewer_1", "reviewer_2"):
                reviewer = row[reviewer_key]
                self.assertEqual(reviewer["decision"], "PENDING")
                self.assertEqual(reviewer["reviewer_id"], "")
                self.assertEqual(reviewer["reviewed_at"], "")
                for dimension in dimensions:
                    self.assertIsNone(reviewer[dimension])

    def test_rights_ledger_covers_all_rows_but_grants_no_permissions(self):
        expected = {row["id"] for row in self.train + self.validation}
        covered = [
            row_id
            for entry in self.rights["entries"]
            for row_id in entry["row_ids"]
        ]
        self.assertEqual(len(covered), 36)
        self.assertEqual(set(covered), expected)
        self.assertEqual(len(covered), len(set(covered)))
        self.assertEqual(self.rights["status"], "PENDING_AUTHOR_RIGHTS_CONFIRMATION")

        for entry in self.rights["entries"]:
            self.assertEqual(entry["author_or_owner"], "")
            self.assertEqual(entry["license_or_permission"], "")
            self.assertEqual(entry["evidence_reference"], "")
            self.assertIsNone(entry["commercial_training_allowed"])
            self.assertIsNone(entry["redistribution_allowed"])
            self.assertIsNone(entry["attribution_required"])

    def test_every_training_and_release_permission_remains_denied(self):
        permissions = self.manifest["permissions"]
        for key in (
            "cpu_mechanics_pilot_only",
            "internal_training_allowed",
            "scale_training_approved",
            "production_merge_approved",
            "commercial_training_allowed",
            "public_redistribution_allowed",
        ):
            self.assertIs(permissions[key], False)
        self.assertIs(self.manifest["approval"]["approved"], False)
        self.assertEqual(self.manifest["optimizer_steps_performed"], 0)
        self.assertIs(self.manifest["model_weights_modified_in_repository"], False)


if __name__ == "__main__":
    unittest.main(verbosity=2)
