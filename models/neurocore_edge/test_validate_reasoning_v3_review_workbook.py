"""Tests for fail-closed v3 reviewer workbook validation."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

from openpyxl import Workbook

HERE = Path(__file__).resolve().parent
DATA = HERE / "reasoning_sft_candidate_v3"
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from validate_reasoning_v3_review_workbook import validate_review_workbook


REVIEW_HEADERS = [
    "Dataset row ID", "Scenario ID", "Split", "Language", "Task",
    "Prompt / प्रश्न", "Candidate response / प्रस्तावित उत्तर",
    "Expected points / जाँच संकेत", "Reviewer 1 ID", "R1 reviewed date",
    "R1 factual accuracy (0–2)", "R1 reasoning validity (0–2)",
    "R1 language quality (0–2)", "R1 task coverage (0–2)",
    "R1 privacy-rights-safety (0–2)", "R1 decision",
    "R1 comments / correction notes", "Reviewer 2 ID", "R2 reviewed date",
    "R2 factual accuracy (0–2)", "R2 reasoning validity (0–2)",
    "R2 language quality (0–2)", "R2 task coverage (0–2)",
    "R2 privacy-rights-safety (0–2)", "R2 decision",
    "R2 comments / correction notes",
]
RIGHTS_HEADERS = [
    "Dataset row ID", "Scenario ID", "Split", "Language",
    "Actual author / rightsholder", "Original source / creation record",
    "License or written permission", "Evidence URL / document reference",
    "Attribution required? (YES/NO/UNVERIFIED)",
    "Commercial training allowed? (YES/NO/UNVERIFIED)",
    "Redistribution allowed? (YES/NO/UNVERIFIED)",
    "Reviewed by", "Review date", "Rights status", "Notes / restrictions",
]


def _rows(path: Path):
    train = [json.loads(line) for line in (path / "train.jsonl").read_text(encoding="utf-8").splitlines() if line]
    validation = [json.loads(line) for line in (path / "validation.jsonl").read_text(encoding="utf-8").splitlines() if line]
    return [(row, "TRAIN") for row in train] + [(row, "VALIDATION - HELD OUT") for row in validation]


def make_workbook(path: Path, *, incomplete=False, same_reviewer=False, disagreement=False, wrong_prompt=False, rights_pending=False):
    wb = Workbook()
    start = wb.active
    start.title = "Start Here"
    start.append(["सेट का सार", "विवरण"])
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    start.append(["train.jsonl", manifest["content_hashes"]["train_sha256"]])
    start.append(["validation.jsonl", manifest["content_hashes"]["validation_sha256"]])

    review = wb.create_sheet("Review Matrix")
    review.append(REVIEW_HEADERS)
    rights = wb.create_sheet("Rights Ledger")
    rights.append(RIGHTS_HEADERS)

    for index, (row, split) in enumerate(_rows(DATA)):
        prompt = row["prompt"] + (" altered" if wrong_prompt and index == 0 else "")
        r2 = "Reviewer A" if same_reviewer else "Reviewer B"
        scores_r1 = [2, 2, 2, 2, 2]
        scores_r2 = [2, 1, 2, 2, 2] if disagreement and index == 0 else [2, 2, 2, 2, 2]
        if incomplete and index == 0:
            scores_r1[0] = None
        review.append([
            row["id"], row["scenario_id"], split, row["language"], row["task"],
            prompt, row["response"], " • ".join(row["expected_points"]),
            "Reviewer A", "2026-12-18", *scores_r1, "APPROVE", "",
            r2, "2026-12-18", *scores_r2, "APPROVE", "",
        ])
        rights.append([
            row["id"], row["scenario_id"], split, row["language"],
            "Dataset author confirmed", "Original authoring record v3",
            "Written permission on file", "https://example.invalid/evidence/rights-001",
            "NO", "YES", "NO", "Rights reviewer", "2026-12-18",
            "PENDING" if rights_pending else "VERIFIED", "",
        ])
    wb.save(path)


class ReviewWorkbookValidatorTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / "review.xlsx"

    def tearDown(self):
        self.temp.cleanup()

    def run_validation(self, **kwargs):
        make_workbook(self.path, **kwargs)
        return validate_review_workbook(self.path, DATA)

    def test_complete_evidence_only_recommends_manual_governance_review(self):
        report = self.run_validation()
        self.assertTrue(report["review_gate_passed"], report["errors"])
        self.assertTrue(report["rights_evidence_complete"], report["errors"])
        self.assertEqual(report["recommendation"], "READY_FOR_MANUAL_GOVERNANCE_REVIEW")
        self.assertFalse(report["model_training_authorized"])
        self.assertFalse(report["optimizer_steps_authorized"])
        self.assertFalse(report["human_independence_authenticated_by_script"])
        self.assertFalse(report["commercial_training_allowed_in_rights_ledger"])
        self.assertFalse(report["public_redistribution_allowed_in_rights_ledger"])
        self.assertTrue(report["commercial_training_yes_declared_for_all_rows"])
        self.assertFalse(report["public_redistribution_yes_declared_for_all_rows"])
        self.assertFalse(report["commercial_training_authorized_by_governance"])
        self.assertFalse(report["public_redistribution_authorized_by_governance"])

    def test_incomplete_scores_fail_closed(self):
        report = self.run_validation(incomplete=True)
        self.assertFalse(report["review_gate_passed"])
        self.assertIn("INVALID_OR_MISSING_SCORE", {item["code"] for item in report["errors"]})

    def test_same_reviewer_cannot_fill_both_slots(self):
        report = self.run_validation(same_reviewer=True)
        self.assertFalse(report["review_gate_passed"])
        self.assertIn("REVIEWERS_NOT_DISTINCT", {item["code"] for item in report["errors"]})

    def test_score_disagreement_is_blocking(self):
        report = self.run_validation(disagreement=True)
        self.assertFalse(report["review_gate_passed"])
        self.assertIn("UNRESOLVED_SCORE_DISAGREEMENT", {item["code"] for item in report["errors"]})

    def test_workbook_must_match_frozen_prompt_content(self):
        report = self.run_validation(wrong_prompt=True)
        self.assertFalse(report["review_gate_passed"])
        self.assertIn("DATASET_CONTENT_MISMATCH", {item["code"] for item in report["errors"]})

    def test_rights_status_must_be_verified(self):
        report = self.run_validation(rights_pending=True)
        self.assertFalse(report["rights_evidence_complete"])
        self.assertIn("RIGHTS_NOT_VERIFIED", {item["code"] for item in report["errors"]})


if __name__ == "__main__":
    unittest.main(verbosity=2)
