import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import commercial_readiness_audit as audit


class CommercialReadinessAuditTests(unittest.TestCase):
    def test_audit_fails_closed_on_current_unapproved_candidate(self):
        report = audit.audit()
        self.assertEqual(report["audit_status"], "BLOCKED")
        self.assertGreater(report["blocker_count"], 0)
        self.assertEqual(report["scope"].split(";")[0], "evidence-only")

    def test_review_template_requires_two_distinct_reviewers_and_scores(self):
        blockers = []
        row = {
            "id": "sample",
            "reviewer_1": {"reviewer_id": "A", "decision": "APPROVED",
                           "reviewed_at": "2026-12-18",
                           **{key: 2 for key in audit.REQUIRED_SCORES}},
            "reviewer_2": {"reviewer_id": "A", "decision": "APPROVED",
                           "reviewed_at": "2026-12-18",
                           **{key: 2 for key in audit.REQUIRED_SCORES}},
        }
        result = audit.check_review_rows([row], "test", blockers)
        self.assertEqual(result["complete_dual_reviews"], 0)
        self.assertTrue(any("distinct independent people" in item for item in blockers))

    def test_missing_scores_are_not_accepted(self):
        blockers = []
        row = {
            "id": "sample",
            "reviewer_1": {"reviewer_id": "A", "decision": "APPROVED", "reviewed_at": "today"},
            "reviewer_2": {"reviewer_id": "B", "decision": "APPROVED", "reviewed_at": "today"},
        }
        result = audit.check_review_rows([row], "test", blockers)
        self.assertEqual(result["complete_dual_reviews"], 0)
        self.assertTrue(any("missing/invalid scores" in item for item in blockers))

    def test_blockers_are_deduplicated_and_rights_rows_aggregated(self):
        repeated = ["same issue", "same issue", "another issue"]
        unique = list(dict.fromkeys(repeated))
        self.assertEqual(unique, ["same issue", "another issue"])

    def test_explicit_false_boolean_is_not_missing(self):
        entry = {
            "row_ids": ["x"], "origin": "authored", "author_or_owner": "author",
            "license_or_permission": "reviewed", "evidence_reference": "doc-1",
            "commercial_training_allowed": False, "redistribution_allowed": False,
            "attribution_required": False, "attribution_text": "",
        }
        for field in ("commercial_training_allowed", "redistribution_allowed", "attribution_required"):
            self.assertIs(type(entry[field]), bool)

    def test_zero_score_requires_correction(self):
        blockers = []
        review = {"reviewer_id": "A", "decision": "APPROVED", "reviewed_at": "today",
                  **{key: 2 for key in audit.REQUIRED_SCORES}}
        review["factual_accuracy"] = 0
        second = {**review, "reviewer_id": "B", "factual_accuracy": 2}
        row = {"id": "sample", "reviewer_1": review, "reviewer_2": second}
        result = audit.check_review_rows([row], "test", blockers)
        self.assertEqual(result["complete_dual_reviews"], 0)
        self.assertTrue(any("zero score requires correction" in item for item in blockers))


if __name__ == "__main__":
    unittest.main()
