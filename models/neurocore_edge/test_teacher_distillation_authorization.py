from __future__ import annotations

from datetime import datetime, timezone
import copy
import json
import tempfile
import unittest
from pathlib import Path

from teacher_distillation_authorization import (
    PermissionGateError,
    load_authorization,
    require_kimi_api_access,
    validate_kimi_distillation_authorization,
)

NOW = datetime(2026, 12, 24, 9, 0, tzinfo=timezone.utc)


def valid_record():
    return {
        "schema_version": 1,
        "status": "approved",
        "teacher": {
            "provider": "moonshot_openplatform",
            "model": "kimi-k3.1-pro",
            "api_base": "https://api.moonshot.ai/v1",
        },
        "purpose": "distill_neurocore_student",
        "written_permission": {
            "granted": True,
            "authorization_id": "moonshot-written-grant-001",
            "grantor": "Moonshot AI authorized representative",
            "effective_at": "2026-12-01T00:00:00Z",
            "expires_at": "2027-12-01T00:00:00Z",
            "evidence_reference": "private-contract://moonshot/grant-001",
            "evidence_sha256": "a" * 64,
            "student_distribution_allowed": False,
        },
    }


class TeacherDistillationPermissionTests(unittest.TestCase):
    def test_pending_template_is_denied(self):
        record = valid_record()
        record["status"] = "pending"
        with self.assertRaises(PermissionGateError):
            validate_kimi_distillation_authorization(record, now=NOW)

    def test_api_key_without_written_permission_is_denied(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "authorization.json"
            path.write_text(json.dumps({"schema_version": 1, "status": "pending"}), encoding="utf-8")
            with self.assertRaises(PermissionGateError):
                require_kimi_api_access(path, environ={"MOONSHOT_API_KEY": "not-a-real-key"})

    def test_missing_permission_file_is_denied(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(PermissionGateError):
                load_authorization(Path(tmp) / "missing.json")

    def test_wrong_teacher_or_purpose_is_denied(self):
        record = valid_record()
        record["teacher"]["model"] = "kimi-k3"
        with self.assertRaises(PermissionGateError):
            validate_kimi_distillation_authorization(record, now=NOW)
        record = valid_record()
        record["purpose"] = "ordinary_chat"
        with self.assertRaises(PermissionGateError):
            validate_kimi_distillation_authorization(record, now=NOW)

    def test_missing_evidence_hash_is_denied(self):
        record = valid_record()
        record["written_permission"]["evidence_sha256"] = "not-a-hash"
        with self.assertRaises(PermissionGateError):
            validate_kimi_distillation_authorization(record, now=NOW)

    def test_expired_or_not_yet_effective_permission_is_denied(self):
        record = valid_record()
        record["written_permission"]["expires_at"] = "2026-12-23T00:00:00Z"
        with self.assertRaises(PermissionGateError):
            validate_kimi_distillation_authorization(record, now=NOW)
        record = valid_record()
        record["written_permission"]["effective_at"] = "2027-01-01T00:00:00Z"
        with self.assertRaises(PermissionGateError):
            validate_kimi_distillation_authorization(record, now=NOW)

    def test_student_distribution_requires_separate_grant(self):
        record = valid_record()
        report = validate_kimi_distillation_authorization(record, now=NOW)
        self.assertEqual(report["status"], "KIMI_DISTILLATION_PERMISSION_VALID")
        self.assertFalse(report["student_distribution_allowed"])
        with self.assertRaises(PermissionGateError):
            validate_kimi_distillation_authorization(record, now=NOW, require_student_distribution=True)
        record["written_permission"]["student_distribution_allowed"] = True
        report = validate_kimi_distillation_authorization(record, now=NOW, require_student_distribution=True)
        self.assertTrue(report["student_distribution_allowed"])

    def test_api_key_is_required_but_never_returned(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "authorization.json"
            path.write_text(json.dumps(valid_record()), encoding="utf-8")
            with self.assertRaisesRegex(PermissionGateError, "MOONSHOT_API_KEY"):
                require_kimi_api_access(path, environ={})
            secret = "test-secret-that-must-not-leak"
            report = require_kimi_api_access(path, environ={"MOONSHOT_API_KEY": secret})
            self.assertTrue(report["api_key_checked"])
            self.assertNotIn(secret, json.dumps(report))
            self.assertEqual(report["network_requests_made"], 0)

    def test_permission_grant_is_not_mutated(self):
        record = valid_record()
        before = copy.deepcopy(record)
        validate_kimi_distillation_authorization(record, now=NOW)
        self.assertEqual(record, before)


if __name__ == "__main__":
    unittest.main()
