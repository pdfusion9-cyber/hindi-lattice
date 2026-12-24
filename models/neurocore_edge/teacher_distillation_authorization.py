"""Fail-closed permission gate for using Kimi API outputs to train NeuroCore.

This module deliberately performs no network requests and never reads or prints
an API key. It validates a written permission record before a future Kimi API
client is allowed to run.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping
import json
import os
import re

KIMI_PROVIDER = "moonshot_openplatform"
KIMI_MODEL = "kimi-k3.1-pro"
KIMI_API_BASE = "https://api.moonshot.ai/v1"
DISTILLATION_PURPOSE = "distill_neurocore_student"
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class PermissionGateError(PermissionError):
    """Raised when written authorization is absent, incomplete, or expired."""


def _parse_utc(value: Any, field: str) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise PermissionGateError(f"authorization field {field!r} is required")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise PermissionGateError(f"authorization field {field!r} must be ISO-8601") from exc
    if parsed.tzinfo is None:
        raise PermissionGateError(f"authorization field {field!r} must include a timezone")
    return parsed.astimezone(timezone.utc)


def load_authorization(path: str | Path) -> dict[str, Any]:
    source = Path(path)
    if not source.is_file():
        raise PermissionGateError(
            "Kimi distillation is disabled: no written Moonshot permission record exists"
        )
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PermissionGateError("permission record is unreadable or invalid JSON") from exc
    if not isinstance(payload, dict):
        raise PermissionGateError("permission record must be a JSON object")
    return payload


def validate_kimi_distillation_authorization(
    payload: Mapping[str, Any],
    *,
    now: datetime | None = None,
    require_student_distribution: bool = False,
) -> dict[str, Any]:
    """Validate scope and expiry; do not infer permission from an API key.

    The grant must expressly cover use of Kimi API output for distilling a
    separate NeuroCore model. Shipping/distributing the student is a separate
    permission bit and is required when require_student_distribution=True.
    """
    if payload.get("schema_version") != 1 or payload.get("status") != "approved":
        raise PermissionGateError("permission record is not in approved schema-v1 state")

    teacher = payload.get("teacher")
    if not isinstance(teacher, Mapping):
        raise PermissionGateError("teacher identity is missing")
    expected = {
        "provider": KIMI_PROVIDER,
        "model": KIMI_MODEL,
        "api_base": KIMI_API_BASE,
    }
    for key, value in expected.items():
        if teacher.get(key) != value:
            raise PermissionGateError(f"permission record teacher {key!r} mismatch")

    if payload.get("purpose") != DISTILLATION_PURPOSE:
        raise PermissionGateError("permission purpose must explicitly authorize NeuroCore distillation")

    grant = payload.get("written_permission")
    if not isinstance(grant, Mapping) or grant.get("granted") is not True:
        raise PermissionGateError("written Moonshot authorization for distillation is required")

    for key in ("authorization_id", "grantor", "evidence_reference"):
        if not isinstance(grant.get(key), str) or not grant[key].strip():
            raise PermissionGateError(f"written_permission.{key} is required")

    evidence_sha256 = grant.get("evidence_sha256")
    if not isinstance(evidence_sha256, str) or not _SHA256_RE.fullmatch(evidence_sha256):
        raise PermissionGateError("written permission evidence SHA-256 must be a lowercase 64-character hash")

    effective_at = _parse_utc(grant.get("effective_at"), "written_permission.effective_at")
    expires_at = _parse_utc(grant.get("expires_at"), "written_permission.expires_at")
    clock = now or datetime.now(timezone.utc)
    if clock.tzinfo is None:
        raise ValueError("now must be timezone-aware")
    clock = clock.astimezone(timezone.utc)
    if effective_at > clock:
        raise PermissionGateError("written permission is not effective yet")
    if expires_at <= clock:
        raise PermissionGateError("written permission has expired")
    if expires_at <= effective_at:
        raise PermissionGateError("permission expiry must be later than its effective date")

    distribution_allowed = grant.get("student_distribution_allowed")
    if not isinstance(distribution_allowed, bool):
        raise PermissionGateError("student_distribution_allowed must be an explicit boolean")
    if require_student_distribution and distribution_allowed is not True:
        raise PermissionGateError(
            "permission does not cover distribution of the NeuroCore student model"
        )

    return {
        "status": "KIMI_DISTILLATION_PERMISSION_VALID",
        "provider": KIMI_PROVIDER,
        "teacher_model": KIMI_MODEL,
        "purpose": DISTILLATION_PURPOSE,
        "authorization_id": grant["authorization_id"],
        "student_distribution_allowed": distribution_allowed,
        "expires_at": expires_at.isoformat(),
        "evidence_sha256": evidence_sha256,
        "api_key_checked": False,
        "network_requests_made": 0,
    }


def require_kimi_api_access(
    authorization_path: str | Path,
    *,
    api_key_env: str = "MOONSHOT_API_KEY",
    require_student_distribution: bool = False,
    environ: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Validate permission first, then check only whether a key is present."""
    report = validate_kimi_distillation_authorization(
        load_authorization(authorization_path),
        require_student_distribution=require_student_distribution,
    )
    environment = os.environ if environ is None else environ
    secret = environment.get(api_key_env, "")
    if not isinstance(secret, str) or not secret.strip():
        raise PermissionGateError(
            f"permission is valid, but API access is not configured: {api_key_env} is missing"
        )
    # Deliberately never return, hash, log, or otherwise expose the secret.
    report["api_key_checked"] = True
    report["api_key_env_name"] = api_key_env
    return report
