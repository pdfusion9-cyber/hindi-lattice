"""Fail-closed open-model intake and compatibility analysis for canonical NeuroCore."""
from __future__ import annotations
from hashlib import sha256
from typing import Any, Mapping
import re

_COMMIT_SHA = re.compile(r"^[0-9a-f]{40}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_ALLOWED_USES = {"internal_research", "commercial_training"}


def _blocked(status: str, reason: str, **details: Any) -> dict[str, Any]:
    return {"status": status, "allowed": False, "reason": reason, "transfer_path": "NONE", **details}


def _valid_sha256(value: Any) -> bool:
    return isinstance(value, str) and bool(_SHA256.fullmatch(value))


def _validate_source_identity(source: Mapping[str, Any]):
    repo_id = source.get("repo_id")
    if not isinstance(repo_id, str) or repo_id.count("/") != 1:
        return _blocked("REJECT_INVALID_SOURCE", "repo_id must be an owner/model identifier")
    revision = source.get("revision")
    if not isinstance(revision, str) or not _COMMIT_SHA.fullmatch(revision):
        return _blocked("BLOCKED_UNPINNED_REVISION", "source revision must be an immutable 40-character commit SHA")
    return None


def _validate_rights(source: Mapping[str, Any], intended_use: str):
    if intended_use not in _ALLOWED_USES:
        return _blocked("REJECT_UNKNOWN_USE", "unsupported training-use category")
    if source.get("license_reviewed") is not True:
        return _blocked("BLOCKED_LICENSE_REVIEW", "exact source revision license and terms have not been reviewed")
    if not isinstance(source.get("license_id"), str) or not source["license_id"].strip():
        return _blocked("BLOCKED_LICENSE_REVIEW", "license_id is missing")
    terms_url = source.get("license_terms_url")
    if not isinstance(terms_url, str) or not terms_url.startswith(("https://", "http://")):
        return _blocked("BLOCKED_LICENSE_REVIEW", "license_terms_url must identify reviewed terms")
    permission = "internal_research_allowed" if intended_use == "internal_research" else "commercial_training_allowed"
    if source.get(permission) is not True:
        return _blocked("BLOCKED_USE_PERMISSION", f"source manifest does not permit {intended_use}", intended_use=intended_use)
    access = source.get("access", "unknown")
    if access == "gated" and source.get("access_terms_accepted") is not True:
        return _blocked("BLOCKED_ACCESS_TERMS", "gated source terms/access have not been accepted")
    if access not in {"public", "gated"}:
        return _blocked("BLOCKED_SOURCE_ACCESS", "source access state must be public or gated")
    return None


def _validate_integrity_metadata(source: Mapping[str, Any]):
    hashes = source.get("hashes")
    if not isinstance(hashes, Mapping):
        return _blocked("BLOCKED_INTEGRITY_METADATA", "source hashes are missing")
    for key in ("config_sha256", "tokenizer_sha256"):
        if not _valid_sha256(hashes.get(key)):
            return _blocked("BLOCKED_INTEGRITY_METADATA", f"{key} must be a 64-character SHA-256")
    shards = hashes.get("weight_shards")
    if not isinstance(shards, list) or not shards:
        return _blocked("BLOCKED_INTEGRITY_METADATA", "at least one pinned weight-shard hash is required")
    names: set[str] = set()
    for item in shards:
        if not isinstance(item, Mapping):
            return _blocked("BLOCKED_INTEGRITY_METADATA", "weight_shards entries must be objects")
        name, digest = item.get("name"), item.get("sha256")
        if not isinstance(name, str) or not name or name in names or not _valid_sha256(digest):
            return _blocked("BLOCKED_INTEGRITY_METADATA", "each weight shard needs a unique name and valid SHA-256")
        names.add(name)
    return None


def verify_weight_shard_bytes(expected_shards: list[Mapping[str, Any]], shard_bytes: Mapping[str, bytes]):
    """Verify already-downloaded bytes; this function performs no network I/O."""
    verified = []
    for item in expected_shards:
        name, expected = item.get("name"), item.get("sha256")
        if not isinstance(name, str) or not _valid_sha256(expected):
            raise ValueError("invalid expected shard metadata")
        if name not in shard_bytes:
            raise FileNotFoundError(f"weight shard is missing: {name}")
        payload = shard_bytes[name]
        if not isinstance(payload, bytes):
            raise TypeError(f"weight shard must be bytes: {name}")
        if sha256(payload).hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch for weight shard: {name}")
        verified.append(name)
    if set(shard_bytes) != set(verified):
        raise ValueError("unexpected unmanifested weight shard(s) supplied")
    return {"status": "WEIGHT_SHARDS_VERIFIED", "verified_shards": verified}


def _same_architecture(left: Any, right: Any) -> bool:
    return isinstance(left, Mapping) and isinstance(right, Mapping) and dict(left) == dict(right)


def analyze_compatibility(source: Mapping[str, Any], student: Mapping[str, Any], *, intended_use: str = "internal_research"):
    """Choose a transfer path without downloading, loading, mutating or training weights."""
    if not isinstance(source, Mapping) or not isinstance(student, Mapping):
        return _blocked("REJECT_INVALID_MANIFEST", "source and student manifests must be mappings")
    result = _validate_source_identity(source)
    if result:
        return result
    result = _validate_rights(source, intended_use)
    if result:
        return result
    result = _validate_integrity_metadata(source)
    if result:
        return result

    if student.get("base_checkpoint_status") != "TRAINED_BASE_CHECKPOINT":
        return _blocked("BLOCKED_STUDENT_BASE_UNAVAILABLE", "canonical NeuroCore needs a trained, fingerprinted base checkpoint")
    if not _valid_sha256(student.get("base_fingerprint")):
        return _blocked("BLOCKED_STUDENT_BASE_UNAVAILABLE", "student base checkpoint fingerprint is missing or invalid")
    if student.get("tokenizer_available") is not True or not _valid_sha256(student.get("tokenizer_sha256")):
        return _blocked("BLOCKED_STUDENT_TOKENIZER_UNAVAILABLE", "canonical tokenizer asset and SHA-256 are required")
    if student.get("distillation_dataset_approved") is not True:
        return _blocked("BLOCKED_STUDENT_DATA_APPROVAL", "exact student-side distillation corpus/split is not approved")

    source_kind = source.get("artifact_kind", "full_model")
    source_tokenizer = source["hashes"]["tokenizer_sha256"]
    student_tokenizer = student["tokenizer_sha256"]

    if source_kind == "peft_adapter":
        exact_base = source.get("adapter_base_fingerprint") == student.get("base_fingerprint")
        if (exact_base and source.get("adapter_target_shapes_match") is True
                and source.get("adapter_semantics_reviewed") is True
                and source_tokenizer == student_tokenizer):
            return {"status": "ADAPTER_IMPORT", "allowed": True, "transfer_path": "ADAPTER_IMPORT",
                    "reason": "base, target shapes, semantic mapping and tokenizer match",
                    "student_tokenizer_used": True}

    tensor_map = source.get("explicit_tensor_map")
    if (source_kind == "full_model" and _same_architecture(source.get("architecture"), student.get("architecture"))
            and source_tokenizer == student_tokenizer and isinstance(tensor_map, list) and tensor_map
            and source.get("tensor_shapes_verified") is True
            and source.get("tensor_semantics_reviewed") is True):
        return {"status": "DIRECT_IMPORT", "allowed": True, "transfer_path": "DIRECT_IMPORT",
                "reason": "architecture/tokenizer match and explicit tensor map passed shape/semantic review",
                "mapped_tensor_count": len(tensor_map), "student_tokenizer_used": True}

    if source.get("text_generation_available") is not True:
        return _blocked("REJECT_UNSUPPORTED_TRANSFER", "no compatible import path or text-generating teacher was proven")
    task_modality = source.get("distillation_task_modality", "text")
    supported = set(student.get("supported_modalities", ["text"]))
    if task_modality not in supported:
        return _blocked("REJECT_UNSUPPORTED_MODALITY", f"student does not support modality: {task_modality}")
    return {"status": "SEQUENCE_DISTILLATION", "allowed": True, "transfer_path": "SEQUENCE_DISTILLATION",
            "reason": "teacher text targets are re-tokenized with the native NeuroCore tokenizer",
            "source_tokenizer_matches_student": source_tokenizer == student_tokenizer,
            "student_tokenizer_used": True, "raw_cross_model_tensor_copy": False,
            "source_modalities": list(source.get("modalities", ["text"])),
            "distillation_task_modality": task_modality}
