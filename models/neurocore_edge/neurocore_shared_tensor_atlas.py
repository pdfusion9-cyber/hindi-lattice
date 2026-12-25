#!/usr/bin/env python3
"""Persistent, provenance-checked Shared Tensor Atlas for external source tensors.

The Atlas stores decoded source blobs and explicit compatibility decisions.
It never mutates a NeuroCore model or copies an external tensor into it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sqlite3
from pathlib import Path
from typing import Any, Mapping

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_REVISION_RE = re.compile(r"^[0-9a-f]{40}$")


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(chunk_bytes), b""):
            digest.update(block)
    return digest.hexdigest()


def _connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=60)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA synchronous=FULL")
    db.executescript("""
        CREATE TABLE IF NOT EXISTS atoms(
            atom_id TEXT PRIMARY KEY,
            source_model TEXT NOT NULL,
            source_revision TEXT NOT NULL,
            source_tensor_key TEXT NOT NULL,
            source_layer INTEGER,
            source_expert INTEGER,
            source_shard TEXT NOT NULL,
            stored_shape_json TEXT NOT NULL,
            logical_shape_json TEXT NOT NULL,
            stored_dtype TEXT NOT NULL,
            quantization TEXT NOT NULL,
            group_size INTEGER NOT NULL,
            value_count INTEGER NOT NULL,
            decoded_bytes INTEGER NOT NULL,
            packed_sha256 TEXT NOT NULL,
            scale_sha256 TEXT NOT NULL,
            decoded_sha256 TEXT NOT NULL,
            blob_relative_path TEXT NOT NULL,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE IF NOT EXISTS mappings(
            mapping_id TEXT PRIMARY KEY,
            atom_id TEXT NOT NULL REFERENCES atoms(atom_id),
            target_architecture TEXT NOT NULL,
            target_config_json TEXT NOT NULL,
            decision_json TEXT NOT NULL,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );
    """)
    return db


def neurocore_default_target_config() -> dict[str, Any]:
    """Keep the canonical reference dimensions in sync with NeuroCoreEdgeConfig."""
    try:
        from .neurocore_edge_config import NeuroCoreEdgeConfig
    except ImportError:
        from neurocore_edge_config import NeuroCoreEdgeConfig

    cfg = NeuroCoreEdgeConfig()
    return {
        "architecture_version": "0.3.2-canonical",
        "model_type": "neurocore_edge",
        "vocab_size": cfg.vocab_size,
        "hidden_size": cfg.hidden_size,
        "effective_layers": cfg.num_hidden_layers,
        "unique_parameterized_layers": cfg.prelude_layers + cfg.core_unique_layers + cfg.coda_layers,
        "num_experts": cfg.num_experts,
        "experts_per_token": cfg.experts_per_token,
        "expert_intermediate_size": cfg.expert_intermediate_size,
        "attention_heads": cfg.attention_heads,
        "kv_heads": cfg.kv_heads,
    }


def assess_neurocore_mapping(
    source_report: Mapping[str, Any],
    target_config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Fail-closed shape/architecture comparison; shape equality alone is not semantic proof."""
    target = dict(target_config or neurocore_default_target_config())
    source_cfg = dict(source_report.get("config") or {})
    tensor = dict(source_report.get("tensor_pair") or {})
    full = dict(tensor.get("full_tensor_decode") or {})
    source_shape = full.get("decoded_shape")
    if not isinstance(source_shape, list) or len(source_shape) < 2:
        raise ValueError("source report has no decoded tensor shape")
    if any(isinstance(x, bool) or not isinstance(x, int) or x <= 0 for x in source_shape):
        raise ValueError("source decoded tensor shape is invalid")

    hidden = int(target["hidden_size"])
    intermediate = int(target["expert_intermediate_size"])
    candidates = [
        {"target_pattern": "prelude_layers.*.experts.*.gate.weight", "shape": [intermediate, hidden]},
        {"target_pattern": "prelude_layers.*.experts.*.up.weight", "shape": [intermediate, hidden]},
        {"target_pattern": "prelude_layers.*.experts.*.down.weight", "shape": [hidden, intermediate]},
        {"target_pattern": "core_layers.*.experts.*.gate.weight", "shape": [intermediate, hidden]},
        {"target_pattern": "core_layers.*.experts.*.up.weight", "shape": [intermediate, hidden]},
        {"target_pattern": "core_layers.*.experts.*.down.weight", "shape": [hidden, intermediate]},
        {"target_pattern": "coda_layers.*.experts.*.gate.weight", "shape": [intermediate, hidden]},
        {"target_pattern": "coda_layers.*.experts.*.up.weight", "shape": [intermediate, hidden]},
        {"target_pattern": "coda_layers.*.experts.*.down.weight", "shape": [hidden, intermediate]},
    ]
    exact_shape_candidates = [item for item in candidates if item["shape"] == source_shape]
    source_layers = source_cfg.get("layers")
    source_experts = source_cfg.get("experts")
    differences = []
    if source_layers is not None and int(source_layers) != int(target["effective_layers"]):
        differences.append("layer_topology_mismatch")
    if source_experts is not None and int(source_experts) != int(target["num_experts"]):
        differences.append("expert_count_mismatch")
    if not exact_shape_candidates:
        differences.append("no_exact_target_tensor_shape")
    differences.append("source_tensor_semantics_not_approved_for_direct_copy")

    return {
        "status": "DISTILLATION_REQUIRED_NO_DIRECT_COPY",
        "source_model": source_report.get("source_model"),
        "source_revision": source_report.get("source_revision"),
        "source_tensor_key": tensor.get("packed_key"),
        "source_logical_shape": source_shape,
        "target_architecture": target["model_type"],
        "target_architecture_version": target["architecture_version"],
        "target_effective_layers": target["effective_layers"],
        "target_num_experts": target["num_experts"],
        "target_hidden_size": hidden,
        "target_expert_intermediate_size": intermediate,
        "exact_shape_candidates": exact_shape_candidates,
        "incompatibilities": differences,
        "raw_tensor_transfer_allowed": False,
        "neurocore_parameters_modified": False,
        "next_valid_path": "teacher_sequence_distillation_or_explicitly_reviewed_architecture_conversion",
    }


def register_decoded_tensor(
    source_report: Mapping[str, Any],
    decoded_tensor_path: str | Path,
    atlas_dir: str | Path,
    *,
    target_config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Verify and persist one real decoded tensor as an immutable Atlas atom."""
    if source_report.get("status") != "REAL_KIMI_MXFP4_GROUP_READ_AND_DECODED":
        raise ValueError("Atlas accepts only successful real-checkpoint decode reports")
    model = str(source_report.get("source_model") or "").strip()
    revision = str(source_report.get("source_revision") or "")
    if not model or not _REVISION_RE.fullmatch(revision):
        raise ValueError("source model and immutable 40-character revision are required")
    tensor = dict(source_report.get("tensor_pair") or {})
    full = dict(tensor.get("full_tensor_decode") or {})
    key = str(tensor.get("packed_key") or "")
    source_shard = str(tensor.get("packed_shard") or "")
    scale_key = str(tensor.get("scale_key") or "")
    if not key.endswith(".weight_packed") or not scale_key.endswith(".weight_scale"):
        raise ValueError("Atlas requires a packed tensor and its paired scale tensor")
    if not source_shard.endswith(".safetensors"):
        raise ValueError("invalid source shard name")
    logical_shape = full.get("decoded_shape")
    if not isinstance(logical_shape, list) or len(logical_shape) < 2:
        raise ValueError("decoded logical tensor shape is missing")
    value_count = 1
    for dim in logical_shape:
        if isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0:
            raise ValueError("decoded shape dimensions must be positive integers")
        value_count *= dim
    expected_bytes = value_count * 4
    if int(full.get("decoded_bytes", -1)) != expected_bytes:
        raise ValueError("decoded byte count does not agree with logical tensor shape")
    expected_hash = str(full.get("decoded_tensor_sha256") or "")
    packed_hash = str(full.get("packed_payload_sha256") or "")
    scale_hash = str(full.get("scale_payload_sha256") or "")
    if not all(_SHA256_RE.fullmatch(item) for item in (expected_hash, packed_hash, scale_hash)):
        raise ValueError("source report has invalid SHA-256 provenance")

    source_file = Path(decoded_tensor_path).expanduser().resolve()
    if not source_file.is_file() or source_file.stat().st_size != expected_bytes:
        raise ValueError("decoded tensor blob missing or has wrong byte length")
    actual_hash = sha256_file(source_file)
    if actual_hash != expected_hash:
        raise ValueError("decoded tensor blob SHA-256 does not match verified probe report")

    identity = f"{model}@{revision}:{key}"
    atom_id = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:32]
    root = Path(atlas_dir).expanduser().resolve()
    blobs = root / "blobs"
    records = root / "records"
    blobs.mkdir(parents=True, exist_ok=True)
    records.mkdir(parents=True, exist_ok=True)
    blob_relative = Path("blobs") / f"{atom_id}.f32"
    blob_destination = root / blob_relative
    if blob_destination.exists():
        if blob_destination.stat().st_size != expected_bytes or sha256_file(blob_destination) != expected_hash:
            raise ValueError("existing Atlas atom blob differs from this source; refusing overwrite")
    else:
        temporary = blob_destination.with_name(blob_destination.name + ".tmp")
        try:
            with source_file.open("rb") as src, temporary.open("wb") as dst:
                shutil.copyfileobj(src, dst, length=8 * 1024 * 1024)
                dst.flush()
                os.fsync(dst.fileno())
            if temporary.stat().st_size != expected_bytes or sha256_file(temporary) != expected_hash:
                raise ValueError("copied Atlas blob failed size/hash verification")
            os.replace(temporary, blob_destination)
        finally:
            temporary.unlink(missing_ok=True)

    target = dict(target_config or neurocore_default_target_config())
    mapping = assess_neurocore_mapping(source_report, target)
    mapping_id = hashlib.sha256(
        f"{atom_id}:{canonical_json(target)}".encode("utf-8")
    ).hexdigest()[:32]
    layer_match = re.search(r"\\.layers\\.(\\d+)\\.", key)
    expert_match = re.search(r"\\.experts\\.(\\d+)\\.", key)
    source_layer = int(layer_match.group(1)) if layer_match else None
    source_expert = int(expert_match.group(1)) if expert_match else None

    atom_record = {
        "schema_version": 1,
        "atom_id": atom_id,
        "source_model": model,
        "source_revision": revision,
        "source_tensor_key": key,
        "source_scale_key": scale_key,
        "source_layer": source_layer,
        "source_expert": source_expert,
        "source_shard": source_shard,
        "stored_shape": tensor.get("packed_shape"),
        "logical_shape": logical_shape,
        "stored_dtype": tensor.get("stored_dtype"),
        "quantization": source_report.get("config", {}).get("quantization"),
        "group_size": tensor.get("group_size"),
        "value_count": value_count,
        "decoded_dtype": full.get("decoded_dtype"),
        "decoded_bytes": expected_bytes,
        "packed_payload_sha256": packed_hash,
        "scale_payload_sha256": scale_hash,
        "decoded_tensor_sha256": expected_hash,
        "blob_relative_path": str(blob_relative),
        "mapping_id": mapping_id,
        "mapping": mapping,
        "mutations": {
            "source_checkpoint_modified": False,
            "neurocore_parameters_modified": False,
            "weight_transfer_performed": False,
            "training_started": False,
        },
    }
    record_path = records / f"{atom_id}.json"
    record_tmp = record_path.with_name(record_path.name + ".tmp")
    record_tmp.write_text(json.dumps(atom_record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(record_tmp, record_path)

    db_path = root / "shared_tensor_atlas.sqlite3"
    db = _connect(db_path)
    try:
        with db:
            old = db.execute("SELECT decoded_sha256,blob_relative_path FROM atoms WHERE atom_id=?",
                             (atom_id,)).fetchone()
            if old and (old["decoded_sha256"] != expected_hash or old["blob_relative_path"] != str(blob_relative)):
                raise ValueError("existing Atlas database atom provenance mismatch")
            db.execute(
                """INSERT OR IGNORE INTO atoms(
                    atom_id,source_model,source_revision,source_tensor_key,source_layer,source_expert,
                    source_shard,stored_shape_json,logical_shape_json,stored_dtype,quantization,
                    group_size,value_count,decoded_bytes,packed_sha256,scale_sha256,decoded_sha256,
                    blob_relative_path
                ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (atom_id, model, revision, key, atom_record["source_layer"], atom_record["source_expert"],
                 source_shard, canonical_json(tensor.get("packed_shape")),
                 canonical_json(logical_shape), str(tensor.get("stored_dtype")),
                 str(source_report.get("config", {}).get("quantization")), int(tensor.get("group_size", 0)),
                 value_count, expected_bytes, packed_hash, scale_hash, expected_hash, str(blob_relative)),
            )
            db.execute(
                """INSERT OR REPLACE INTO mappings(
                    mapping_id,atom_id,target_architecture,target_config_json,decision_json
                ) VALUES(?,?,?,?,?)""",
                (mapping_id, atom_id, str(target["model_type"]), canonical_json(target),
                 canonical_json(mapping)),
            )
    finally:
        db.close()

    return {
        "status": "SOURCE_ATOM_REGISTERED_MAPPING_REQUIRES_DISTILLATION",
        "atom_id": atom_id,
        "atlas_root": str(root),
        "blob_path": str(blob_destination),
        "blob_bytes": expected_bytes,
        "decoded_sha256": expected_hash,
        "record_path": str(record_path),
        "database_path": str(db_path),
        "mapping": mapping,
        "raw_tensor_transfer_allowed": False,
        "neurocore_parameters_modified": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--decoded-tensor", type=Path, required=True)
    parser.add_argument("--atlas-dir", type=Path, default=Path("artifacts/neurocore-shared-tensor-atlas"))
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    result = register_decoded_tensor(report, args.decoded_tensor, args.atlas_dir)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
