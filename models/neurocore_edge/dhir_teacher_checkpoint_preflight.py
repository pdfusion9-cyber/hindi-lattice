#!/usr/bin/env python3
"""Resolve and audit an open Dhīr MoE teacher checkpoint without executing remote code.

Downloads only config/tokenizer/index/license/model-card/source-code metadata.
It does not download weight payloads, instantiate a model, modify the student, or train.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

TEACHER_ID = "zenteiq-ai/Dhir-5B-A1.7B"
TEACHER_EXPECTED_LICENSE = "apache-2.0"
STUDENT_ID = "zenteiq-ai/Dhir-2B"
STUDENT_REVISION = "7cbe444cd1e45e25197cfa0f683b2cb575858169"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return value


def normalize_config(config: dict[str, Any]) -> dict[str, Any]:
    sources = [config]
    for key in ("text_config", "language_config", "llm_config"):
        value = config.get(key)
        if isinstance(value, dict):
            sources.insert(0, value)

    aliases = {
        "model_type": ("model_type",),
        "vocab_size": ("vocab_size",),
        "hidden_size": ("hidden_size", "d_model", "dim"),
        "num_hidden_layers": ("num_hidden_layers", "num_layers", "n_layer"),
        "num_attention_heads": ("num_attention_heads", "num_heads", "n_head"),
        "num_key_value_heads": ("num_key_value_heads", "num_kv_heads"),
        "head_dim": ("head_dim",),
        "intermediate_size": ("intermediate_size", "ffn_dim"),
        "moe_intermediate_size": ("moe_intermediate_size", "expert_intermediate_size"),
        "num_experts": ("num_local_experts", "num_experts", "n_routed_experts"),
        "experts_per_token": ("num_experts_per_tok", "experts_per_token", "top_k"),
        "rope_theta": ("rope_theta", "rope_base"),
        "tie_word_embeddings": ("tie_word_embeddings",),
        "hidden_act": ("hidden_act", "hidden_activation"),
    }
    result = {}
    for canonical, choices in aliases.items():
        for source in sources:
            match = next((source[name] for name in choices if source.get(name) is not None), None)
            if match is not None:
                result[canonical] = match
                break
    return result


def vocab_fingerprint(tokenizer_file: Path) -> tuple[str, int, dict[int, str]]:
    data = load_json(tokenizer_file)
    model = data.get("model") or {}
    raw_vocab = model.get("vocab")
    by_id: dict[int, str] = {}
    if isinstance(raw_vocab, dict):
        for token, token_id in raw_vocab.items():
            if not isinstance(token, str) or isinstance(token_id, bool) or not isinstance(token_id, int):
                raise ValueError(f"invalid vocabulary entry in {tokenizer_file}")
            if token_id < 0 or token_id in by_id:
                raise ValueError(f"duplicate or negative token ID in {tokenizer_file}")
            by_id[token_id] = token
    elif isinstance(raw_vocab, list):
        for token_id, entry in enumerate(raw_vocab):
            token = entry[0] if isinstance(entry, (list, tuple)) and entry else entry
            if not isinstance(token, str):
                raise ValueError(f"invalid vocabulary item in {tokenizer_file}")
            by_id[token_id] = token
    else:
        raise ValueError(f"unsupported tokenizer vocabulary in {tokenizer_file}")

    for item in data.get("added_tokens") or []:
        if not isinstance(item, dict):
            raise ValueError("malformed added_tokens entry")
        token, token_id = item.get("content"), item.get("id")
        if not isinstance(token, str) or isinstance(token_id, bool) or not isinstance(token_id, int):
            raise ValueError("malformed added_tokens content/id")
        old = by_id.get(token_id)
        if old is not None and old != token:
            raise ValueError(f"added token conflicts at ID {token_id}")
        by_id[token_id] = token

    ids = sorted(by_id)
    if not ids or ids != list(range(len(ids))):
        raise ValueError("tokenizer IDs are not a complete contiguous sequence")
    canonical = json.dumps([[i, by_id[i]] for i in ids], ensure_ascii=False,
                           separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest(), len(by_id), by_id


def inspect_index(index_path: Path, siblings: set[str]) -> dict[str, Any]:
    if not index_path.is_file():
        raise FileNotFoundError("teacher has no model.safetensors.index.json")
    index = load_json(index_path)
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError("Safetensors index has no non-empty weight_map")
    if any(not isinstance(k, str) or not isinstance(v, str) for k, v in weight_map.items()):
        raise ValueError("Safetensors weight_map has malformed entries")
    shard_names = sorted(set(weight_map.values()))
    if any(Path(name).name != name or not name.endswith(".safetensors") for name in shard_names):
        raise ValueError("unsafe shard path in index")
    missing = sorted(set(shard_names) - siblings)
    if missing:
        raise FileNotFoundError(f"weight shards listed in index but not repository file list: {missing}")
    return {
        "index_file": index_path.name,
        "index_sha256": sha256_file(index_path),
        "tensor_key_count": len(weight_map),
        "unique_shard_count": len(shard_names),
        "shard_names": shard_names,
        "total_size_bytes": index.get("metadata", {}).get("total_size"),
        "weight_map": weight_map,
    }


def resolve_repo(repo_id: str, expected_revision: str | None, token: str | None,
                 download_dir: Path) -> dict[str, Any]:
    from huggingface_hub import HfApi, snapshot_download

    api = HfApi(token=token)
    info = api.model_info(repo_id=repo_id, revision=expected_revision or "main", files_metadata=True)
    revision = info.sha
    if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError(f"{repo_id}: Hub did not return an immutable 40-character revision")
    if expected_revision and revision != expected_revision:
        raise ValueError(f"{repo_id}: expected revision {expected_revision}, Hub resolved {revision}")

    siblings = sorted(item.rfilename for item in (info.siblings or []))
    wanted = [
        "config.json", "tokenizer.json", "tokenizer_config.json",
        "special_tokens_map.json", "model.safetensors.index.json",
        "README.md", "LICENSE", "LICENSE.txt", "NOTICE",
    ]
    # Include source files only as inert text for their SHA-256 provenance. Never import/execute them.
    source_files = [
        name for name in siblings
        if re.fullmatch(r"(?:configuration|modeling)_[A-Za-z0-9_]+\.py", name)
    ]
    allow = [name for name in wanted + source_files if name in siblings]
    if "config.json" not in allow or "tokenizer.json" not in allow:
        raise ValueError(f"{repo_id}@{revision} must publish config.json and tokenizer.json")
    local = Path(snapshot_download(
        repo_id=repo_id, revision=revision, token=token, allow_patterns=allow,
        local_dir=download_dir / repo_id.replace("/", "__"),
    ))
    file_hashes = {
        name: sha256_file(local / name)
        for name in allow if (local / name).is_file()
    }
    card_data = getattr(info, "card_data", None)
    card_data = card_data.to_dict() if hasattr(card_data, "to_dict") else (dict(card_data) if card_data else {})
    return {
        "model_id": repo_id,
        "resolved_revision": revision,
        "expected_revision": expected_revision,
        "siblings": siblings,
        "license_metadata": card_data.get("license"),
        "card_data": card_data,
        "metadata_dir": str(local),
        "file_hashes": file_hashes,
        "source_code_files": source_files,
        "config": load_json(local / "config.json"),
        "tokenizer_path": str(local / "tokenizer.json"),
        "tokenizer_sha256": file_hashes["tokenizer.json"],
        "tokenizer_vocab": vocab_fingerprint(local / "tokenizer.json"),
        "index_path": str(local / "model.safetensors.index.json") if (local / "model.safetensors.index.json").is_file() else None,
        "_siblings_set": set(siblings),
        "_local": local,
    }


def run_preflight(args: argparse.Namespace) -> dict[str, Any]:
    teacher = resolve_repo(args.teacher_model_id, args.teacher_revision, args.token, args.download_dir)
    student = resolve_repo(args.student_model_id, args.student_revision, args.token, args.download_dir)
    teacher_cfg = normalize_config(teacher["config"])
    student_cfg = normalize_config(student["config"])

    teacher_hash, teacher_vocab_size, teacher_vocab = teacher["tokenizer_vocab"]
    student_hash, student_vocab_size, student_vocab = student["tokenizer_vocab"]
    same_vocab = teacher_hash == student_hash and teacher_vocab == student_vocab and teacher_vocab_size == student_vocab_size

    required = {
        "hidden_size": 2560,
        "num_hidden_layers": 28,
        "num_attention_heads": 20,
        "num_key_value_heads": 5,
        "head_dim": 128,
        "vocab_size": 131072,
        "num_experts": 12,
        "experts_per_token": 2,
    }
    architecture_matches_expected = {
        key: teacher_cfg.get(key) == value for key, value in required.items()
    }
    license_id = str(teacher["license_metadata"] or "").casefold().replace("_", "-")
    license_metadata_ok = license_id in {"apache-2.0", "apache2", "apache"}
    index_report = None
    if teacher["index_path"]:
        index_report = inspect_index(Path(teacher["index_path"]), teacher["_siblings_set"])

    source_code_hashes = {
        name: teacher["file_hashes"].get(name)
        for name in teacher["source_code_files"]
    }
    model_impl_present = bool(source_code_hashes)

    report = {
        "schema_version": 1,
        "status": "METADATA_PREFLIGHT_ONLY",
        "teacher": {
            "model_id": teacher["model_id"],
            "resolved_revision": teacher["resolved_revision"],
            "config_sha256": teacher["file_hashes"]["config.json"],
            "config": teacher_cfg,
            "tokenizer_sha256": teacher_hash,
            "tokenizer_vocab_size": teacher_vocab_size,
            "tokenizer_files_sha256": {
                key: value for key, value in teacher["file_hashes"].items()
                if "tokenizer" in key or "special_tokens" in key
            },
            "license_metadata": teacher["license_metadata"],
            "license_metadata_is_apache_2": license_metadata_ok,
            "safetensors_index": index_report,
            "source_code_files": source_code_hashes,
            "remote_model_code_present_but_not_executed": model_impl_present,
        },
        "student": {
            "model_id": student["model_id"],
            "resolved_revision": student["resolved_revision"],
            "config_sha256": student["file_hashes"]["config.json"],
            "config": student_cfg,
            "tokenizer_sha256": student_hash,
            "tokenizer_vocab_size": student_vocab_size,
        },
        "compatibility": {
            "tokenizer_ids_and_strings_identical": same_vocab,
            "teacher_student_layer_count_equal": teacher_cfg.get("num_hidden_layers") == student_cfg.get("num_hidden_layers"),
            "teacher_width": teacher_cfg.get("hidden_size"),
            "student_width": student_cfg.get("hidden_size"),
            "teacher_is_moe": bool(teacher_cfg.get("num_experts")),
            "student_is_dense": not bool(student_cfg.get("num_experts")),
        },
        "expected_teacher_architecture_checks": architecture_matches_expected,
        "ready_for_architecture_source_review": bool(
            same_vocab and all(architecture_matches_expected.values())
            and license_metadata_ok and index_report and model_impl_present
        ),
        "safety": {
            "remote_code_executed": False,
            "weight_payloads_downloaded": False,
            "teacher_model_instantiated": False,
            "student_checkpoint_modified": False,
            "training_started": False,
        },
        "next_required_action": (
            "Review and vendor the exact teacher modeling implementation by its hashes, "
            "then run teacher forward-pass and paired activation parity tests before training."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--teacher-model-id", default=TEACHER_ID)
    parser.add_argument("--teacher-revision", default=None, help="optional immutable revision; absent means resolve main and record its SHA")
    parser.add_argument("--student-model-id", default=STUDENT_ID)
    parser.add_argument("--student-revision", default=STUDENT_REVISION)
    parser.add_argument("--token", default=None)
    parser.add_argument("--download-dir", type=Path, default=Path("artifacts/dhir-teacher-preflight/downloads"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/dhir-teacher-preflight/report.json"))
    args = parser.parse_args()
    import os
    args.token = args.token or os.environ.get("HF_TOKEN")
    report = run_preflight(args)
    print(json.dumps({
        "teacher": report["teacher"]["model_id"],
        "teacher_revision": report["teacher"]["resolved_revision"],
        "student_revision": report["student"]["resolved_revision"],
        "license_ok": report["teacher"]["license_metadata_is_apache_2"],
        "tokenizer_identical": report["compatibility"]["tokenizer_ids_and_strings_identical"],
        "teacher_safetensors_shards": (report["teacher"]["safetensors_index"] or {}).get("unique_shard_count"),
        "teacher_code_files_not_executed": report["teacher"]["source_code_files"],
        "ready_for_architecture_source_review": report["ready_for_architecture_source_review"],
        "training_started": report["safety"]["training_started"],
        "output": str(args.output),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
