#!/usr/bin/env python3
"""Build a pinned, safety-filtered Dhīr-2B critical-coding SFT corpus.

Training sources:
  * flytech/python-codes-25k at an immutable Hugging Face dataset revision.
  * Repository-authored defensive code-review examples.
The publisher declares MIT for the first source; raw rows are not redistributed.
This approval is internal research only, not a commercial or release approval.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download

DATASET_ID = "flytech/python-codes-25k"
DATASET_REVISION = "b9cf9ea8004d4cdffc96ac6e07bc4c7f4c0b52bb"
SOURCE_FILE = "python-codes-25k.jsonl"
SOURCE_SHA256 = "8dd3c107b692e95ed859785e682a18bac6b71e4cb65a05b3c136c4132fe29042"
APPROVAL_ID = "dhir2b-critical-coding-internal-240m-15runner-20270101"

EMAIL_RE = re.compile(r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b")
PHONE_RE = re.compile(r"(?<!\d)(?:\+?\d[\d .()-]{8,}\d)(?!\d)")
SECRET_RE = re.compile(
    r"(?i)(?:\bAKIA[0-9A-Z]{16}\b|\bsk-[A-Za-z0-9_-]{20,}\b|"
    r"-----BEGIN (?:RSA |OPENSSH )?PRIVATE KEY-----|"
    r"\b(?:api[_-]?key|access[_-]?token|password)\s*[:=]\s*['\"][^'\"]{8,})"
)
UNSAFE_CODE_RE = re.compile(
    r"(?is)(?:\bos\.system\s*\(|\bsubprocess\.(?:Popen|run|call|check_output)\s*\(|"
    r"\beval\s*\(|\bexec\s*\(|\bctypes\.|\bwinreg\.|"
    r"\bshutil\.rmtree\s*\(|\bsocket\.(?:socket|create_connection)\s*\(|"
    r"\b(?:curl|wget)\b[^\n]{0,160}\|\s*(?:sh|bash)\b|"
    r"\brm\s+-rf\b|\bmkfs(?:\.\w+)?\b|\bformat\s+[A-Za-z]:)"
)
MAX_FIELD_CHARS = 12000


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def contains_sensitive_pattern(text: str) -> bool:
    return bool(EMAIL_RE.search(text) or PHONE_RE.search(text) or SECRET_RE.search(text))


def safe_python_instruction(instruction: str, context: str, output: str) -> bool:
    if not instruction.strip() or not output.strip():
        return False
    if max(len(instruction), len(context), len(output)) > MAX_FIELD_CHARS:
        return False
    joined = "\n".join((instruction, context, output))
    if contains_sensitive_pattern(joined):
        return False
    if UNSAFE_CODE_RE.search(output):
        return False
    return True


def normalize_python_row(row: dict[str, Any], index: int) -> dict[str, str] | None:
    instruction = row.get("instruction")
    context = row.get("input", "")
    output = row.get("output")
    if not isinstance(instruction, str) or not isinstance(context, str) or not isinstance(output, str):
        return None
    if not safe_python_instruction(instruction, context, output):
        return None
    prompt = instruction.strip()
    if context.strip():
        prompt += "\n\nInput/context:\n" + context.strip()
    response = output.strip()
    row_id = "flytech_" + hashlib.sha256(
        (prompt + "\0" + response).encode("utf-8")
    ).hexdigest()[:20]
    return {
        "id": row_id,
        "language": "en",
        "task": "python_code_generation",
        "prompt": prompt,
        "response": response,
        "source_dataset": DATASET_ID,
    }


def load_local_defensive_rows(repo_root: Path) -> tuple[list[dict[str, str]], list[dict[str, str]], dict[str, str]]:
    root = repo_root / "models/neurocore_edge/synthetic_sft"
    train_path = root / "expert20_critical_coding_cyber_defense.jsonl"
    validation_path = root / "expert20_critical_coding_cyber_defense_validation.jsonl"

    def load(path: Path) -> list[dict[str, str]]:
        rows = []
        for line_no, line in enumerate(path.read_text(encoding="utf-8").split("\n"), 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not all(isinstance(value.get(k), str) and value[k].strip()
                       for k in ("id", "language", "task", "prompt", "response")):
                raise ValueError(f"invalid defensive row at {path}:{line_no}")
            if value["language"] != "en" or value["task"] != "critical_coding_cyber_defense":
                raise ValueError(f"unexpected defensive corpus scope at {path}:{line_no}")
            if contains_sensitive_pattern(value["prompt"] + "\n" + value["response"]):
                raise ValueError(f"PII/secrets pattern found in defensive corpus row {value['id']}")
            if UNSAFE_CODE_RE.search(value["response"]):
                raise ValueError(f"unsafe execution pattern found in defensive row {value['id']}")
            rows.append({
                "id": str(value["id"]),
                "language": "en",
                "task": "critical_coding_cyber_defense",
                "prompt": value["prompt"],
                "response": value["response"],
                "source_dataset": "repository_authored_defensive_coding",
            })
        if len({row["id"] for row in rows}) != len(rows):
            raise ValueError(f"duplicate defensive row IDs in {path}")
        return rows

    train_rows = load(train_path)
    validation_rows = load(validation_path)
    if len(train_rows) != 21 or len(validation_rows) != 6:
        raise ValueError("repository defensive corpus row counts differ from reviewed 21/6 manifest")
    return train_rows, validation_rows, {
        "train_sha256": sha(train_path.read_bytes()),
        "validation_sha256": sha(validation_path.read_bytes()),
    }


def write_jsonl(path: Path, rows: list[dict[str, str]]) -> str:
    payload = b"".join(
        (json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
        for row in rows
    )
    path.write_bytes(payload)
    return sha(payload)


def build(output_dir: Path, repo_root: Path, seed: int = 20270101) -> dict[str, Any]:
    source_path = Path(hf_hub_download(
        repo_id=DATASET_ID,
        filename=SOURCE_FILE,
        revision=DATASET_REVISION,
        repo_type="dataset",
    ))
    raw = source_path.read_bytes()
    observed_sha = sha(raw)
    if observed_sha != SOURCE_SHA256:
        raise ValueError(
            f"pinned Python dataset SHA mismatch: expected {SOURCE_SHA256}, got {observed_sha}"
        )

    python_rows: list[dict[str, str]] = []
    seen: set[str] = set()
    raw_count = filtered_count = duplicate_count = 0
    for line_no, line in enumerate(raw.decode("utf-8").split("\n"), 1):
        if not line.strip():
            continue
        raw_count += 1
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"source JSONL is invalid at line {line_no}") from exc
        normalized = normalize_python_row(item, raw_count)
        if normalized is None:
            filtered_count += 1
            continue
        if normalized["id"] in seen:
            duplicate_count += 1
            continue
        seen.add(normalized["id"])
        python_rows.append(normalized)
    if raw_count < 10000 or len(python_rows) < 5000:
        raise ValueError(
            f"source corpus unexpectedly small after filtering: raw={raw_count}, kept={len(python_rows)}"
        )

    # Keep a deterministic, untouched held-out partition; the source has no public validation split.
    rng = random.Random(seed)
    rng.shuffle(python_rows)
    validation_count = min(256, max(128, len(python_rows) // 100))
    python_validation = python_rows[:validation_count]
    python_train = python_rows[validation_count:]

    defensive_train, defensive_validation, defensive_hashes = load_local_defensive_rows(repo_root)
    train_rows = python_train + defensive_train
    validation_rows = python_validation + defensive_validation
    rng.shuffle(train_rows)
    rng.shuffle(validation_rows)

    all_ids = [row["id"] for row in train_rows + validation_rows]
    if len(all_ids) != len(set(all_ids)):
        raise ValueError("train/validation IDs are duplicated or overlapping")
    output_dir.mkdir(parents=True, exist_ok=True)
    train_hash = write_jsonl(output_dir / "train.jsonl", train_rows)
    validation_hash = write_jsonl(output_dir / "validation.jsonl", validation_rows)
    languages = dict(Counter(row["language"] for row in train_rows + validation_rows))
    partitions = {
        "train": dict(Counter(row["language"] for row in train_rows)),
        "validation": dict(Counter(row["language"] for row in validation_rows)),
    }
    tasks = {
        "train": dict(Counter(row["task"] for row in train_rows)),
        "validation": dict(Counter(row["task"] for row in validation_rows)),
    }
    manifest = {
        "schema_version": 1,
        "dataset_id": "dhir2b_critical_coding_sft_15runner_v1",
        "training_id": APPROVAL_ID,
        "seed": seed,
        "source_count": 2,
        "sources": [
            {
                "dataset_id": DATASET_ID,
                "revision": DATASET_REVISION,
                "file": SOURCE_FILE,
                "source_sha256": SOURCE_SHA256,
                "declared_license": "MIT",
                "license_evidence_url": "https://huggingface.co/datasets/flytech/python-codes-25k/blob/b9cf9ea8004d4cdffc96ac6e07bc4c7f4c0b52bb/README.md",
                "license_status": "publisher_declared_MIT",
                "attribution_required": True,
                "raw_rows_redistribution_allowed": False,
                "source_rows_seen": raw_count,
                "rows_kept_after_safety_and_dedup_filter": len(python_rows),
                "rows_filtered": filtered_count,
                "duplicate_rows_dropped": duplicate_count,
                "validation_partition": "deterministic held-out sample drawn only from source train split",
                "commercial_training_allowed": False,
                "public_redistribution_allowed": False,
                "independent_row_provenance_review": False
            },
            {
                "dataset_id": "repository_authored_defensive_coding",
                "revision": "expert20-cyber-defense-candidate-v2-20261219",
                "declared_license": "repository_owner_authored",
                "source_training_rows": len(defensive_train),
                "source_validation_rows": len(defensive_validation),
                "train_source_sha256": defensive_hashes["train_sha256"],
                "validation_source_sha256": defensive_hashes["validation_sha256"],
                "commercial_training_allowed": False,
                "public_redistribution_allowed": False,
                "independent_review_claimed": False
            }
        ],
        "train_rows": len(train_rows),
        "validation_rows": len(validation_rows),
        "languages": languages,
        "partition_language_counts": partitions,
        "task_counts": tasks,
        "train_sha256": train_hash,
        "validation_sha256": validation_hash,
        "training_authorization": {
            "approved": True,
            "approval_id": APPROVAL_ID,
            "basis": "explicit_project_owner_instruction_in_conversation_2027-01-01",
            "scope": "internal_research_only",
            "optimizer_scope": "15-runner synchronized-start local-LoRA training with one final weighted aggregation round",
            "max_worker_walltime_minutes": 240,
            "base_model_id": "zenteiq-ai/Dhir-2B",
            "base_model_revision": "7cbe444cd1e45e25197cfa0f683b2cb575858169",
            "independent_human_review_claimed": False,
            "commercial_training_allowed": False,
            "public_redistribution_allowed": False,
            "production_merge_allowed": False
        },
        "permissions": {
            "cpu_mechanics_pilot_only": True,
            "internal_training_allowed": True,
            "scale_training_approved": False,
            "production_merge_approved": False,
            "commercial_training_approved": False,
            "public_redistribution_allowed": False
        },
        "raw_data_redistribution_allowed": False,
        "validation_used_for_optimizer_updates": False,
        "base_weights_trainable": False,
        "base_weights_merge_or_overwrite": False,
        "training_scope": "defensive critical coding, Python code generation, code review, secure-by-design",
        "excluded_capabilities": [
            "credential theft",
            "malware persistence",
            "unauthorized exploitation",
            "stealth or evasion",
            "weaponized exploit payloads"
        ],
        "pii_screen": "automated regex screening for email, phone-like, and common secret patterns; not a guarantee of zero PII",
        "code_safety_screen": "automated denylist of common shell execution, eval/exec, ctypes, destructive file operations, and direct socket execution patterns; not a full semantic security review"
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "status": "CRITICAL_CODING_DATASET_PREPARED_OWNER_AUTHORIZED_INTERNAL_ONLY",
        "train_rows": len(train_rows),
        "validation_rows": len(validation_rows),
        "source_rows_seen": raw_count,
        "python_rows_kept": len(python_rows),
        "python_rows_filtered": filtered_count,
        "defensive_train_rows": len(defensive_train),
        "defensive_validation_rows": len(defensive_validation),
        "train_sha256": train_hash,
        "validation_sha256": validation_hash,
        "training_authorized": True,
        "commercial_training_allowed": False,
        "production_merge_allowed": False,
        "raw_rows_uploaded": False
    }, ensure_ascii=False, indent=2))
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--seed", type=int, default=20270101)
    args = parser.parse_args()
    build(args.output_dir, args.repo_root, args.seed)


if __name__ == "__main__":
    main()
