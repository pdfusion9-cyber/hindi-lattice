"""Deterministically partition an approved SFT train set into disjoint federated shards."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").split("\n"), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        required = ("id", "language", "task", "prompt", "response")
        if not all(isinstance(row.get(k), str) and row[k].strip() for k in required):
            raise ValueError(f"invalid row in {path}:{line_no}")
        rows.append(row)
    if not rows:
        raise ValueError(f"empty JSONL: {path}")
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError(f"duplicate row IDs in {path}")
    return rows


def encode_jsonl(rows: list[dict[str, Any]]) -> bytes:
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode("utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--runners", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20261219)
    args = parser.parse_args()
    if not 2 <= args.runners <= 20:
        raise ValueError("runners must be between 2 and 20")

    source_manifest_path = args.data_dir / "manifest.json"
    source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    train_path = args.data_dir / "train.jsonl"
    validation_path = args.data_dir / "validation.jsonl"
    train_bytes = train_path.read_bytes()
    validation_bytes = validation_path.read_bytes()
    if sha(train_bytes) != source_manifest.get("train_sha256"):
        raise ValueError("global train SHA-256 does not match source manifest")
    if sha(validation_bytes) != source_manifest.get("validation_sha256"):
        raise ValueError("validation SHA-256 does not match source manifest")
    train_rows = read_jsonl(train_path)
    validation_rows = read_jsonl(validation_path)
    if len(train_rows) != source_manifest.get("train_rows"):
        raise ValueError("global train row count mismatch")
    if len(validation_rows) != source_manifest.get("validation_rows"):
        raise ValueError("global validation row count mismatch")
    train_ids = {r["id"] for r in train_rows}
    validation_ids = {r["id"] for r in validation_rows}
    if not train_ids.isdisjoint(validation_ids):
        raise ValueError("global train/validation overlap detected")
    if source_manifest.get("permissions", {}).get("cpu_mechanics_pilot_only") is not True:
        raise PermissionError("source manifest does not authorize the bounded CPU pilot")
    if source_manifest.get("permissions", {}).get("scale_training_approved") is not False:
        raise PermissionError("scale training must remain unapproved in this round")

    buckets: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in train_rows:
        buckets[(row["language"], row["task"])].append(row)
    keys = sorted(buckets)
    for index, key in enumerate(keys):
        random.Random(args.seed + index * 104729).shuffle(buckets[key])

    shards: list[list[dict[str, Any]]] = [[] for _ in range(args.runners)]
    cursor = 0
    while any(buckets[key] for key in keys):
        for key in keys:
            if buckets[key]:
                shards[cursor % args.runners].append(buckets[key].pop())
                cursor += 1

    flattened_ids = [row["id"] for shard in shards for row in shard]
    if len(flattened_ids) != len(train_rows) or len(set(flattened_ids)) != len(train_rows):
        raise RuntimeError("sharding did not preserve every global training row exactly once")
    if set(flattened_ids) != train_ids:
        raise RuntimeError("sharded training IDs differ from original training IDs")
    sizes = [len(shard) for shard in shards]
    if max(sizes) - min(sizes) > 1 or any(size == 0 for size in sizes):
        raise RuntimeError(f"unbalanced or empty runner shards: {sizes}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "train.jsonl").write_bytes(train_bytes)
    (args.output_dir / "validation.jsonl").write_bytes(validation_bytes)
    (args.output_dir / "source_manifest.json").write_text(
        json.dumps(source_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    shard_records = []
    for runner_id, rows in enumerate(shards):
        runner_dir = args.output_dir / f"runner-{runner_id:02d}"
        runner_dir.mkdir(parents=True, exist_ok=True)
        shard_bytes = encode_jsonl(rows)
        (runner_dir / "train.jsonl").write_bytes(shard_bytes)
        (runner_dir / "validation.jsonl").write_bytes(validation_bytes)
        language_counts = dict(Counter(r["language"] for r in rows + validation_rows))
        partition_counts = {
            "train": dict(Counter(r["language"] for r in rows)),
            "validation": dict(Counter(r["language"] for r in validation_rows)),
        }
        local_manifest = dict(source_manifest)
        local_manifest.update({
            "train_rows": len(rows),
            "validation_rows": len(validation_rows),
            "languages": language_counts,
            "partition_language_counts": partition_counts,
            "train_sha256": sha(shard_bytes),
            "validation_sha256": sha(validation_bytes),
            "federated": {
                "round_id": "neurocore-federated-round-001",
                "runner_id": runner_id,
                "num_runners": args.runners,
                "shard_seed": args.seed,
                "global_train_sha256": source_manifest["train_sha256"],
                "shard_train_sha256": sha(shard_bytes),
                "shard_row_ids_sha256": sha(
                    "\\n".join(sorted(r["id"] for r in rows)).encode("utf-8")
                ),
                "shard_rows": len(rows),
                "aggregation": "shared-A LoRA-B weighted parameter averaging",
            },
        })
        (runner_dir / "manifest.json").write_text(
            json.dumps(local_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        shard_records.append({
            "runner_id": runner_id,
            "directory": runner_dir.name,
            "train_rows": len(rows),
            "train_sha256": sha(shard_bytes),
            "row_ids": [r["id"] for r in rows],
            "language_counts": dict(Counter(r["language"] for r in rows)),
            "task_counts": dict(Counter(r["task"] for r in rows)),
        })

    global_record = {
        "status": "20_DISJOINT_SHARDS_READY",
        "round_id": "neurocore-federated-round-001",
        "runners": args.runners,
        "source_count": len(source_manifest.get("sources", [])),
        "global_train_rows": len(train_rows),
        "validation_rows_shared_read_only": len(validation_rows),
        "per_runner_train_rows": sizes,
        "global_train_sha256": source_manifest["train_sha256"],
        "validation_sha256": source_manifest["validation_sha256"],
        "shard_seed": args.seed,
        "total_optimizer_steps_authorized_for_round": 20,
        "optimizer_steps_per_runner": 1,
        "base_weights_trainable": False,
        "production_merge_approved": False,
        "raw_source_rows_redistribution_allowed": False,
        "shards": shard_records,
    }
    (args.output_dir / "federated_manifest.json").write_text(
        json.dumps(global_record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "status": global_record["status"],
        "runners": args.runners,
        "global_train_rows": len(train_rows),
        "validation_rows": len(validation_rows),
        "per_runner_train_rows": sizes,
        "global_train_sha256": source_manifest["train_sha256"],
        "all_train_rows_assigned_once": True,
        "train_validation_disjoint": True,
        "optimizer_steps_per_runner": 1,
        "total_optimizer_steps": 20,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
