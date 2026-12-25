#!/usr/bin/env python3
"""Build a deterministic, range-based sampling plan for the complete Kimi weight map.

This planner does not download or compress weights. It verifies the complete
Safetensors inventory, pairs MXFP4 packed/scale tensors, selects stratified
real-weight samples, and balances sample/full-shard work over CPU workers.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

MODEL_ID = "moonshotai/Kimi-K3.1-Pro"
REVISION = "c51ef0766d2cef8b78c972f97710245f9866c939"
EXPERT_RE = re.compile(r"(?:experts|routed_experts)\.(\d+)\.")
LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)(?:\.|$)")
PROJECTION_RE = re.compile(r"\.(w1|w2|w3)\.weight_packed$", re.IGNORECASE)


def _product(shape: list[int]) -> int:
    if not isinstance(shape, list) or not shape:
        raise ValueError("tensor shape must be a non-empty list")
    if any(type(value) is not int or value <= 0 for value in shape):
        raise ValueError("tensor shape dimensions must be positive integers")
    return math.prod(shape)


def _sample_experts(available: list[int], count: int) -> list[int]:
    if count >= len(available):
        return list(available)
    if count == 1:
        return [available[len(available) // 2]]
    indexes = sorted({round(i * (len(available) - 1) / (count - 1)) for i in range(count)})
    return [available[index] for index in indexes]


def _assign_lpt(items: list[tuple[str, int]], workers: int) -> list[dict[str, Any]]:
    assignments = [
        {"worker_id": index, "items": [], "assigned_bytes": 0, "item_count": 0}
        for index in range(workers)
    ]
    for name, size in sorted(items, key=lambda item: (-item[1], item[0])):
        target = min(assignments, key=lambda item: (item["assigned_bytes"], item["worker_id"]))
        target["items"].append(name)
        target["assigned_bytes"] += size
        target["item_count"] += 1
    for target in assignments:
        target["items"].sort()
    return assignments


def build_sampling_plan(
    catalog: dict[str, Any],
    *,
    workers: int = 12,
    experts_per_layer: int = 8,
    sample_rows: int = 4,
    atom_dim: int = 32,
    chunk_bytes: int = 8 * 1024 * 1024,
    compression_target: int = 10_000,
    hard_cap_bytes: int = 1_000_000_000,
) -> dict[str, Any]:
    if catalog.get("schema") != "neurocore.kimi.global_atom_fabric.tensor_map.v1":
        raise ValueError("unsupported tensor-map schema")
    if catalog.get("headers_validated") is not True:
        raise ValueError("full weight sampling requires all Safetensors headers to be validated")
    tensors = catalog.get("tensors")
    shards = catalog.get("shards")
    if not isinstance(tensors, dict) or not tensors or not isinstance(shards, dict) or not shards:
        raise ValueError("complete tensor and shard inventories are required")
    for name, value in (("workers", workers), ("experts_per_layer", experts_per_layer),
                        ("sample_rows", sample_rows), ("atom_dim", atom_dim),
                        ("chunk_bytes", chunk_bytes), ("compression_target", compression_target),
                        ("hard_cap_bytes", hard_cap_bytes)):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")

    indexed_bytes = 0
    logical_parameters = 0
    storage_bytes: Counter[str] = Counter()
    per_shard_bytes: Counter[str] = Counter()
    per_shard_tensors: Counter[str] = Counter()
    for name, record in tensors.items():
        if not isinstance(name, str) or not name or not isinstance(record, dict):
            raise ValueError("invalid tensor record")
        shard = record.get("shard")
        if shard not in shards:
            raise ValueError(f"{name}: referenced shard is absent")
        payload_bytes = record.get("payload_bytes")
        if type(payload_bytes) is not int or payload_bytes < 0:
            raise ValueError(f"{name}: invalid payload byte count")
        start, end = record.get("payload_start"), record.get("payload_end")
        if type(start) is not int or type(end) is not int or end - start != payload_bytes:
            raise ValueError(f"{name}: payload byte range does not reconcile")
        indexed_bytes += payload_bytes
        storage_bytes[record.get("storage_kind", "unknown")] += payload_bytes
        per_shard_bytes[shard] += payload_bytes
        per_shard_tensors[shard] += 1
        kind = record.get("storage_kind")
        if kind == "mxfp4_packed":
            logical_parameters += payload_bytes * 2
        elif kind == "mxfp4_e8m0_scale":
            pass
        else:
            logical_parameters += _product(record.get("shape"))

    declared_bytes = catalog.get("indexed_payload_bytes")
    if type(declared_bytes) is not int or declared_bytes != indexed_bytes:
        raise ValueError("indexed payload byte total does not match tensor records")
    if set(per_shard_bytes) != set(shards):
        raise ValueError("one or more declared shards have no indexed tensors")
    for shard, meta in shards.items():
        if int(meta.get("payload_bytes", -1)) != per_shard_bytes[shard]:
            raise ValueError(f"{shard}: per-shard payload byte total does not reconcile")
        if int(meta.get("tensor_count", -1)) != per_shard_tensors[shard]:
            raise ValueError(f"{shard}: per-shard tensor count does not reconcile")

    paired_count = 0
    pair_tasks: list[dict[str, Any]] = []
    by_layer_projection: dict[tuple[int, str], dict[int, str]] = defaultdict(dict)
    for name, record in tensors.items():
        if record.get("storage_kind") != "mxfp4_packed":
            continue
        if not name.endswith(".weight_packed"):
            raise ValueError(f"{name}: MXFP4 packed key has unexpected suffix")
        scale_name = name[:-len(".weight_packed")] + ".weight_scale"
        scale = tensors.get(scale_name)
        if not isinstance(scale, dict) or scale.get("storage_kind") != "mxfp4_e8m0_scale":
            raise ValueError(f"{name}: matching MXFP4 scale tensor is missing")
        packed_shape = record.get("shape")
        scale_shape = scale.get("shape")
        if not isinstance(packed_shape, list) or len(packed_shape) < 2:
            raise ValueError(f"{name}: packed tensor rank must be at least two")
        if not isinstance(scale_shape, list) or scale_shape != packed_shape[:-1] + [packed_shape[-1] * 2 // 32]:
            raise ValueError(f"{name}: packed/scale shape pairing is invalid")
        if record.get("dtype") != "U8" or scale.get("dtype") != "U8":
            raise ValueError(f"{name}: MXFP4 packed and scale records must use U8 storage")
        if (record["payload_bytes"] != _product(packed_shape)
                or scale["payload_bytes"] != _product(scale_shape)):
            raise ValueError(f"{name}: packed/scale payload sizes do not match shapes")
        paired_count += 1

        layer_match = LAYER_RE.search(name)
        expert_match = EXPERT_RE.search(name)
        projection_match = PROJECTION_RE.search(name)
        if layer_match and expert_match and projection_match:
            layer_id = int(layer_match.group(1))
            expert_id = int(expert_match.group(1))
            projection = projection_match.group(1).lower()
            by_layer_projection[(layer_id, projection)][expert_id] = name

    sample_tasks = []
    for (layer_id, projection), expert_map in sorted(by_layer_projection.items()):
        available = sorted(expert_map)
        chosen = _sample_experts(available, experts_per_layer)
        for expert_id in chosen:
            packed_name = expert_map[expert_id]
            packed = tensors[packed_name]
            scale_name = packed_name[:-len(".weight_packed")] + ".weight_scale"
            scale = tensors[scale_name]
            packed_shape = packed["shape"]
            scale_shape = scale["shape"]
            rows = math.prod(packed_shape[:-1])
            row_count = min(sample_rows, rows)
            row_start = ((layer_id * 17) + (expert_id * 13) + ({"w1": 3, "w2": 7, "w3": 11}[projection])) % (rows - row_count + 1)
            packed_row_bytes = packed_shape[-1]
            scale_row_bytes = scale_shape[-1]
            sample_tasks.append({
                "task_id": f"L{layer_id:03d}-E{expert_id:03d}-{projection}",
                "layer": layer_id,
                "expert": expert_id,
                "projection": projection,
                "packed_key": packed_name,
                "scale_key": scale_name,
                "packed_shard": packed["shard"],
                "scale_shard": scale["shard"],
                "packed_payload_start": packed["payload_start"],
                "scale_payload_start": scale["payload_start"],
                "packed_shape": packed_shape,
                "scale_shape": scale_shape,
                "row_start": row_start,
                "sample_rows": row_count,
                "packed_row_bytes": packed_row_bytes,
                "scale_row_bytes": scale_row_bytes,
                "packed_range_start": packed["payload_start"] + row_start * packed_row_bytes,
                "packed_range_end": packed["payload_start"] + (row_start + row_count) * packed_row_bytes - 1,
                "scale_range_start": scale["payload_start"] + row_start * scale_row_bytes,
                "scale_range_end": scale["payload_start"] + (row_start + row_count) * scale_row_bytes - 1,
                "source_sample_bytes": row_count * (packed_row_bytes + scale_row_bytes),
            })

    if not sample_tasks:
        raise ValueError("no routed-expert W1/W2/W3 MXFP4 tensors found for global dictionary sampling")

    worker_sample_assignments = [
        {"worker_id": index, "task_ids": [], "assigned_sample_bytes": 0, "task_count": 0}
        for index in range(workers)
    ]
    for task in sorted(sample_tasks, key=lambda item: (-item["source_sample_bytes"], item["task_id"])):
        target = min(worker_sample_assignments,
                     key=lambda item: (item["assigned_sample_bytes"], item["worker_id"]))
        target["task_ids"].append(task["task_id"])
        target["assigned_sample_bytes"] += task["source_sample_bytes"]
        target["task_count"] += 1
    for assignment in worker_sample_assignments:
        assignment["task_ids"].sort()

    shard_assignments = _assign_lpt(
        [(name, int(meta["payload_bytes"])) for name, meta in shards.items()],
        workers,
    )
    for assignment in shard_assignments:
        assignment["tensor_count"] = sum(per_shard_tensors[name] for name in assignment["items"])
        assignment["shard_count"] = assignment["item_count"]

    fp16_baseline_bytes = logical_parameters * 2
    report = {
        "schema": "neurocore.kimi.full_weight_sampling_plan.v1",
        "status": "SAMPLE_PLAN_ONLY_NO_WEIGHT_COMPRESSION",
        "model_id": catalog.get("model_id", MODEL_ID),
        "revision": catalog.get("revision", REVISION),
        "headers_validated": True,
        "inventory": {
            "tensor_count": len(tensors),
            "shard_count": len(shards),
            "logical_parameter_count": logical_parameters,
            "logical_parameter_count_trillions": logical_parameters / 1e12,
            "indexed_payload_bytes": indexed_bytes,
            "storage_bytes": dict(sorted(storage_bytes.items())),
            "mxfp4_packed_tensor_count": paired_count,
        },
        "targets": {
            "fp16_baseline_bytes": fp16_baseline_bytes,
            "ten_thousand_x_from_fp16_bytes": math.ceil(fp16_baseline_bytes / compression_target),
            "ten_thousand_x_from_checkpoint_bytes": math.ceil(indexed_bytes / compression_target),
            "hard_cap_bytes": hard_cap_bytes,
            "effective_ratio_at_hard_cap_from_fp16": fp16_baseline_bytes / hard_cap_bytes,
            "effective_ratio_at_hard_cap_from_checkpoint": indexed_bytes / hard_cap_bytes,
            "compression_target": compression_target,
        },
        "streaming": {
            "workers": workers,
            "chunk_bytes": chunk_bytes,
            "full_shard_processing_requires_streaming": True,
            "one_global_dictionary_required": True,
            "source_shards_downloaded_by_this_plan": 0,
        },
        "sampling": {
            "atom_dim": atom_dim,
            "experts_per_layer_per_projection": experts_per_layer,
            "sample_rows_per_tensor": sample_rows,
            "task_count": len(sample_tasks),
            "layers_covered": sorted({task["layer"] for task in sample_tasks}),
            "projection_counts": dict(sorted(Counter(task["projection"] for task in sample_tasks).items())),
            "expert_ids_per_layer": {
                str(layer): sorted({task["expert"] for task in sample_tasks if task["layer"] == layer})
                for layer in sorted({task["layer"] for task in sample_tasks})
            },
            "total_source_sample_bytes": sum(task["source_sample_bytes"] for task in sample_tasks),
            "worker_assignments": worker_sample_assignments,
            "tasks": sample_tasks,
        },
        "full_shard_assignments": shard_assignments,
    }
    canonical = json.dumps(report, sort_keys=True, separators=(",", ":")).encode("utf-8")
    report["plan_sha256"] = hashlib.sha256(canonical).hexdigest()
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--experts-per-layer", type=int, default=8)
    parser.add_argument("--sample-rows", type=int, default=4)
    parser.add_argument("--atom-dim", type=int, default=32)
    parser.add_argument("--chunk-bytes", type=int, default=8 * 1024 * 1024)
    parser.add_argument("--compression-target", type=int, default=10_000)
    parser.add_argument("--hard-cap-bytes", type=int, default=1_000_000_000)
    args = parser.parse_args()
    catalog = json.loads(args.input.read_text(encoding="utf-8"))
    plan = build_sampling_plan(
        catalog, workers=args.workers, experts_per_layer=args.experts_per_layer,
        sample_rows=args.sample_rows, atom_dim=args.atom_dim,
        chunk_bytes=args.chunk_bytes, compression_target=args.compression_target,
        hard_cap_bytes=args.hard_cap_bytes,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    summary = {key: plan[key] for key in ("schema", "status", "inventory", "targets", "streaming")}
    summary["sampling"] = {key: value for key, value in plan["sampling"].items() if key != "tasks" and key != "expert_ids_per_layer"}
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
