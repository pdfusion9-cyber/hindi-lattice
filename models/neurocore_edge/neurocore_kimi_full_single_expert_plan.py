#!/usr/bin/env python3
"""Build a 20-worker plan for one complete real-Kimi routed expert MLP.

All W1/W3 intermediate rows and all W2 output rows for one expert are fetched.
Eight real router rows plus the full correction-bias vector are sampled so the
runtime can identify the target expert among those eight candidates. This is
not a full MoE layer: only one expert's full matrices and eight router rows are
mapped.
"""
from __future__ import annotations
import argparse, hashlib, json, math
from collections import Counter
from pathlib import Path
from typing import Any

MODEL_ID = "moonshotai/Kimi-K3.1-Pro"
REVISION = "c51ef0766d2cef8b78c972f97710245f9866c939"
SCHEMA = "neurocore.kimi.family_wide_weight_sample_plan.v1"

def canonical_bytes(x: Any) -> bytes:
    return json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()

def sha(x: bytes) -> str:
    return hashlib.sha256(x).hexdigest()

def native_rows(source: dict, task_id: str, start_row: int, rows: int) -> dict:
    task = dict(source)
    shape = task["stored_shape"]
    dtype = task["stored_dtype"]
    bpp = {"BF16": 2, "F32": 4}.get(dtype)
    if bpp is None or len(shape) < 2:
        raise ValueError(f"{task_id}: unsupported native matrix")
    total_rows, width = math.prod(shape[:-1]), shape[-1]
    row_bytes = width * bpp
    base = int(task["range_start"]) - int(task["selected_row_index"]) * row_bytes
    if not 0 <= start_row < total_rows or rows < 1 or start_row + rows > total_rows:
        raise ValueError(f"{task_id}: row bounds invalid")
    task.update(
        task_id=task_id, selected_row_index=start_row, selected_rows=rows,
        range_start=base + start_row * row_bytes,
        range_end=base + (start_row + rows) * row_bytes - 1,
        source_bytes=rows * row_bytes, decoded_values=rows * width,
    )
    if task["range_end"] >= int(task["shard_size_bytes"]):
        raise ValueError(f"{task_id}: sample exceeds shard")
    return task

def expand_mxfp4_to_full_rows(source: dict) -> dict:
    """Replace a four-row MXFP4 locator with an exact full-matrix range."""
    task = dict(source)
    packed_shape = task.get("packed_shape")
    scale_shape = task.get("scale_shape")
    if not isinstance(packed_shape, list) or not isinstance(scale_shape, list) or len(packed_shape) != 2 or len(scale_shape) != 2:
        raise ValueError(f"{task.get('task_id')}: invalid MXFP4 matrix shapes")
    total_rows = int(packed_shape[0])
    if int(scale_shape[0]) != total_rows:
        raise ValueError(f"{task['task_id']}: packed/scale row count mismatch")
    packed_row_bytes = int(task["packed_row_bytes"])
    scale_row_bytes = int(task["scale_row_bytes"])
    old_row = int(task["row_start"])
    packed_base = int(task["packed_range_start"]) - old_row * packed_row_bytes
    scale_base = int(task["scale_range_start"]) - old_row * scale_row_bytes
    packed_start = packed_base
    scale_start = scale_base
    packed_end = packed_start + total_rows * packed_row_bytes - 1
    scale_end = scale_start + total_rows * scale_row_bytes - 1
    if packed_start < 0 or scale_start < 0 or packed_end >= int(task["packed_shard_size_bytes"]) or scale_end >= int(task["scale_shard_size_bytes"]):
        raise ValueError(f"{task['task_id']}: full matrix range exceeds source shard")
    columns = packed_row_bytes * 2
    if scale_row_bytes * 32 != columns:
        raise ValueError(f"{task['task_id']}: MXFP4 packed/scale width mismatch")
    task.update(
        row_start=0, rows=total_rows,
        packed_range_start=packed_start, packed_range_end=packed_end,
        scale_range_start=scale_start, scale_range_end=scale_end,
        source_bytes=total_rows * (packed_row_bytes + scale_row_bytes),
        decoded_values=total_rows * columns,
    )
    return task

def build_plan(source_path: Path, output: Path, layer: int = 1, expert: int = 767, workers: int = 20) -> dict:
    src = json.loads(source_path.read_text(encoding="utf-8"))
    check = dict(src)
    digest = check.pop("plan_sha256", None)
    if src.get("schema") != SCHEMA or src.get("status") != "VERIFIED_RANGE_SAMPLE_PLAN_ONLY" or digest != sha(canonical_bytes(check)):
        raise ValueError("source plan hash/status invalid")
    if src.get("model_id") != MODEL_ID or src.get("revision") != REVISION:
        raise ValueError("model/revision mismatch")
    if layer not in range(1, 93) or workers != 20:
        raise ValueError("layer must be 1..92 and worker count must be 20")
    byid = {t["task_id"]: t for t in src["tasks"]}
    prefix = f"language_model.model.layers.{layer}.block_sparse_moe."
    router_id = "N:" + prefix + "gate.weight"
    bias_id = "N:" + prefix + "gate.e_score_correction_bias"
    if router_id not in byid or bias_id not in byid:
        raise ValueError("required router/bias tensor tasks are missing")

    expert_ids = sorted({
        int(t["expert_index"]) for t in src["tasks"]
        if t.get("operation_family") == "moe.routed_expert" and t.get("layer_index") == layer
    })
    if len(expert_ids) != 8 or expert not in expert_ids:
        raise ValueError(f"target expert must be one of the eight sampled candidates: {expert_ids}")

    tasks = []
    router = byid[router_id]
    for candidate in expert_ids:
        tasks.append(native_rows(router, f"N:{prefix}gate.weight::expert_{candidate:03d}", candidate, 1))
    tasks.append(dict(byid[bias_id]))

    expert_group = {}
    for projection in ("w1", "w2", "w3"):
        task_id = f"M:L{layer:03d}-E{expert:03d}-{projection}"
        if task_id not in byid:
            raise ValueError(f"missing expert projection {task_id}")
        expert_group[projection] = expand_mxfp4_to_full_rows(byid[task_id])

    if expert_group["w1"]["packed_shape"][0] != expert_group["w3"]["packed_shape"][0] or expert_group["w1"]["packed_shape"][1] != expert_group["w3"]["packed_shape"][1]:
        raise ValueError("full W1/W3 matrix dimensions do not match")
    if expert_group["w1"]["row_start"] != expert_group["w3"]["row_start"] or expert_group["w1"]["rows"] != expert_group["w3"]["rows"]:
        raise ValueError("full W1/W3 row alignment failed")
    tasks.extend(expert_group[p] for p in ("w1", "w2", "w3"))

    assignments = [
        {"worker_id": i, "task_ids": [], "estimated_cost": 0, "task_count": 0, "sample_source_bytes": 0}
        for i in range(workers)
    ]
    for task in sorted(tasks, key=lambda x: (-int(x["source_bytes"]), x["task_id"])):
        slot = min(assignments, key=lambda x: (x["estimated_cost"], x["worker_id"]))
        cost = int(task["source_bytes"])
        slot["task_ids"].append(task["task_id"])
        slot["estimated_cost"] += cost
        slot["task_count"] += 1
        slot["sample_source_bytes"] += cost
    for slot in assignments:
        slot["task_ids"].sort()

    plan = {
        "schema": SCHEMA, "status": "VERIFIED_RANGE_SAMPLE_PLAN_ONLY",
        "model_id": MODEL_ID, "revision": REVISION,
        "index_sha256": src["index_sha256"], "source_plan_sha256": digest,
        "worker_count": workers, "task_count": len(tasks),
        "native_tensor_task_count": sum(t["sample_kind"] == "native" for t in tasks),
        "mxfp4_expert_task_count": sum(t["sample_kind"] == "mxfp4" for t in tasks),
        "layer_index": layer, "full_expert_id": expert,
        "full_expert_projection_rows": {
            p: int(expert_group[p]["rows"]) for p in ("w1", "w2", "w3")
        },
        "candidate_expert_ids": expert_ids, "router_candidate_rows": len(expert_ids),
        "full_single_expert_mlp": True,
        "full_moe_layer": False, "all_896_experts_sampled": False,
        "sample_storage_bytes": sum(int(t["source_bytes"]) for t in tasks),
        "sample_decoded_fp32_bytes": sum(int(t["decoded_values"]) * 4 for t in tasks),
        "family_task_counts": dict(sorted(Counter(t["operation_family"] for t in tasks).items())),
        "worker_assignments": assignments,
        "tasks": sorted(tasks, key=lambda t: t["task_id"]),
        "scope": {
            "full_target_expert_w1_w2_w3_mapped": True,
            "full_model_weights_mapped": False,
            "full_layer_moe_mapped": False,
            "router_candidates_sampled": len(expert_ids),
            "all_896_experts_sampled": False,
            "runtime_requires_source_checkpoint": False,
            "only_one_complete_expert": expert,
        },
    }
    plan["plan_sha256"] = sha(canonical_bytes(plan))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(canonical_bytes(plan) + b"\n")
    return plan

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-plan", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--layer", type=int, default=1)
    ap.add_argument("--expert", type=int, default=767)
    args = ap.parse_args()
    result = build_plan(args.source_plan, args.output, args.layer, args.expert)
    print(json.dumps({k: v for k, v in result.items() if k not in ("tasks", "worker_assignments")}, indent=2))

if __name__ == "__main__":
    raise SystemExit(main())
