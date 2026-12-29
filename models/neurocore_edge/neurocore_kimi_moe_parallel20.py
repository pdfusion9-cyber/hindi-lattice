#!/usr/bin/env python3
"""20-job real-checkpoint MoE layer pilot.

The pilot parallelizes the 16 selected MXFP4 experts for one routed MoE layer.
It also runs a shared-expert worker and three independent plan/catalog audits.
It is deliberately a one-layer pilot, not a claim that 20 GitHub jobs execute a
complete 93-layer decoder in parallel.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

from kimi_full_model_map_codec import decode_full_model_map
from neurocore_kda_real_layer_smoke import (
    HIDDEN_SIZE, MODEL_ID, REVISION, fetch_verified_header, synthetic_hidden,
)
from neurocore_kimi_local_weight_runtime import (\n    CATALOG_SCHEMA, INDEX_SHA256, LocalSparseTensorPayloadRuntime,\n)
from neurocore_kimi_sparse_range_ingest import SparseTensorRangeIngestor
from neurocore_kimi_layer0_to_layer1_real_moe_smoke import (
    EXPERT_TENSORS, MOE_EXPERT_COUNT, MOE_LATENT_SIZE, MOE_INTERMEDIATE_SIZE,
    MOE_SHARED_INTERMEDIATE_SIZE, SITU_BETA, SITU_LINEAR_BETA,
    route_topk, rms_norm_vector, situ_glu,
)

LAYER = 1
SCHEMA = "neurocore.kimi.parallel_moe_plan.v1"
EXPERT_PREFIX = f"language_model.model.layers.{LAYER}.block_sparse_moe.experts."
P = f"language_model.model.layers.{LAYER}.block_sparse_moe."
COMMON_PREP = (
    P + "gate.weight",
    P + "gate.e_score_correction_bias",
    P + "routed_expert_down_proj.weight",
    P + "routed_expert_norm.weight",
)
SHARED_TENSORS = (
    P + "shared_experts.gate_proj.weight",
    P + "shared_experts.up_proj.weight",
    P + "shared_experts.down_proj.weight",
)
ROUTED_UP = P + "routed_expert_up_proj.weight"


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def _vector_sha(values: list[float]) -> str:
    return _sha(_canonical(values))


def seal_plan(plan: dict[str, Any]) -> dict[str, Any]:
    result = dict(plan)
    result.pop("plan_sha256", None)
    result["plan_sha256"] = _sha(_canonical(result))
    return result


def validate_plan(plan: dict[str, Any]) -> None:
    if not isinstance(plan, dict) or plan.get("schema") != SCHEMA:
        raise ValueError("unsupported parallel MoE plan schema")
    if plan.get("model_id") != MODEL_ID or plan.get("revision") != REVISION:
        raise ValueError("parallel MoE plan source pin mismatch")
    supplied = plan.get("plan_sha256")
    payload = dict(plan)
    payload.pop("plan_sha256", None)
    if not isinstance(supplied, str) or supplied != _sha(_canonical(payload)):
        raise ValueError("parallel MoE plan SHA-256 mismatch")
    ids, weights = plan.get("selected_expert_ids"), plan.get("mixing_weights")
    if (not isinstance(ids, list) or len(ids) != 16 or len(set(ids)) != 16
            or any(type(i) is not int or not 0 <= i < MOE_EXPERT_COUNT for i in ids)):
        raise ValueError("plan must contain 16 unique routed expert IDs")
    if (not isinstance(weights, list) or len(weights) != 16
            or any(type(w) not in (int, float) or not math.isfinite(float(w)) or w < 0 for w in weights)
            or not math.isclose(math.fsum(weights), 1.0, rel_tol=1e-10, abs_tol=1e-10)):
        raise ValueError("plan mixing weights must be 16 finite normalized values")
    for field, width in (("hidden", HIDDEN_SIZE), ("latent", MOE_LATENT_SIZE),
                         ("latent_norm_weight", MOE_LATENT_SIZE)):
        values = plan.get(field)
        if (not isinstance(values, list) or len(values) != width
                or any(type(x) not in (int, float) or not math.isfinite(float(x)) for x in values)):
            raise ValueError(f"plan field {field} must contain {width} finite values")
        if plan.get(field + "_sha256") != _vector_sha(values):
            raise ValueError(f"plan field {field} hash mismatch")


def load_catalog(path: Path) -> dict[str, Any]:
    path = Path(path)
    if path.suffix.lower() == ".json":
        try:
            catalog = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"cannot read JSON tensor map: {path}") from exc
    else:
        catalog = decode_full_model_map(path)
    if not isinstance(catalog, dict):
        raise RuntimeError("tensor map root must be a JSON object")
    if (catalog.get("schema") != CATALOG_SCHEMA
            or catalog.get("index_sha256") != INDEX_SHA256
            or catalog.get("model_id") != MODEL_ID
            or catalog.get("revision") != REVISION
            or not isinstance(catalog.get("tensors"), dict)
            or not isinstance(catalog.get("shards"), dict)):
        raise RuntimeError("tensor map schema/source pin/inventory is invalid")
    return catalog


def make_runtime(catalog: dict[str, Any], names: list[str], root: Path,
                 token: str | None) -> LocalSparseTensorPayloadRuntime:
    root.mkdir(parents=True, exist_ok=True)
    ingestor = SparseTensorRangeIngestor(catalog, root, token=token)
    manifest = {name: ingestor.fetch_tensor(name) for name in names}
    shards = sorted({catalog["tensors"][name]["shard"] for name in names})
    headers = {shard: fetch_verified_header(catalog, shard, root / "headers", token)
               for shard in shards}
    return LocalSparseTensorPayloadRuntime(
        catalog, manifest, root, headers, max_output_elements=1_000_000,
    )


def validate_expert_record(catalog: dict[str, Any], expert_id: int, suffix: str) -> str:
    role, shape, dtype, storage = EXPERT_TENSORS[suffix]
    name = EXPERT_PREFIX + str(expert_id) + "." + suffix
    row = catalog.get("tensors", {}).get(name)
    if (not isinstance(row, dict) or row.get("name") != name
            or row.get("layer") != LAYER or row.get("expert") != expert_id
            or row.get("role") != role or row.get("shape") != shape
            or row.get("dtype") != dtype or row.get("storage_kind") != storage):
        raise RuntimeError(f"{name}: pinned selected expert metadata mismatch")
    return name


def cmd_prepare(args: argparse.Namespace) -> int:
    catalog = load_catalog(args.map)
    token = args.token or os.environ.get("HF_TOKEN")
    names = list(COMMON_PREP)
    runtime = make_runtime(catalog, names, args.work / "common", token)
    if args.input_vector:
        raw = json.loads(args.input_vector.read_text(encoding="utf-8"))
        hidden = raw.get("vector") if isinstance(raw, dict) else raw
        if not isinstance(hidden, list) or len(hidden) != HIDDEN_SIZE:
            raise ValueError("input vector must contain exactly 7168 values")
        hidden = [float(x) for x in hidden]
        if any(not math.isfinite(x) for x in hidden):
            raise ValueError("input vector contains non-finite values")
        input_kind = "provided_7168_vector"
    else:
        hidden = synthetic_hidden(1, HIDDEN_SIZE)[0]
        input_kind = "deterministic_synthetic_hidden_smoke"
    logits = runtime.native_matvec(COMMON_PREP[0], hidden)
    bias = runtime.native_vector(COMMON_PREP[1])
    selected, weights = route_topk(logits, bias)
    latent = runtime.native_matvec(COMMON_PREP[2], hidden)
    latent_norm = runtime.native_vector(COMMON_PREP[3])
    plan = {
        "schema": SCHEMA, "model_id": MODEL_ID, "revision": REVISION,
        "layer_index": LAYER, "input_kind": input_kind,
        "hidden": hidden, "hidden_sha256": _vector_sha(hidden),
        "latent": latent, "latent_sha256": _vector_sha(latent),
        "latent_norm_weight": latent_norm,
        "latent_norm_weight_sha256": _vector_sha(latent_norm),
        "selected_expert_ids": selected, "mixing_weights": weights,
        "router": "sigmoid(logits)+e_score_correction_bias top16; unbiased sigmoid mix",
        "worker_layout": {"expert_workers": 16, "shared_worker": 16,
                          "router_audit_worker": 17, "input_audit_worker": 18,
                          "catalog_audit_worker": 19},
    }
    plan = seal_plan(plan)
    validate_plan(plan)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "plan.json").write_text(
        json.dumps(plan, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    report = {
        "status": "PASS_PARALLEL_MOE_PLAN_PREPARED",
        "input_kind": input_kind, "selected_expert_ids": selected,
        "plan_sha256": plan["plan_sha256"], "common_runtime_stats": runtime.stats(),
    }
    (args.output / "prepare-report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0


def _compute_one_expert(runtime: LocalSparseTensorPayloadRuntime,
                        expert_id: int, latent: list[float]) -> list[float]:
    base = EXPERT_PREFIX + str(expert_id) + "."
    gate = runtime.matvec(base + "w1.weight_packed", latent)
    up = runtime.matvec(base + "w3.weight_packed", latent)
    activated = situ_glu([gate], [up], beta=SITU_BETA,
                         linear_beta=SITU_LINEAR_BETA)[0]
    return runtime.matvec(base + "w2.weight_packed", activated)


def cmd_worker(args: argparse.Namespace) -> int:
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    validate_plan(plan)
    catalog = load_catalog(args.map)
    idx = args.worker_index
    token = args.token or os.environ.get("HF_TOKEN")
    out: dict[str, Any] = {
        "worker_index": idx, "plan_sha256": plan["plan_sha256"],
        "model_id": MODEL_ID, "revision": REVISION,
    }
    if idx < 16:
        expert_id = plan["selected_expert_ids"][idx]
        names = [validate_expert_record(catalog, expert_id, s) for s in EXPERT_TENSORS]
        runtime = make_runtime(catalog, names, args.work / f"expert-{expert_id}", token)
        vector = _compute_one_expert(runtime, expert_id, plan["latent"])
        if len(vector) != MOE_LATENT_SIZE or any(not math.isfinite(x) for x in vector):
            raise RuntimeError(f"expert {expert_id}: invalid output vector")
        out.update({
            "status": "PASS_PARALLEL_MOE_EXPERT",
            "kind": "expert", "expert_id": expert_id,
            "mixing_weight": plan["mixing_weights"][idx],
            "output": vector, "output_sha256": _vector_sha(vector),
            "verified_tensor_count": runtime.stats()["verified_payload_tensors"],
            "runtime_stats": runtime.stats(),
        })
    elif idx == 16:
        names = list(SHARED_TENSORS)
        runtime = make_runtime(catalog, names, args.work / "shared", token)
        gate = runtime.native_matvec(SHARED_TENSORS[0], plan["hidden"])
        up = runtime.native_matvec(SHARED_TENSORS[1], plan["hidden"])
        activated = situ_glu([gate], [up], beta=SITU_BETA,
                             linear_beta=SITU_LINEAR_BETA)[0]
        vector = runtime.native_matvec(SHARED_TENSORS[2], activated)
        out.update({
            "status": "PASS_PARALLEL_MOE_SHARED", "kind": "shared",
            "output": vector, "output_sha256": _vector_sha(vector),
            "runtime_stats": runtime.stats(),
        })
    elif idx == 17:
        names = [COMMON_PREP[0], COMMON_PREP[1]]
        runtime = make_runtime(catalog, names, args.work / "router-audit", token)
        logits = runtime.native_matvec(COMMON_PREP[0], plan["hidden"])
        bias = runtime.native_vector(COMMON_PREP[1])
        selected, weights = route_topk(logits, bias)
        if selected != plan["selected_expert_ids"] or any(
            not math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-10)
            for a, b in zip(weights, plan["mixing_weights"])
        ):
            raise RuntimeError("independent router audit disagrees with prepared top-16")
        out.update({"status": "PASS_PARALLEL_MOE_ROUTER_AUDIT",
                    "kind": "router_audit", "selected_expert_ids": selected})
    elif idx == 18:
        if _vector_sha(plan["hidden"]) != plan["hidden_sha256"] or \
           _vector_sha(plan["latent"]) != plan["latent_sha256"]:
            raise RuntimeError("input/latent vector hash audit failed")
        out.update({"status": "PASS_PARALLEL_MOE_INPUT_AUDIT", "kind": "input_audit",
                    "hidden_sha256": plan["hidden_sha256"],
                    "latent_sha256": plan["latent_sha256"]})
    elif idx == 19:
        checked = 0
        for expert_id in plan["selected_expert_ids"]:
            for suffix in EXPERT_TENSORS:
                validate_expert_record(catalog, expert_id, suffix)
                checked += 1
        out.update({"status": "PASS_PARALLEL_MOE_CATALOG_AUDIT",
                    "kind": "catalog_audit", "selected_expert_tensor_records": checked})
    else:
        raise ValueError("worker_index must be in 0..19")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, ensure_ascii=False, indent=2,
                                      allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "output"}, indent=2))
    return 0


def cmd_reduce(args: argparse.Namespace) -> int:
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    validate_plan(plan)
    if args.baseline is None:
        raise ValueError("sequential real-weight baseline is required for a PASS result")
    catalog = load_catalog(args.map)
    worker_root = args.workers
    outputs: dict[int, dict[str, Any]] = {}
    for idx in range(20):
        path = worker_root / f"neurocore-kimi-moe-worker-{idx}" / "worker-output.json"
        if not path.is_file():
            raise FileNotFoundError(f"missing worker {idx} artifact: {path}")
        item = json.loads(path.read_text(encoding="utf-8"))
        if item.get("worker_index") != idx or item.get("plan_sha256") != plan["plan_sha256"]:
            raise ValueError(f"worker {idx}: plan/identity mismatch")
        if not str(item.get("status", "")).startswith("PASS_PARALLEL_MOE_"):
            raise ValueError(f"worker {idx}: status is not PASS")
        outputs[idx] = item
    expert_outputs: dict[int, list[float]] = {}
    for idx in range(16):
        item = outputs[idx]
        expert_id = plan["selected_expert_ids"][idx]
        vector = item.get("output")
        if (item.get("kind") != "expert" or item.get("expert_id") != expert_id
                or not isinstance(vector, list) or len(vector) != MOE_LATENT_SIZE
                or item.get("output_sha256") != _vector_sha(vector)):
            raise ValueError(f"expert worker {idx}: output identity/hash/shape mismatch")
        expert_outputs[expert_id] = [float(x) for x in vector]
    for idx, expected in ((16, "shared"), (17, "router_audit"),
                          (18, "input_audit"), (19, "catalog_audit")):
        if outputs[idx].get("kind") != expected:
            raise ValueError(f"worker {idx}: expected {expected} worker output")

    # Two independent reducers: ordered accumulation and high-accuracy fsum.
    ordered = [0.0] * MOE_LATENT_SIZE
    for expert_id, weight in zip(plan["selected_expert_ids"], plan["mixing_weights"]):
        vector = expert_outputs[expert_id]
        for j, value in enumerate(vector):
            ordered[j] += float(weight) * value
    high_accuracy = [
        math.fsum(float(weight) * expert_outputs[expert_id][j]
                  for expert_id, weight in zip(plan["selected_expert_ids"], plan["mixing_weights"]))
        for j in range(MOE_LATENT_SIZE)
    ]
    reduction_max_abs_diff = max(abs(a - b) for a, b in zip(ordered, high_accuracy))
    sequential_routed = [0.0] * MOE_LATENT_SIZE
    for expert_id, weight in zip(plan["selected_expert_ids"], plan["mixing_weights"]):
        vector = expert_outputs[expert_id]
        sequential_routed = [current + float(weight) * value
                             for current, value in zip(sequential_routed, vector)]
    sequential_mix_max_abs_diff = max(abs(a - b) for a, b in zip(sequential_routed, ordered))
    normalized = rms_norm_vector(high_accuracy, plan["latent_norm_weight"], eps=1e-5)

    token = args.token or os.environ.get("HF_TOKEN")
    runtime = make_runtime(catalog, [ROUTED_UP], args.work / "routed-up", token)
    routed_hidden = runtime.native_matvec(ROUTED_UP, normalized)
    shared = outputs[16]["output"]
    if (not isinstance(shared, list) or len(shared) != HIDDEN_SIZE
            or outputs[16].get("output_sha256") != _vector_sha(shared)):
        raise ValueError("shared branch output hash/shape mismatch")
    final_vector = [a + b for a, b in zip(routed_hidden, shared)]
    if len(final_vector) != HIDDEN_SIZE or any(not math.isfinite(x) for x in final_vector):
        raise RuntimeError("reduced MoE output is not finite [7168]")
    baseline_report = None
    baseline_max_abs_diff = None
    if args.baseline is not None:
        baseline_report = json.loads(args.baseline.read_text(encoding="utf-8"))
        if (baseline_report.get("status") != "PASS_SEQUENTIAL_REAL_KIMI_MOE_LAYER_BASELINE"
                or baseline_report.get("plan_sha256") != plan["plan_sha256"]
                or baseline_report.get("model_id") != MODEL_ID
                or baseline_report.get("revision") != REVISION):
            raise ValueError("sequential baseline identity/plan/source mismatch")
        baseline_vector = baseline_report.get("output")
        if (not isinstance(baseline_vector, list) or len(baseline_vector) != HIDDEN_SIZE
                or any(not isinstance(x, (int, float)) or not math.isfinite(float(x))
                       for x in baseline_vector)):
            raise ValueError("sequential baseline output is not a finite [7168] vector")
        baseline_max_abs_diff = max(
            abs(float(a) - float(b)) for a, b in zip(final_vector, baseline_vector)
        )
        if baseline_max_abs_diff > args.baseline_tolerance:
            raise RuntimeError(
                f"20-worker output differs from sequential real-weight baseline: "
                f"{baseline_max_abs_diff} > {args.baseline_tolerance}"
            )
    report = {
        "status": "PASS_REAL_KIMI_20_WORKER_MOE_LAYER",
        "model_id": MODEL_ID, "revision": REVISION, "layer_index": LAYER,
        "input_kind": plan["input_kind"],
        "parallel_worker_jobs": 20,
        "expert_workers": 16, "shared_worker": 1, "audit_workers": 3,
        "selected_expert_ids": plan["selected_expert_ids"],
        "selected_expert_count": len(expert_outputs),
        "verified_expert_outputs": len(expert_outputs),
        "router_audit": outputs[17]["status"],
        "input_audit": outputs[18]["status"],
        "catalog_audit": outputs[19]["status"],
        "reduction_max_abs_difference_ordered_vs_fsum": reduction_max_abs_diff,
        "sequential_expert_order_max_abs_difference": sequential_mix_max_abs_diff,
        "sequential_expert_order_parity": sequential_mix_max_abs_diff <= 1e-9,
        "reduction_tolerance": 1e-9,
        "reduction_parity": reduction_max_abs_diff <= 1e-9,
        "sequential_baseline_status": baseline_report.get("status") if baseline_report else "NOT_SUPPLIED",
        "sequential_baseline_output_max_abs_diff": baseline_max_abs_diff,
        "sequential_baseline_tolerance": args.baseline_tolerance,
        "sequential_baseline_parity": (
            baseline_max_abs_diff is not None
            and baseline_max_abs_diff <= args.baseline_tolerance
        ),
        "routed_up_tensor": ROUTED_UP,
        "routed_up_verified_tensor_count": runtime.stats()["verified_payload_tensors"],
        "shared_output_sha256": outputs[16]["output_sha256"],
        "moe_output_dimensions": [HIDDEN_SIZE],
        "moe_output_sha256": _vector_sha(final_vector),
        "moe_output_preview": final_vector[:8],
        "plan_sha256": plan["plan_sha256"],
        "expert_output_hashes": {str(k): outputs[i]["output_sha256"]
            for i, k in enumerate(plan["selected_expert_ids"])},
        "runtime_stats": runtime.stats(),
        "scope": "one real-weight routed MoE layer; synthetic 7168-d input unless provided",
        "full_93_layer_decoder": False,
        "autoregressive_generation": False,
    }
    if (not report["reduction_parity"] or not report["sequential_expert_order_parity"]
            or not report["sequential_baseline_parity"]):
        raise RuntimeError("parallel expert reduction failed sequential full-output numerical parity check")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    (args.output.parent / "moe-output.json").write_text(
        json.dumps({"status": report["status"], "vector": final_vector,
                    "vector_sha256": report["moe_output_sha256"]},
                   ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2,
                                      allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "worker", "reduce"):
        p = sub.add_parser(name)
        p.add_argument("--map", required=True, type=Path)
        p.add_argument("--token", default=os.environ.get("HF_TOKEN"))
        p.add_argument("--work", type=Path, default=Path("moe-parallel-work"))
        if name == "prepare":
            p.add_argument("--input-vector", type=Path)
            p.add_argument("--output", type=Path, default=Path("moe-plan"))
            p.set_defaults(func=cmd_prepare)
        elif name == "worker":
            p.add_argument("--plan", required=True, type=Path)
            p.add_argument("--worker-index", required=True, type=int)
            p.add_argument("--output", type=Path, default=Path("worker-output.json"))
            p.set_defaults(func=cmd_worker)
        else:
            p.add_argument("--plan", required=True, type=Path)
            p.add_argument("--workers", required=True, type=Path)
            p.add_argument("--baseline", required=True, type=Path)
            p.add_argument("--baseline-tolerance", type=float, default=1e-5)
            p.add_argument("--output", type=Path, default=Path("moe-reduce/report.json"))
            p.set_defaults(func=cmd_reduce)
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
