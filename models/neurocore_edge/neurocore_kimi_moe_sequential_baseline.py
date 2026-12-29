#!/usr/bin/env python3
"""Sequential one-layer Kimi MoE reference for 20-worker parity verification."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

from neurocore_kimi_moe_parallel20 import (
    COMMON_PREP, EXPERT_PREFIX, EXPERT_TENSORS, HIDDEN_SIZE, LAYER,
    MODEL_ID, REVISION, ROUTED_UP, SHARED_TENSORS, MOE_LATENT_SIZE,
    _vector_sha, load_catalog, make_runtime, validate_expert_record,
    validate_plan,
)
from neurocore_kimi_layer0_to_layer1_real_moe_smoke import (
    rms_norm_vector, route_topk, situ_glu,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", required=True, type=Path)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--work", type=Path, default=Path("sequential-baseline-cache"))
    parser.add_argument("--output", type=Path, default=Path("baseline-output.json"))
    parser.add_argument("--token", default=os.environ.get("HF_TOKEN"))
    args = parser.parse_args()

    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    validate_plan(plan)
    catalog = load_catalog(args.map)

    expert_names = [
        validate_expert_record(catalog, expert_id, suffix)
        for expert_id in plan["selected_expert_ids"]
        for suffix in EXPERT_TENSORS
    ]
    names = list(dict.fromkeys(list(COMMON_PREP) + list(SHARED_TENSORS)
                               + [ROUTED_UP] + expert_names))
    runtime = make_runtime(catalog, names, args.work, args.token or os.environ.get("HF_TOKEN"))

    hidden = plan["hidden"]
    logits = runtime.native_matvec(COMMON_PREP[0], hidden)
    correction_bias = runtime.native_vector(COMMON_PREP[1])
    selected, weights = route_topk(logits, correction_bias)
    if selected != plan["selected_expert_ids"] or any(
        not math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-10)
        for a, b in zip(weights, plan["mixing_weights"])
    ):
        raise RuntimeError("sequential baseline router differs from parallel plan")

    latent = runtime.native_matvec(COMMON_PREP[2], hidden)
    latent_norm_weight = runtime.native_vector(COMMON_PREP[3])
    if _vector_sha(latent) != plan["latent_sha256"]:
        raise RuntimeError("sequential baseline latent differs from the sealed plan")
    if _vector_sha(latent_norm_weight) != plan["latent_norm_weight_sha256"]:
        raise RuntimeError("sequential baseline latent norm weight differs from plan")

    routed_latent = [0.0] * MOE_LATENT_SIZE
    expert_hashes = {}
    for expert_id, mixing_weight in zip(selected, weights):
        base = EXPERT_PREFIX + str(expert_id) + "."
        gate = runtime.matvec(base + "w1.weight_packed", latent)
        up = runtime.matvec(base + "w3.weight_packed", latent)
        activated = situ_glu([gate], [up])[0]
        expert_output = runtime.matvec(base + "w2.weight_packed", activated)
        if len(expert_output) != MOE_LATENT_SIZE:
            raise RuntimeError(f"expert {expert_id}: sequential output width mismatch")
        # Preserve the reference path's exact selected-expert accumulation order.
        routed_latent = [
            current + mixing_weight * value
            for current, value in zip(routed_latent, expert_output)
        ]
        expert_hashes[str(expert_id)] = _vector_sha(expert_output)
        del gate, up, activated, expert_output

    normalized = rms_norm_vector(routed_latent, latent_norm_weight, eps=1e-5)
    routed_hidden = runtime.native_matvec(ROUTED_UP, normalized)

    shared_gate = runtime.native_matvec(SHARED_TENSORS[0], hidden)
    shared_up = runtime.native_matvec(SHARED_TENSORS[1], hidden)
    shared_activated = situ_glu([shared_gate], [shared_up])[0]
    shared_output = runtime.native_matvec(SHARED_TENSORS[2], shared_activated)
    final_vector = [a + b for a, b in zip(routed_hidden, shared_output)]
    if len(final_vector) != HIDDEN_SIZE or any(not math.isfinite(x) for x in final_vector):
        raise RuntimeError("sequential MoE baseline output must be finite [7168]")
    if runtime.stats()["verified_payload_tensors"] != len(names):
        raise RuntimeError("not all sequential baseline checkpoint tensors passed SHA-256 verification")

    report = {
        "status": "PASS_SEQUENTIAL_REAL_KIMI_MOE_LAYER_BASELINE",
        "model_id": MODEL_ID, "revision": REVISION, "layer_index": LAYER,
        "plan_sha256": plan["plan_sha256"],
        "input_kind": plan["input_kind"],
        "selected_expert_ids": selected,
        "selected_expert_count": len(selected),
        "sequential_expert_order": selected,
        "verified_checkpoint_tensor_count": runtime.stats()["verified_payload_tensors"],
        "expected_checkpoint_tensor_count": len(names),
        "output_dimensions": [HIDDEN_SIZE],
        "output_sha256": _vector_sha(final_vector),
        "expert_output_sha256": expert_hashes,
        "output": final_vector,
        "runtime_stats": runtime.stats(),
        "scope": "one real-weight routed MoE layer; hidden input follows the sealed plan",
        "full_93_layer_decoder": False,
        "autoregressive_generation": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2,
                                      allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "output"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
