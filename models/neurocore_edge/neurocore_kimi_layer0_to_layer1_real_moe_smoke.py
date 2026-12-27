#!/usr/bin/env python3
"""Run two ordered Kimi K3.1 decoder layers: dense layer-0 then real top-16 MoE layer-1.

Layer 0 uses its pinned KDA + dense SiTU-MLP tensors. Its pending MLP delta is
fed into layer 1's KDA + AttnRes + MoE path. Layer 1 routing uses the checkpoint
router and correction bias, then fetches only the 16 selected experts' exact
MXFP4 packed/scale tensor ranges. Shared experts and latent-MoE projections are
also executed from their actual checkpoint tensors.

Input embeddings are deterministic synthetic hidden vectors. This is a
2-layer ordered forward smoke, not full 93-layer generation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from kimi_full_model_map_codec import decode_full_model_map
from neurocore_kda_real_layer_smoke import (
    CONV_KERNEL_SIZE, HEAD_DIM, HIDDEN_SIZE, MODEL_ID, NUM_HEADS,
    REQUIRED_SUFFIXES as KDA_SUFFIXES, REVISION, fetch_verified_header,
    synthetic_hidden,
)
from neurocore_kimi_kda_runtime import KimiKDAProjectionRuntime
from neurocore_kimi_local_weight_runtime import LocalSparseTensorPayloadRuntime
from neurocore_kimi_sparse_range_ingest import SparseTensorRangeIngestor
from neurocore_kimi_decoder_block_residual import (
    KimiDecoderBlockResidualRuntime,
    KimiDecoderResidualState,
    load_layer_residual_weights,
)


LAYER0 = 0
LAYER1 = 1
MOE_EXPERT_COUNT = 896
MOE_TOP_K = 16
MOE_LATENT_SIZE = 3584
MOE_INTERMEDIATE_SIZE = 3072
MOE_SHARED_INTERMEDIATE_SIZE = 6144
SITU_BETA = 4.0
SITU_LINEAR_BETA = 25.0

LAYER0_MLP = {
    "mlp.gate_proj.weight": ("mlp", [33792, HIDDEN_SIZE], "BF16", "native"),
    "mlp.up_proj.weight": ("mlp", [33792, HIDDEN_SIZE], "BF16", "native"),
    "mlp.down_proj.weight": ("mlp", [HIDDEN_SIZE, 33792], "BF16", "native"),
}
LAYER1_MOE = {
    "block_sparse_moe.gate.weight": ("router", [MOE_EXPERT_COUNT, HIDDEN_SIZE], "BF16", "native"),
    "block_sparse_moe.gate.e_score_correction_bias": ("router", [MOE_EXPERT_COUNT], "F32", "native"),
    "block_sparse_moe.routed_expert_down_proj.weight": ("routed_latent", [MOE_LATENT_SIZE, HIDDEN_SIZE], "BF16", "native"),
    "block_sparse_moe.routed_expert_norm.weight": ("routed_latent", [MOE_LATENT_SIZE], "BF16", "native"),
    "block_sparse_moe.routed_expert_up_proj.weight": ("routed_latent", [HIDDEN_SIZE, MOE_LATENT_SIZE], "BF16", "native"),
    "block_sparse_moe.shared_experts.gate_proj.weight": ("shared_expert", [MOE_SHARED_INTERMEDIATE_SIZE, HIDDEN_SIZE], "BF16", "native"),
    "block_sparse_moe.shared_experts.up_proj.weight": ("shared_expert", [MOE_SHARED_INTERMEDIATE_SIZE, HIDDEN_SIZE], "BF16", "native"),
    "block_sparse_moe.shared_experts.down_proj.weight": ("shared_expert", [HIDDEN_SIZE, MOE_SHARED_INTERMEDIATE_SIZE], "BF16", "native"),
}
EXPERT_TENSORS = {
    "w1.weight_packed": ("routed_expert", [MOE_INTERMEDIATE_SIZE, MOE_LATENT_SIZE // 2], "U8", "mxfp4_packed"),
    "w1.weight_scale": ("routed_expert", [MOE_INTERMEDIATE_SIZE, MOE_LATENT_SIZE // 32], "U8", "mxfp4_e8m0_scale"),
    "w2.weight_packed": ("routed_expert", [MOE_LATENT_SIZE, MOE_INTERMEDIATE_SIZE // 2], "U8", "mxfp4_packed"),
    "w2.weight_scale": ("routed_expert", [MOE_LATENT_SIZE, MOE_INTERMEDIATE_SIZE // 32], "U8", "mxfp4_e8m0_scale"),
    "w3.weight_packed": ("routed_expert", [MOE_INTERMEDIATE_SIZE, MOE_LATENT_SIZE // 2], "U8", "mxfp4_packed"),
    "w3.weight_scale": ("routed_expert", [MOE_INTERMEDIATE_SIZE, MOE_LATENT_SIZE // 32], "U8", "mxfp4_e8m0_scale"),
}


def route_topk(
    logits: Sequence[float],
    correction_bias: Sequence[float],
    *,
    top_k: int = MOE_TOP_K,
) -> tuple[list[int], list[float]]:
    """Kimi sigmoid router: select by sigmoid(logit)+bias, mix by unbiased scores."""
    if len(logits) != MOE_EXPERT_COUNT or len(correction_bias) != MOE_EXPERT_COUNT:
        raise ValueError("Kimi router requires 896 logits and 896 correction biases")
    if type(top_k) is not int or top_k != MOE_TOP_K:
        raise ValueError("pinned Kimi route requires exactly top-16 experts")
    scores: list[float] = []
    biased: list[float] = []
    for logit, bias in zip(logits, correction_bias):
        if not math.isfinite(float(logit)) or not math.isfinite(float(bias)):
            raise ValueError("router inputs must be finite")
        value = 1.0 / (1.0 + math.exp(-max(-80.0, min(80.0, float(logit)))))
        scores.append(value)
        biased.append(value + float(bias))
    chosen = sorted(range(MOE_EXPERT_COUNT), key=lambda index: (-biased[index], index))[:top_k]
    denominator = math.fsum(scores[index] for index in chosen)
    if not math.isfinite(denominator) or denominator <= 0:
        raise RuntimeError("selected unbiased sigmoid scores have invalid normalizer")
    weights = [scores[index] / denominator for index in chosen]
    return chosen, weights


def situ_glu(
    gate_rows: Sequence[Sequence[float]],
    up_rows: Sequence[Sequence[float]],
    *,
    beta: float = SITU_BETA,
    linear_beta: float = SITU_LINEAR_BETA,
) -> list[list[float]]:
    """Width-generic Kimi SiTU-GLU for dense, shared, and routed expert widths."""
    if not math.isfinite(beta) or beta <= 0 or not math.isfinite(linear_beta) or linear_beta <= 0:
        raise ValueError("SiTU beta values must be positive and finite")
    if len(gate_rows) != len(up_rows) or not gate_rows:
        raise ValueError("SiTU gate/up token counts must match and be non-empty")
    result: list[list[float]] = []
    for token, (gate_row, up_row) in enumerate(zip(gate_rows, up_rows)):
        if len(gate_row) != len(up_row) or not gate_row:
            raise ValueError(f"SiTU token {token}: gate/up widths must match and be non-empty")
        output = []
        for gate_value, up_value in zip(gate_row, up_row):
            gate_value, up_value = float(gate_value), float(up_value)
            if not math.isfinite(gate_value) or not math.isfinite(up_value):
                raise ValueError("SiTU inputs must be finite")
            gate_activation = beta * math.tanh(gate_value / beta) / (
                1.0 + math.exp(-max(-80.0, min(80.0, gate_value)))
            )
            up_activation = linear_beta * math.tanh(up_value / linear_beta)
            output.append(gate_activation * up_activation)
        result.append(output)
    return result


def rms_norm_vector(values: Sequence[float], weight: Sequence[float], eps: float = 1e-5) -> list[float]:
    if len(values) != len(weight) or not values:
        raise ValueError("RMSNorm vector/weight widths differ")
    if any(not math.isfinite(float(x)) for x in values) or any(not math.isfinite(float(x)) for x in weight):
        raise ValueError("RMSNorm vector and weight must be finite")
    inverse = 1.0 / math.sqrt(math.fsum(float(x) * float(x) for x in values) / len(values) + eps)
    return [float(x) * inverse * float(gamma) for x, gamma in zip(values, weight)]


def _record_contract(catalog: dict[str, Any], name: str, layer: int, expected: tuple) -> dict[str, Any]:
    role, shape, dtype, storage = expected
    row = catalog["tensors"].get(name)
    if (not isinstance(row, dict) or row.get("name") != name
            or row.get("layer") != layer or row.get("role") != role
            or row.get("shape") != shape or row.get("dtype") != dtype
            or row.get("storage_kind") != storage):
        raise RuntimeError(f"{name}: pinned MoE tensor metadata contract mismatch")
    if row.get("expert") is not None and ".experts." not in name:
        raise RuntimeError(f"{name}: common MoE tensor unexpectedly has expert id")
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", required=True, type=Path)
    parser.add_argument("--cache", type=Path, default=Path("neurocore-kimi-layer0-layer1-moe-cache"))
    parser.add_argument("--max-common-payload-bytes", type=int, default=4_500_000_000)
    parser.add_argument("--max-expert-payload-bytes", type=int, default=500_000_000)
    parser.add_argument("--token", default=os.environ.get("HF_TOKEN"))
    parser.add_argument("--output", type=Path, default=Path("kimi-layer0-layer1-moe-report.json"))
    args = parser.parse_args()

    catalog = decode_full_model_map(args.map)
    if catalog.get("model_id") != MODEL_ID or catalog.get("revision") != REVISION:
        raise RuntimeError("tensor map is not the pinned Kimi checkpoint")
    records = catalog.get("tensors")
    if not isinstance(records, dict):
        raise RuntimeError("pinned tensor map has no tensor inventory")

    expectations: dict[str, tuple[int, tuple]] = {}
    for layer in (LAYER0, LAYER1):
        prefix = f"language_model.model.layers.{layer}."
        for suffix in KDA_SUFFIXES:
            name = prefix + "self_attn." + suffix
            row = records.get(name)
            if not isinstance(row, dict):
                raise RuntimeError(f"required KDA tensor missing: {name}")
            expectations[name] = (layer, ("attention", row.get("shape"), row.get("dtype"), "native"))
        for suffix in (
            "input_layernorm.weight",
            "self_attention_res_norm.weight",
            "self_attention_res_proj.weight",
            "post_attention_layernorm.weight",
            "mlp_res_norm.weight",
            "mlp_res_proj.weight",
        ):
            name = prefix + suffix
            row = records.get(name)
            if not isinstance(row, dict):
                raise RuntimeError(f"required residual tensor missing: {name}")
            expectations[name] = (layer, (row.get("role"), row.get("shape"), row.get("dtype"), "native"))

    prefix0 = f"language_model.model.layers.{LAYER0}."
    for suffix, expected in LAYER0_MLP.items():
        expectations[prefix0 + suffix] = (LAYER0, expected)
    prefix1 = f"language_model.model.layers.{LAYER1}."
    for suffix, expected in LAYER1_MOE.items():
        expectations[prefix1 + suffix] = (LAYER1, expected)

    # Exact layer-role expectations for the residual vectors.
    for layer in (LAYER0, LAYER1):
        prefix = f"language_model.model.layers.{layer}."
        expectations[prefix + "input_layernorm.weight"] = (layer, ("normalization", [HIDDEN_SIZE], "BF16", "native"))
        expectations[prefix + "self_attention_res_norm.weight"] = (layer, ("attention", [HIDDEN_SIZE], "BF16", "native"))
        expectations[prefix + "self_attention_res_proj.weight"] = (layer, ("attention", [1, HIDDEN_SIZE], "BF16", "native"))
        expectations[prefix + "post_attention_layernorm.weight"] = (layer, ("attention", [HIDDEN_SIZE], "BF16", "native"))
        expectations[prefix + "mlp_res_norm.weight"] = (layer, ("normalization", [HIDDEN_SIZE], "BF16", "native"))
        expectations[prefix + "mlp_res_proj.weight"] = (layer, ("residual_projection", [1, HIDDEN_SIZE], "BF16", "native"))

    common_payload = 0
    common_shards: set[str] = set()
    for name, (layer, expected) in expectations.items():
        row = _record_contract(catalog, name, layer, expected)
        if row.get("expert") is not None:
            raise RuntimeError(f"{name}: common layer tensor unexpectedly has expert metadata")
        common_payload += int(row["payload_bytes"])
        common_shards.add(row["shard"])
    if common_payload > args.max_common_payload_bytes:
        raise RuntimeError(f"common layer payload {common_payload} exceeds configured cap")

    root = args.cache.resolve()
    root.mkdir(parents=True, exist_ok=True)
    ingestor = SparseTensorRangeIngestor(catalog, root / "common", token=args.token)
    common_manifest = {name: ingestor.fetch_tensor(name) for name in expectations}
    common_headers = {
        shard: fetch_verified_header(catalog, shard, root / "common", args.token)
        for shard in sorted(common_shards)
    }
    runtime = LocalSparseTensorPayloadRuntime(
        catalog, common_manifest, root / "common", common_headers,
        max_output_elements=1_000_000,
    )

    decoder = KimiDecoderBlockResidualRuntime(hidden_size=HIDDEN_SIZE, block_size=12, layer_count=93)
    state = KimiDecoderResidualState.from_embeddings([synthetic_hidden(1, HIDDEN_SIZE)], HIDDEN_SIZE)
    layer0_weights = load_layer_residual_weights(runtime, catalog, layer_index=LAYER0)
    layer1_weights = load_layer_residual_weights(runtime, catalog, layer_index=LAYER1)
    layer0_kda = KimiKDAProjectionRuntime.from_tensor_catalog(
        runtime, catalog, layer_index=LAYER0,
        hidden_size=HIDDEN_SIZE, num_heads=NUM_HEADS,
        head_dim=HEAD_DIM, conv_kernel_size=CONV_KERNEL_SIZE,
    )
    layer1_kda = KimiKDAProjectionRuntime.from_tensor_catalog(
        runtime, catalog, layer_index=LAYER1,
        hidden_size=HIDDEN_SIZE, num_heads=NUM_HEADS,
        head_dim=HEAD_DIM, conv_kernel_size=CONV_KERNEL_SIZE,
    )

    # Run dense layer 0.
    l0_prefix = prefix0
    def dense_layer0(hidden: list[list[float]]) -> list[list[float]]:
        gate = runtime.native_matmul(l0_prefix + "mlp.gate_proj.weight", hidden)
        up = runtime.native_matmul(l0_prefix + "mlp.up_proj.weight", hidden)
        activated = situ_glu(gate, up, beta=SITU_BETA, linear_beta=SITU_LINEAR_BETA)
        del gate, up
        output = runtime.native_matmul(l0_prefix + "mlp.down_proj.weight", activated)
        del activated
        return output

    layer0_attention_result: dict[str, Any] = {}
    def layer0_attention(hidden: list[list[float]]) -> list[list[float]]:
        result = layer0_kda.forward(hidden)
        if result.get("status") != "PASS_KIMI_KDA_MAPPED_CPU_FORWARD":
            raise RuntimeError("layer-0 KDA attention failed")
        layer0_attention_result["status"] = result["status"]
        return result["output"]

    l0_result = decoder.forward(
        None, layer_index=LAYER0, state=state, weights=layer0_weights,
        attention=layer0_attention, mlp_or_moe=dense_layer0,
    )
    pending_l0 = l0_result["pending_mlp_delta"]

    # Layer-1 MoE backend. The router chooses real experts from the actual layer-1
    # normalized MLP input produced by the residual runtime.
    moe_report: dict[str, Any] = {}
    expert_runtime_holder: dict[str, Any] = {}

    def layer1_moe(hidden_rows: list[list[float]]) -> list[list[float]]:
        if len(hidden_rows) != 1 or len(hidden_rows[0]) != HIDDEN_SIZE:
            raise RuntimeError("this MoE smoke is bounded to one [1,7168] token")
        hidden = hidden_rows[0]
        gate_logits = runtime.native_matmul(prefix1 + "block_sparse_moe.gate.weight", [hidden])[0]
        correction_bias = runtime.native_vector(prefix1 + "block_sparse_moe.gate.e_score_correction_bias")
        selected, route_weights = route_topk(gate_logits, correction_bias)

        # Latent down projection and the two shared experts run on the original
        # normalized hidden row, exactly as KimiMoE.forward orders them.
        latent = runtime.native_matvec(prefix1 + "block_sparse_moe.routed_expert_down_proj.weight", hidden)
        latent_norm_weight = runtime.native_vector(prefix1 + "block_sparse_moe.routed_expert_norm.weight")

        shared_gate = runtime.native_matvec(prefix1 + "block_sparse_moe.shared_experts.gate_proj.weight", hidden)
        shared_up = runtime.native_matvec(prefix1 + "block_sparse_moe.shared_experts.up_proj.weight", hidden)
        shared_activated = situ_glu([shared_gate], [shared_up], beta=SITU_BETA, linear_beta=SITU_LINEAR_BETA)[0]
        shared_output = runtime.native_matvec(prefix1 + "block_sparse_moe.shared_experts.down_proj.weight", shared_activated)
        del shared_gate, shared_up, shared_activated

        expert_names: list[str] = []
        expert_payload = 0
        expert_shards: set[str] = set()
        for expert_id in selected:
            for suffix, (role, shape, dtype, storage) in EXPERT_TENSORS.items():
                name = f"{prefix1}block_sparse_moe.experts.{expert_id}.{suffix}"
                row = _record_contract(catalog, name, LAYER1, (role, shape, dtype, storage))
                if row.get("expert") != expert_id or row.get("shared_expert") is not None:
                    raise RuntimeError(f"{name}: expert identity metadata mismatch")
                expert_names.append(name)
                expert_payload += int(row["payload_bytes"])
                expert_shards.add(row["shard"])
        if expert_payload > args.max_expert_payload_bytes:
            raise RuntimeError(f"selected expert payload {expert_payload} exceeds configured cap")

        expert_root = root / "selected-experts"
        expert_ingestor = SparseTensorRangeIngestor(catalog, expert_root, token=args.token)
        expert_manifest = {name: expert_ingestor.fetch_tensor(name) for name in expert_names}
        expert_headers = {
            shard: fetch_verified_header(catalog, shard, expert_root, args.token)
            for shard in sorted(expert_shards)
        }
        expert_runtime = LocalSparseTensorPayloadRuntime(
            catalog, expert_manifest, expert_root, expert_headers,
            max_output_elements=1_000_000,
        )
        expert_runtime_holder["runtime"] = expert_runtime

        routed_latent = [0.0] * MOE_LATENT_SIZE
        expert_output_hashes: dict[str, str] = {}
        for expert_id, mixing_weight in zip(selected, route_weights):
            base = f"{prefix1}block_sparse_moe.experts.{expert_id}."
            gate = expert_runtime.matvec(base + "w1.weight_packed", latent)
            up = expert_runtime.matvec(base + "w3.weight_packed", latent)
            activated = situ_glu([gate], [up], beta=SITU_BETA, linear_beta=SITU_LINEAR_BETA)[0]
            expert_output = expert_runtime.matvec(base + "w2.weight_packed", activated)
            if len(expert_output) != MOE_LATENT_SIZE:
                raise RuntimeError(f"expert {expert_id}: latent output width mismatch")
            routed_latent = [
                current + mixing_weight * value
                for current, value in zip(routed_latent, expert_output)
            ]
            expert_output_hashes[str(expert_id)] = hashlib.sha256(
                json.dumps(expert_output, separators=(",", ":"), allow_nan=False).encode()
            ).hexdigest()
            del gate, up, activated, expert_output

        routed_latent = rms_norm_vector(routed_latent, latent_norm_weight, eps=1e-5)
        routed_hidden = runtime.native_matvec(
            prefix1 + "block_sparse_moe.routed_expert_up_proj.weight", routed_latent
        )
        combined = [a + b for a, b in zip(routed_hidden, shared_output)]
        if len(combined) != HIDDEN_SIZE or any(not math.isfinite(x) for x in combined):
            raise RuntimeError("layer-1 latent MoE output is not finite [7168]")
        moe_report.update({
            "selected_expert_ids": selected,
            "selected_expert_weights": route_weights,
            "selected_expert_count": len(selected),
            "selected_expert_tensor_count": len(expert_names),
            "selected_expert_tensor_names": expert_names,
            "selected_expert_payload_bytes": expert_payload,
            "selected_expert_shards": sorted(expert_shards),
            "selected_expert_output_sha256": expert_output_hashes,
            "router_scoring": "sigmoid(logits)",
            "router_selection": "top16(sigmoid_score + e_score_correction_bias)",
            "router_mixing": "renormalized unbiased sigmoid scores",
            "router_groups": 1,
            "topk_groups": 1,
            "routed_scaling_factor": 1.0,
            "moe_renormalize": True,
            "latent_moe_use_norm": True,
            "shared_experts_executed": 2,
            "shared_output_added_after_routed_up_projection": True,
            "latent_moe_norm_applied": True,
        })
        return [combined]

    layer1_attention_result: dict[str, Any] = {}
    def layer1_attention(hidden: list[list[float]]) -> list[list[float]]:
        result = layer1_kda.forward(hidden)
        if result.get("status") != "PASS_KIMI_KDA_MAPPED_CPU_FORWARD":
            raise RuntimeError("layer-1 KDA attention failed")
        layer1_attention_result["status"] = result["status"]
        return result["output"]

    l1_result = decoder.forward(
        pending_l0, layer_index=LAYER1, state=state, weights=layer1_weights,
        attention=layer1_attention, mlp_or_moe=layer1_moe,
    )
    pending_l1 = l1_result["pending_mlp_delta"]

    expert_runtime = expert_runtime_holder["runtime"]
    common_stats = runtime.stats()
    expert_stats = expert_runtime.stats()
    total_verified = common_stats["verified_payload_tensors"] + expert_stats["verified_payload_tensors"]
    total_read = common_stats["payload_read_bytes"] + expert_stats["payload_read_bytes"]
    total_expected_payload = common_payload + moe_report["selected_expert_payload_bytes"]
    if common_stats["verified_payload_tensors"] != len(expectations):
        raise RuntimeError("not all common layer tensors passed SHA-256 verification")
    if expert_stats["verified_payload_tensors"] != len(moe_report["selected_expert_tensor_names"]):
        raise RuntimeError("not all selected MXFP4 expert tensors passed SHA-256 verification")
    if total_read < total_expected_payload:
        raise RuntimeError("not all common and selected expert payload bytes were read")
    if common_stats["network_calls_by_runtime"] != 0 or expert_stats["network_calls_by_runtime"] != 0:
        raise RuntimeError("inference runtime unexpectedly used network after payload acquisition")
    if common_stats["decoded_weights_written_to_disk"] != 0 or expert_stats["decoded_weights_written_to_disk"] != 0:
        raise RuntimeError("decoded weights were unexpectedly materialized to disk")

    flat = [float(value) for row in pending_l1 for value in row]
    report: dict[str, Any] = {
        "status": "PASS_REAL_KIMI_LAYER0_DENSE_TO_LAYER1_TOP16_MOE_BLOCKS",
        "model_id": MODEL_ID,
        "revision": REVISION,
        "sequence_length": 1,
        "executed_layer_indices": [0, 1],
        "layer0_attention_status": layer0_attention_result.get("status"),
        "layer0_mlp_backend": "dense_SiTU_gate_up_down",
        "layer1_attention_status": layer1_attention_result.get("status"),
        "layer1_mlp_backend": "real_sigmoid_top16_latent_MXFP4_MoE_plus_shared_experts",
        "verified_common_tensor_count": common_stats["verified_payload_tensors"],
        "expected_common_tensor_count": len(expectations),
        "verified_selected_expert_tensor_count": expert_stats["verified_payload_tensors"],
        "expected_selected_expert_tensor_count": MOE_TOP_K * len(EXPERT_TENSORS),
        "selected_expert_count": moe_report["selected_expert_count"],
        "selected_expert_ids": moe_report["selected_expert_ids"],
        "selected_expert_weights": moe_report["selected_expert_weights"],
        "selected_expert_payload_bytes": moe_report["selected_expert_payload_bytes"],
        "common_payload_bytes": common_payload,
        "total_payload_bytes_read": total_read,
        "total_expected_payload_bytes": total_expected_payload,
        "common_runtime_stats": common_stats,
        "expert_runtime_stats": expert_stats,
        "moe_routing": {
            "router_scoring": moe_report["router_scoring"],
            "router_selection": moe_report["router_selection"],
            "router_mixing": moe_report["router_mixing"],
            "top_k": MOE_TOP_K,
            "expert_count": MOE_EXPERT_COUNT,
            "shared_experts_executed": 2,
            "latent_hidden_size": MOE_LATENT_SIZE,
            "routed_intermediate_size": MOE_INTERMEDIATE_SIZE,
            "latent_moe_norm_applied": True,
            "activation_situ_beta": SITU_BETA,
            "activation_situ_linear_beta": SITU_LINEAR_BETA,
        },
        "attnres_block_size": 12,
        "block_residual_anchor_count": l1_result["block_residual_anchor_count"],
        "output_kind": "layer1_pending_moe_delta_for_layer2",
        "output_dimensions": [1, len(pending_l1[0])],
        "output_sha256": hashlib.sha256(
            json.dumps(flat, separators=(",", ":"), allow_nan=False).encode()
        ).hexdigest(),
        "output_preview": pending_l1[0][:8],
        "synthetic_embedding_input": True,
        "real_checkpoint_layer0_kda_dense_mlp_attnres_executed": True,
        "real_checkpoint_layer1_kda_top16_moe_attnres_executed": True,
        "actual_router_selected_experts_used": True,
        "selected_expert_mxfp4_decode_and_matvec_executed": True,
        "all_layers_2_to_92_executed": False,
        "full_decoder_forward": False,
        "autoregressive_generation": False,
        "full_shard_downloaded": False,
        "network_calls_by_inference_runtime": 0,
        "decoded_weights_written_to_disk": 0,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
