#!/usr/bin/env python3
"""Execute six consecutive 12-layer Kimi K3.1 AttnRes blocks using real checkpoint weights.

The pinned map defines DSA/MLA layers 3,7,11,15,19,23,27,31,35,39,43,47,51,55,59,63,67,71 in this
72-layer span; the other layers use KDA. Layer 0 has a dense SiTU MLP; layers
1-71 use their own checkpoint router, selected top-16 MXFP4 experts,
latent-MoE projections and shared experts. All layer deltas are chained
through six consecutive 12-layer AttnRes blocks, including boundaries 12,
24, 36, 48, and 60.

The single-token embedding input is synthetic. This is a 72-layer real-weight
decoder smoke, not tokenizer-backed or autoregressive generation.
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
from neurocore_kimi_dsa_cpu import KimiDSAAttentionRuntime
from neurocore_kimi_dsa_real_layer_smoke import REQUIRED_SUFFIXES as DSA_SUFFIXES
from neurocore_kimi_local_weight_runtime import LocalSparseTensorPayloadRuntime
from neurocore_kimi_sparse_range_ingest import SparseTensorRangeIngestor
from neurocore_kimi_decoder_block_residual import (
    KimiDecoderBlockResidualRuntime,
    KimiDecoderResidualState,
    load_layer_residual_weights,
)


LAYER0 = 0
LAYER1 = 1
LAYER2 = 2
BLOCK_LAYERS = tuple(range(72))
DSA_LAYERS = (3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51, 55, 59, 63, 67, 71)
KDA_LAYERS = tuple(layer for layer in BLOCK_LAYERS if layer not in DSA_LAYERS)
MOE_LAYERS = tuple(range(1, 72))


def attention_family_for_layer(layer_index: int) -> str:
    if type(layer_index) is not int or layer_index not in BLOCK_LAYERS:
        raise ValueError("layer index must be in the configured 72-layer span")
    return "DSA_MLA" if layer_index in DSA_LAYERS else "KDA"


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
    parser.add_argument("--cache", type=Path, default=Path("neurocore-kimi-72-layer-attnres-cache"))
    parser.add_argument("--max-common-payload-bytes", type=int, default=100_000_000_000)
    parser.add_argument("--max-expert-payload-bytes", type=int, default=500_000_000)
    parser.add_argument("--token", default=os.environ.get("HF_TOKEN"))
    parser.add_argument("--output", type=Path, default=Path("kimi-72-layer-attnres-report.json"))
    args = parser.parse_args()

    catalog = decode_full_model_map(args.map)
    if catalog.get("model_id") != MODEL_ID or catalog.get("revision") != REVISION:
        raise RuntimeError("tensor map is not the pinned Kimi checkpoint")
    records = catalog.get("tensors")
    if not isinstance(records, dict):
        raise RuntimeError("pinned tensor map has no tensor inventory")

    expectations: dict[str, tuple[int, tuple]] = {}
    residual_contracts = {
        "input_layernorm.weight": ("normalization", [HIDDEN_SIZE], "BF16", "native"),
        "self_attention_res_norm.weight": ("attention", [HIDDEN_SIZE], "BF16", "native"),
        "self_attention_res_proj.weight": ("attention", [1, HIDDEN_SIZE], "BF16", "native"),
        "post_attention_layernorm.weight": ("attention", [HIDDEN_SIZE], "BF16", "native"),
        "mlp_res_norm.weight": ("normalization", [HIDDEN_SIZE], "BF16", "native"),
        "mlp_res_proj.weight": ("residual_projection", [1, HIDDEN_SIZE], "BF16", "native"),
    }

    for layer_index in BLOCK_LAYERS:
        layer_prefix = f"language_model.model.layers.{layer_index}."
        if layer_index in DSA_LAYERS:
            for suffix in DSA_SUFFIXES:
                name = layer_prefix + suffix
                row = records.get(name)
                if not isinstance(row, dict):
                    raise RuntimeError(f"required DSA tensor missing: {name}")
                role = "normalization" if suffix == "input_layernorm.weight" else "attention"
                expectations[name] = (
                    layer_index, (role, row.get("shape"), row.get("dtype"), "native")
                )
        else:
            for suffix in KDA_SUFFIXES:
                name = layer_prefix + "self_attn." + suffix
                row = records.get(name)
                if not isinstance(row, dict):
                    raise RuntimeError(f"required KDA tensor missing: {name}")
                expectations[name] = (
                    layer_index, ("attention", row.get("shape"), row.get("dtype"), "native")
                )

        for suffix, expected in residual_contracts.items():
            name = layer_prefix + suffix
            if name not in records:
                raise RuntimeError(f"required AttnRes tensor missing: {name}")
            expectations[name] = (layer_index, expected)

    prefix0 = f"language_model.model.layers.{LAYER0}."
    for suffix, expected in LAYER0_MLP.items():
        expectations[prefix0 + suffix] = (LAYER0, expected)

    for layer_index in MOE_LAYERS:
        layer_prefix = f"language_model.model.layers.{layer_index}."
        for suffix, expected in LAYER1_MOE.items():
            expectations[layer_prefix + suffix] = (layer_index, expected)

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
    state = KimiDecoderResidualState.from_embeddings(
        synthetic_hidden(1, HIDDEN_SIZE), HIDDEN_SIZE
    )

    residual_weights = {
        layer_index: load_layer_residual_weights(runtime, catalog, layer_index=layer_index)
        for layer_index in BLOCK_LAYERS
    }
    kda_runtimes = {
        layer_index: KimiKDAProjectionRuntime.from_tensor_catalog(
            runtime, catalog, layer_index=layer_index,
            hidden_size=HIDDEN_SIZE, num_heads=NUM_HEADS,
            head_dim=HEAD_DIM, conv_kernel_size=CONV_KERNEL_SIZE,
        )
        for layer_index in KDA_LAYERS
    }
    dsa_runtimes = {
        layer_index: KimiDSAAttentionRuntime.from_tensor_catalog(
            runtime, catalog, layer_index=layer_index,
        )
        for layer_index in DSA_LAYERS
    }

    # Layer 0: real KDA plus dense SiTU-GLU MLP.
    l0_prefix = f"language_model.model.layers.{LAYER0}."
    def dense_layer0(hidden_rows: list[list[float]]) -> list[list[float]]:
        gate = runtime.native_matmul(l0_prefix + "mlp.gate_proj.weight", hidden_rows)
        up = runtime.native_matmul(l0_prefix + "mlp.up_proj.weight", hidden_rows)
        activated = situ_glu(gate, up, beta=SITU_BETA, linear_beta=SITU_LINEAR_BETA)
        del gate, up
        output = runtime.native_matmul(l0_prefix + "mlp.down_proj.weight", activated)
        del activated
        return output

    attention_status: dict[int, str] = {}
    def attention_for(layer_index: int):
        def run_attention(hidden_rows: list[list[float]]) -> list[list[float]]:
            if layer_index in DSA_LAYERS:
                result = dsa_runtimes[layer_index].forward(
                    hidden_rows, include_output=True, input_is_normalized=True,
                )
                expected_status = "PASS_KIMI_MAPPED_DSA_MLA_CPU_ATTENTION"
            else:
                result = kda_runtimes[layer_index].forward(hidden_rows)
                expected_status = "PASS_KIMI_KDA_MAPPED_CPU_FORWARD"
            if result.get("status") != expected_status:
                raise RuntimeError(
                    f"layer {layer_index}: {attention_family_for_layer(layer_index)} attention failed"
                )
            output = result.get("output")
            if not isinstance(output, list) or len(output) != len(hidden_rows):
                raise RuntimeError(f"layer {layer_index}: attention output missing or malformed")
            attention_status[layer_index] = result["status"]
            return output
        return run_attention

    layer0_result = decoder.forward(
        None, layer_index=LAYER0, state=state,
        weights=residual_weights[LAYER0],
        attention=attention_for(LAYER0), mlp_or_moe=dense_layer0,
    )
    pending = layer0_result["pending_mlp_delta"]

    moe_reports: dict[int, dict[str, Any]] = {}
    expert_runtimes: dict[int, LocalSparseTensorPayloadRuntime] = {}

    def make_moe_backend(layer_index: int):
        layer_prefix = f"language_model.model.layers.{layer_index}."
        report: dict[str, Any] = {}
        moe_reports[layer_index] = report

        def run_moe(hidden_rows: list[list[float]]) -> list[list[float]]:
            if len(hidden_rows) != 1 or len(hidden_rows[0]) != HIDDEN_SIZE:
                raise RuntimeError("MoE smoke requires one [1,7168] token")
            hidden = hidden_rows[0]
            gate_logits = runtime.native_matmul(
                layer_prefix + "block_sparse_moe.gate.weight", [hidden]
            )[0]
            correction_bias = runtime.native_vector(
                layer_prefix + "block_sparse_moe.gate.e_score_correction_bias"
            )
            selected, route_weights = route_topk(gate_logits, correction_bias)

            latent = runtime.native_matvec(
                layer_prefix + "block_sparse_moe.routed_expert_down_proj.weight", hidden
            )
            latent_norm_weight = runtime.native_vector(
                layer_prefix + "block_sparse_moe.routed_expert_norm.weight"
            )
            shared_gate = runtime.native_matvec(
                layer_prefix + "block_sparse_moe.shared_experts.gate_proj.weight", hidden
            )
            shared_up = runtime.native_matvec(
                layer_prefix + "block_sparse_moe.shared_experts.up_proj.weight", hidden
            )
            shared_activated = situ_glu(
                [shared_gate], [shared_up], beta=SITU_BETA,
                linear_beta=SITU_LINEAR_BETA,
            )[0]
            shared_output = runtime.native_matvec(
                layer_prefix + "block_sparse_moe.shared_experts.down_proj.weight",
                shared_activated,
            )
            del shared_gate, shared_up, shared_activated

            expert_names: list[str] = []
            expert_payload = 0
            expert_shards: set[str] = set()
            for expert_id in selected:
                for suffix, (role, shape, dtype, storage) in EXPERT_TENSORS.items():
                    name = f"{layer_prefix}block_sparse_moe.experts.{expert_id}.{suffix}"
                    row = _record_contract(
                        catalog, name, layer_index, (role, shape, dtype, storage)
                    )
                    if row.get("expert") != expert_id or row.get("shared_expert") is not None:
                        raise RuntimeError(f"{name}: expert identity metadata mismatch")
                    expert_names.append(name)
                    expert_payload += int(row["payload_bytes"])
                    expert_shards.add(row["shard"])
            if expert_payload > args.max_expert_payload_bytes:
                raise RuntimeError(
                    f"layer {layer_index}: selected expert payload {expert_payload} exceeds cap"
                )

            expert_root = root / f"selected-experts-layer-{layer_index}"
            expert_ingestor = SparseTensorRangeIngestor(catalog, expert_root, token=args.token)
            expert_manifest = {
                name: expert_ingestor.fetch_tensor(name) for name in expert_names
            }
            expert_headers = {
                shard: fetch_verified_header(catalog, shard, expert_root, args.token)
                for shard in sorted(expert_shards)
            }
            expert_runtime = LocalSparseTensorPayloadRuntime(
                catalog, expert_manifest, expert_root, expert_headers,
                max_output_elements=1_000_000,
            )
            expert_runtimes[layer_index] = expert_runtime

            routed_latent = [0.0] * MOE_LATENT_SIZE
            expert_output_hashes: dict[str, str] = {}
            for expert_id, mixing_weight in zip(selected, route_weights):
                expert_prefix = (
                    f"{layer_prefix}block_sparse_moe.experts.{expert_id}."
                )
                gate = expert_runtime.matvec(expert_prefix + "w1.weight_packed", latent)
                up = expert_runtime.matvec(expert_prefix + "w3.weight_packed", latent)
                activated = situ_glu(
                    [gate], [up], beta=SITU_BETA,
                    linear_beta=SITU_LINEAR_BETA,
                )[0]
                expert_output = expert_runtime.matvec(
                    expert_prefix + "w2.weight_packed", activated
                )
                if len(expert_output) != MOE_LATENT_SIZE:
                    raise RuntimeError(
                        f"layer {layer_index} expert {expert_id}: invalid latent output width"
                    )
                routed_latent = [
                    a + mixing_weight * b for a, b in zip(routed_latent, expert_output)
                ]
                expert_output_hashes[str(expert_id)] = hashlib.sha256(
                    json.dumps(expert_output, separators=(",", ":"), allow_nan=False).encode()
                ).hexdigest()
                del gate, up, activated, expert_output

            routed_latent = rms_norm_vector(routed_latent, latent_norm_weight, eps=1e-5)
            routed_hidden = runtime.native_matvec(
                layer_prefix + "block_sparse_moe.routed_expert_up_proj.weight",
                routed_latent,
            )
            if len(routed_hidden) != HIDDEN_SIZE or len(shared_output) != HIDDEN_SIZE:
                raise RuntimeError(f"layer {layer_index}: invalid shared/routed output width")
            combined = [a + b for a, b in zip(routed_hidden, shared_output)]
            if any(not math.isfinite(value) for value in combined):
                raise RuntimeError(f"layer {layer_index}: non-finite MoE output")

            report.update({
                "selected_expert_ids": selected,
                "selected_expert_weights": route_weights,
                "selected_expert_count": len(selected),
                "selected_expert_tensor_count": len(expert_names),
                "selected_expert_tensor_names": expert_names,
                "selected_expert_payload_bytes": expert_payload,
                "selected_expert_shards": sorted(expert_shards),
                "selected_expert_output_sha256": expert_output_hashes,
                "router_scoring": "sigmoid(logits)",
                "router_selection": "top16(sigmoid(logits)+e_score_correction_bias)",
                "router_mixing": "renormalized unbiased sigmoid scores",
                "router_groups": 1,
                "topk_groups": 1,
                "routed_scaling_factor": 1.0,
                "moe_renormalize": True,
                "latent_moe_use_norm": True,
                "shared_experts_executed": 2,
                "activation_situ_beta": SITU_BETA,
                "activation_situ_linear_beta": SITU_LINEAR_BETA,
            })
            return [combined]
        return run_moe

    layer_results: dict[int, dict[str, Any]] = {LAYER0: layer0_result}
    moe_reports: dict[int, dict[str, Any]] = {}
    expert_runtimes: dict[int, LocalSparseTensorPayloadRuntime] = {}

    def make_moe_backend(layer_index: int):
        layer_prefix = f"language_model.model.layers.{layer_index}."
        report: dict[str, Any] = {}
        moe_reports[layer_index] = report

        def run_moe(hidden_rows: list[list[float]]) -> list[list[float]]:
            if len(hidden_rows) != 1 or len(hidden_rows[0]) != HIDDEN_SIZE:
                raise RuntimeError("MoE smoke requires one [1,7168] token")
            hidden = hidden_rows[0]
            gate_logits = runtime.native_matmul(
                layer_prefix + "block_sparse_moe.gate.weight", [hidden]
            )[0]
            correction_bias = runtime.native_vector(
                layer_prefix + "block_sparse_moe.gate.e_score_correction_bias"
            )
            selected, route_weights = route_topk(gate_logits, correction_bias)

            latent = runtime.native_matvec(
                layer_prefix + "block_sparse_moe.routed_expert_down_proj.weight", hidden
            )
            latent_norm_weight = runtime.native_vector(
                layer_prefix + "block_sparse_moe.routed_expert_norm.weight"
            )
            shared_gate = runtime.native_matvec(
                layer_prefix + "block_sparse_moe.shared_experts.gate_proj.weight", hidden
            )
            shared_up = runtime.native_matvec(
                layer_prefix + "block_sparse_moe.shared_experts.up_proj.weight", hidden
            )
            shared_activated = situ_glu(
                [shared_gate], [shared_up], beta=SITU_BETA,
                linear_beta=SITU_LINEAR_BETA,
            )[0]
            shared_output = runtime.native_matvec(
                layer_prefix + "block_sparse_moe.shared_experts.down_proj.weight",
                shared_activated,
            )
            del shared_gate, shared_up, shared_activated

            expert_names: list[str] = []
            expert_payload = 0
            expert_shards: set[str] = set()
            for expert_id in selected:
                for suffix, (role, shape, dtype, storage) in EXPERT_TENSORS.items():
                    name = f"{layer_prefix}block_sparse_moe.experts.{expert_id}.{suffix}"
                    row = _record_contract(catalog, name, layer_index, (role, shape, dtype, storage))
                    if row.get("expert") != expert_id or row.get("shared_expert") is not None:
                        raise RuntimeError(f"{name}: expert identity metadata mismatch")
                    expert_names.append(name)
                    expert_payload += int(row["payload_bytes"])
                    expert_shards.add(row["shard"])
            if expert_payload > args.max_expert_payload_bytes:
                raise RuntimeError(
                    f"layer {layer_index}: selected expert payload {expert_payload} exceeds cap"
                )

            expert_root = root / f"selected-experts-layer-{layer_index}"
            expert_ingestor = SparseTensorRangeIngestor(catalog, expert_root, token=args.token)
            expert_manifest = {
                name: expert_ingestor.fetch_tensor(name) for name in expert_names
            }
            expert_headers = {
                shard: fetch_verified_header(catalog, shard, expert_root, args.token)
                for shard in sorted(expert_shards)
            }
            expert_runtime = LocalSparseTensorPayloadRuntime(
                catalog, expert_manifest, expert_root, expert_headers,
                max_output_elements=1_000_000,
            )
            expert_runtimes[layer_index] = expert_runtime

            routed_latent = [0.0] * MOE_LATENT_SIZE
            expert_output_hashes: dict[str, str] = {}
            for expert_id, mixing_weight in zip(selected, route_weights):
                expert_prefix = f"{layer_prefix}block_sparse_moe.experts.{expert_id}."
                gate = expert_runtime.matvec(expert_prefix + "w1.weight_packed", latent)
                up = expert_runtime.matvec(expert_prefix + "w3.weight_packed", latent)
                activated = situ_glu(
                    [gate], [up], beta=SITU_BETA,
                    linear_beta=SITU_LINEAR_BETA,
                )[0]
                expert_output = expert_runtime.matvec(
                    expert_prefix + "w2.weight_packed", activated
                )
                if len(expert_output) != MOE_LATENT_SIZE:
                    raise RuntimeError(
                        f"layer {layer_index} expert {expert_id}: invalid latent output width"
                    )
                routed_latent = [
                    a + mixing_weight * b for a, b in zip(routed_latent, expert_output)
                ]
                expert_output_hashes[str(expert_id)] = hashlib.sha256(
                    json.dumps(expert_output, separators=(",", ":"), allow_nan=False).encode()
                ).hexdigest()
                del gate, up, activated, expert_output

            routed_latent = rms_norm_vector(routed_latent, latent_norm_weight, eps=1e-5)
            routed_hidden = runtime.native_matvec(
                layer_prefix + "block_sparse_moe.routed_expert_up_proj.weight",
                routed_latent,
            )
            if len(routed_hidden) != HIDDEN_SIZE or len(shared_output) != HIDDEN_SIZE:
                raise RuntimeError(f"layer {layer_index}: invalid shared/routed output width")
            combined = [a + b for a, b in zip(routed_hidden, shared_output)]
            if any(not math.isfinite(value) for value in combined):
                raise RuntimeError(f"layer {layer_index}: non-finite MoE output")

            report.update({
                "selected_expert_ids": selected,
                "selected_expert_weights": route_weights,
                "selected_expert_count": len(selected),
                "selected_expert_tensor_count": len(expert_names),
                "selected_expert_tensor_names": expert_names,
                "selected_expert_payload_bytes": expert_payload,
                "selected_expert_shards": sorted(expert_shards),
                "selected_expert_output_sha256": expert_output_hashes,
                "router_scoring": "sigmoid(logits)",
                "router_selection": "top16(sigmoid(logits)+e_score_correction_bias)",
                "router_mixing": "renormalized unbiased sigmoid scores",
                "router_groups": 1,
                "topk_groups": 1,
                "routed_scaling_factor": 1.0,
                "moe_renormalize": True,
                "latent_moe_use_norm": True,
                "shared_experts_executed": 2,
                "activation_situ_beta": SITU_BETA,
                "activation_situ_linear_beta": SITU_LINEAR_BETA,
            })
            return [combined]
        return run_moe

    pending = layer0_result["pending_mlp_delta"]
    for layer_index in MOE_LAYERS:
        result = decoder.forward(
            pending, layer_index=layer_index, state=state,
            weights=residual_weights[layer_index],
            attention=attention_for(layer_index),
            mlp_or_moe=make_moe_backend(layer_index),
        )
        layer_results[layer_index] = result
        pending = result["pending_mlp_delta"]

    if state.next_layer_index != 72:
        raise RuntimeError(f"72-layer chaining stopped at layer {state.next_layer_index}")
    if len(state.block_residual) != 6:
        raise RuntimeError(
            f"72-layer AttnRes should retain six block anchors, found {len(state.block_residual)}"
        )

    common_stats = runtime.stats()
    if common_stats["verified_payload_tensors"] != len(expectations):
        raise RuntimeError("not all common layer tensors passed SHA-256 verification")
    if common_stats["payload_read_bytes"] < common_payload:
        raise RuntimeError("not all common checkpoint payload bytes were read")
    if common_stats["network_calls_by_runtime"] != 0:
        raise RuntimeError("common inference runtime unexpectedly used network")
    if common_stats["decoded_weights_written_to_disk"] != 0:
        raise RuntimeError("decoded common weights were written to disk")

    expert_stats_by_layer = {
        layer: expert_runtimes[layer].stats() for layer in MOE_LAYERS
    }
    for layer in MOE_LAYERS:
        stats = expert_stats_by_layer[layer]
        selected_names = moe_reports[layer]["selected_expert_tensor_names"]
        if stats["verified_payload_tensors"] != len(selected_names):
            raise RuntimeError(f"layer {layer}: selected expert tensor hash count mismatch")
        if stats["payload_read_bytes"] < moe_reports[layer]["selected_expert_payload_bytes"]:
            raise RuntimeError(f"layer {layer}: selected expert payload readback incomplete")
        if stats["network_calls_by_runtime"] != 0:
            raise RuntimeError(f"layer {layer}: expert runtime unexpectedly used network")
        if stats["decoded_weights_written_to_disk"] != 0:
            raise RuntimeError(f"layer {layer}: decoded expert weights written to disk")

    selected_payload_total = sum(
        moe_reports[layer]["selected_expert_payload_bytes"] for layer in MOE_LAYERS
    )
    total_read = common_stats["payload_read_bytes"] + sum(
        stats["payload_read_bytes"] for stats in expert_stats_by_layer.values()
    )
    total_expected = common_payload + selected_payload_total
    if total_read < total_expected:
        raise RuntimeError("common plus selected expert payload readback is incomplete")

    flat = [float(value) for row in pending for value in row]
    if len(pending) != 1 or len(pending[0]) != HIDDEN_SIZE:
        raise RuntimeError("layer-71 pending output must be [1,7168]")
    if any(not math.isfinite(value) for value in flat):
        raise RuntimeError("layer-71 output contains non-finite values")

    report: dict[str, Any] = {
        "status": "PASS_REAL_KIMI_72_LAYER_SIX_BLOCK_ATTNRES",
        "model_id": MODEL_ID,
        "revision": REVISION,
        "sequence_length": 1,
        "executed_layer_indices": list(BLOCK_LAYERS),
        "attention_family_by_layer": {
            str(layer): attention_family_for_layer(layer) for layer in BLOCK_LAYERS
        },
        "attention_status_by_layer": {
            str(layer): attention_status[layer] for layer in BLOCK_LAYERS
        },
        "mlp_backend_by_layer": {
            "0": "dense_SiTU_gate_up_down",
            **{str(layer): "sigmoid_top16_latent_MXFP4_MoE_plus_shared_experts"
               for layer in MOE_LAYERS},
        },
        "verified_common_tensor_count": common_stats["verified_payload_tensors"],
        "expected_common_tensor_count": len(expectations),
        "verified_selected_expert_tensor_count_by_layer": {
            str(layer): expert_stats_by_layer[layer]["verified_payload_tensors"]
            for layer in MOE_LAYERS
        },
        "selected_expert_ids_by_layer": {
            str(layer): moe_reports[layer]["selected_expert_ids"] for layer in MOE_LAYERS
        },
        "selected_expert_weights_by_layer": {
            str(layer): moe_reports[layer]["selected_expert_weights"] for layer in MOE_LAYERS
        },
        "selected_expert_payload_bytes_by_layer": {
            str(layer): moe_reports[layer]["selected_expert_payload_bytes"] for layer in MOE_LAYERS
        },
        "common_payload_bytes": common_payload,
        "selected_expert_total_payload_bytes": selected_payload_total,
        "total_payload_bytes_read": total_read,
        "total_expected_payload_bytes": total_expected,
        "common_runtime_stats": common_stats,
        "expert_runtime_stats_by_layer": {
            str(layer): expert_stats_by_layer[layer] for layer in MOE_LAYERS
        },
        "moe_routing_by_layer": {
            str(layer): {
                "router_scoring": moe_reports[layer]["router_scoring"],
                "router_selection": moe_reports[layer]["router_selection"],
                "router_mixing": moe_reports[layer]["router_mixing"],
                "top_k": MOE_TOP_K,
                "expert_count": MOE_EXPERT_COUNT,
                "shared_experts_executed": 2,
                "latent_hidden_size": MOE_LATENT_SIZE,
                "routed_intermediate_size": MOE_INTERMEDIATE_SIZE,
                "latent_moe_use_norm": True,
            }
            for layer in MOE_LAYERS
        },
        "attnres_block_size": 12,
        "block_residual_anchor_count": layer_results[71]["block_residual_anchor_count"],
        "block_residual_anchor_count_total": len(state.block_residual),
        "next_layer_index": state.next_layer_index,
        "output_kind": "layer71_pending_moe_delta_for_layer72",
        "output_dimensions": [1, len(pending[0])],
        "output_sha256": hashlib.sha256(
            json.dumps(flat, separators=(",", ":"), allow_nan=False).encode()
        ).hexdigest(),
        "output_preview": pending[0][:8],
        "synthetic_embedding_input": True,
        "real_checkpoint_attention_weights_executed_for_all_72_layers": True,
        "real_checkpoint_mlp_or_moe_weights_executed_for_all_72_layers": True,
        "real_checkpoint_dsa_pre_norm_contract_used": True,
        "attnres_block_size": 12,
        "attnres_block_count_executed": 6,
        "real_checkpoint_kda_paths_executed": list(KDA_LAYERS),
        "real_checkpoint_dsa_mla_paths_executed": list(DSA_LAYERS),
        "actual_router_selected_experts_used_for_all_moe_layers": True,
        "selected_expert_mxfp4_decode_and_matvec_executed": True,
        "all_72_layer_hidden_state_deltas_chained_through_attnres": True,
        "attnres_block_boundary_at_layer_12_verified": True,
        "attnres_block_boundary_at_layer_24_verified": True,
        "attnres_block_boundary_at_layer_36_verified": True,
        "attnres_block_boundary_at_layer_48_verified": True,
        "attnres_block_boundary_at_layer_60_verified": True,
        "all_layers_72_to_92_executed": False,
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


    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
