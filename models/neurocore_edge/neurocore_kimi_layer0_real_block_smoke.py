#!/usr/bin/env python3
"""Execute Kimi K3.1 Pro layer 0 end-to-end with real KDA, dense MLP and AttnRes weights.

Layer 0 is the sole dense MLP layer in the pinned checkpoint. This smoke
fetches exact Safetensors ranges for 14 KDA tensors, 3 dense MLP matrices, and
6 per-layer AttnRes/RMSNorm vectors, verifies hashes, then runs a tiny
synthetic-hidden sequence through the complete single decoder block.

The official pinned config uses SiTU-GLU with beta=4.0 and linear_beta=25.0.
Attention and MLP weights are real checkpoint tensors; embeddings are
deterministic synthetic hidden vectors. It does not execute layers 1..92,
global final AttnRes, tokenizer embeddings, or text generation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Sequence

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

LAYER = 0
DENSE_INTERMEDIATE_SIZE = 33792
SITU_BETA = 4.0
SITU_LINEAR_BETA = 25.0

MLP_TENSORS = {
    "mlp.gate_proj.weight": ("mlp", [DENSE_INTERMEDIATE_SIZE, HIDDEN_SIZE]),
    "mlp.up_proj.weight": ("mlp", [DENSE_INTERMEDIATE_SIZE, HIDDEN_SIZE]),
    "mlp.down_proj.weight": ("mlp", [HIDDEN_SIZE, DENSE_INTERMEDIATE_SIZE]),
}
RESIDUAL_TENSORS = {
    "input_layernorm.weight": ("normalization", [HIDDEN_SIZE]),
    "self_attention_res_norm.weight": ("attention", [HIDDEN_SIZE]),
    "self_attention_res_proj.weight": ("attention", [1, HIDDEN_SIZE]),
    "post_attention_layernorm.weight": ("attention", [HIDDEN_SIZE]),
    "mlp_res_norm.weight": ("normalization", [HIDDEN_SIZE]),
    "mlp_res_proj.weight": ("residual_projection", [1, HIDDEN_SIZE]),
}


def synthetic_sequence(length: int) -> list[list[float]]:
    return synthetic_hidden(length, HIDDEN_SIZE)


def _sigmoid(value: float) -> float:
    value = max(-80.0, min(80.0, value))
    return 1.0 / (1.0 + math.exp(-value))


def situ_glu(
    gate_rows: Sequence[Sequence[float]],
    up_rows: Sequence[Sequence[float]],
    *,
    beta: float = SITU_BETA,
    linear_beta: float = SITU_LINEAR_BETA,
) -> list[list[float]]:
    """Reference SiTU-GLU: beta*tanh(gate/beta)*sigmoid(gate) * linear_beta*tanh(up/linear_beta)."""
    if not math.isfinite(beta) or beta <= 0 or not math.isfinite(linear_beta) or linear_beta <= 0:
        raise ValueError("SiTU beta values must be positive and finite")
    if len(gate_rows) != len(up_rows):
        raise RuntimeError("SiTU gate/up token counts differ")
    outputs: list[list[float]] = []
    for token, (gate, up) in enumerate(zip(gate_rows, up_rows)):
        if len(gate) != DENSE_INTERMEDIATE_SIZE or len(up) != DENSE_INTERMEDIATE_SIZE:
            raise RuntimeError(f"SiTU token {token}: incorrect intermediate width")
        row = []
        for g, u in zip(gate, up):
            if not math.isfinite(float(g)) or not math.isfinite(float(u)):
                raise RuntimeError("SiTU input contains a non-finite value")
            gate_act = beta * math.tanh(float(g) / beta) * _sigmoid(float(g))
            up_act = linear_beta * math.tanh(float(u) / linear_beta)
            row.append(gate_act * up_act)
        outputs.append(row)
    return outputs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", required=True, type=Path)
    parser.add_argument("--cache", type=Path, default=Path("neurocore-kimi-layer0-real-block-cache"))
    parser.add_argument("--sequence-length", type=int, default=2)
    parser.add_argument("--max-payload-bytes", type=int, default=2_500_000_000)
    parser.add_argument("--token", default=os.environ.get("HF_TOKEN"))
    parser.add_argument("--output", type=Path, default=Path("kimi-layer0-real-block-report.json"))
    args = parser.parse_args()

    if not 1 <= args.sequence_length <= 2:
        raise ValueError("sequence-length must be 1..2 for the bounded CPU smoke")
    if args.max_payload_bytes <= 0:
        raise ValueError("max-payload-bytes must be positive")

    catalog = decode_full_model_map(args.map)
    if catalog.get("model_id") != MODEL_ID or catalog.get("revision") != REVISION:
        raise RuntimeError("tensor map does not match the pinned Kimi revision")
    tensor_records = catalog.get("tensors")
    if not isinstance(tensor_records, dict):
        raise RuntimeError("pinned tensor map has no tensor inventory")

    prefix = f"language_model.model.layers.{LAYER}."
    kda_names = [prefix + "self_attn." + suffix for suffix in KDA_SUFFIXES]
    mlp_expectations = {
        prefix + suffix: (role, shape, "BF16")
        for suffix, (role, shape) in MLP_TENSORS.items()
    }
    residual_expectations = {
        prefix + suffix: (role, shape, "BF16")
        for suffix, (role, shape) in RESIDUAL_TENSORS.items()
    }
    expectations: dict[str, tuple[str, list[int], str]] = {}
    for name in kda_names:
        row = tensor_records.get(name)
        if not isinstance(row, dict):
            raise RuntimeError(f"required layer-0 KDA tensor missing: {name}")
        expectations[name] = (
            "attention", list(row.get("shape", [])), str(row.get("dtype"))
        )
    expectations.update(mlp_expectations)
    expectations.update(residual_expectations)

    expected_roles = set()
    payload_bytes = 0
    source_shards: set[str] = set()
    for name, (role, shape, dtype) in expectations.items():
        row = tensor_records.get(name)
        if (not isinstance(row, dict) or row.get("name") != name
                or row.get("layer") != LAYER or row.get("role") != role
                or row.get("shape") != shape or row.get("dtype") != dtype
                or row.get("storage_kind") != "native" or row.get("expert") is not None):
            raise RuntimeError(f"{name}: layer-0 tensor metadata contract mismatch")
        expected_roles.add(role)
        payload_bytes += int(row["payload_bytes"])
        source_shards.add(row["shard"])
    if len(expectations) != 23:
        raise RuntimeError(f"expected exactly 23 real layer-0 tensors, got {len(expectations)}")
    if payload_bytes > args.max_payload_bytes:
        raise RuntimeError(f"layer-0 payload budget exceeded: {payload_bytes} > {args.max_payload_bytes}")

    root = args.cache.resolve()
    root.mkdir(parents=True, exist_ok=True)
    ingestor = SparseTensorRangeIngestor(catalog, root, token=args.token)
    manifest = {name: ingestor.fetch_tensor(name) for name in expectations}
    headers = {
        shard: fetch_verified_header(catalog, shard, root, args.token)
        for shard in sorted(source_shards)
    }
    tensor_runtime = LocalSparseTensorPayloadRuntime(
        catalog, manifest, root, headers, max_output_elements=1_000_000
    )

    # Construct the actual KDA attention adapter and the six real AttnRes vectors.
    kda = KimiKDAProjectionRuntime.from_tensor_catalog(
        tensor_runtime, catalog, layer_index=LAYER,
        hidden_size=HIDDEN_SIZE, num_heads=NUM_HEADS, head_dim=HEAD_DIM,
        conv_kernel_size=CONV_KERNEL_SIZE, gate_lower_bound=-5.0,
    )
    residual_weights = load_layer_residual_weights(
        tensor_runtime, catalog, layer_index=LAYER, hidden_size=HIDDEN_SIZE
    )

    gate_name = prefix + "mlp.gate_proj.weight"
    up_name = prefix + "mlp.up_proj.weight"
    down_name = prefix + "mlp.down_proj.weight"

    def dense_situ_mlp(normalized_rows: list[list[float]]) -> list[list[float]]:
        gate = tensor_runtime.native_matmul(gate_name, normalized_rows)
        up = tensor_runtime.native_matmul(up_name, normalized_rows)
        activated = situ_glu(gate, up)
        del gate, up
        output = tensor_runtime.native_matmul(down_name, activated)
        del activated
        return output

    state = KimiDecoderResidualState.from_embeddings(
        synthetic_sequence(args.sequence_length), hidden_size=HIDDEN_SIZE
    )
    decoder = KimiDecoderBlockResidualRuntime(
        hidden_size=HIDDEN_SIZE, block_size=12, layer_count=93
    )
    kda_result: dict[str, Any] = {}

    def real_kda_attention(normalized_rows: list[list[float]]) -> list[list[float]]:
        result = kda.forward(normalized_rows)
        if result.get("status") != "PASS_KIMI_KDA_MAPPED_CPU_FORWARD":
            raise RuntimeError("real KDA attention operator did not pass")
        kda_result["status"] = result["status"]
        kda_result["safety"] = result.get("safety", {})
        return result["output"]

    layer_result = decoder.forward(
        None,
        layer_index=LAYER,
        state=state,
        weights=residual_weights,
        attention=real_kda_attention,
        mlp_or_moe=dense_situ_mlp,
    )
    pending = layer_result["pending_mlp_delta"]
    if len(pending) != args.sequence_length or any(len(row) != HIDDEN_SIZE for row in pending):
        raise RuntimeError("layer-0 MLP delta has invalid [tokens,7168] shape")
    if any(not math.isfinite(value) for row in pending for value in row):
        raise RuntimeError("layer-0 MLP delta contains non-finite values")

    stats = tensor_runtime.stats()
    if stats.get("verified_payload_tensors") != len(expectations):
        raise RuntimeError("not all 23 layer-0 tensor payloads were SHA-256 verified")
    if stats.get("payload_read_bytes", 0) < payload_bytes:
        raise RuntimeError("not all layer-0 checkpoint tensor payload bytes were read")
    if stats.get("network_calls_by_runtime") != 0:
        raise RuntimeError("local layer-0 inference runtime unexpectedly used network")
    if stats.get("decoded_weights_written_to_disk") != 0:
        raise RuntimeError("decoded layer-0 weights were written to disk")

    flat = [value for row in pending for value in row]
    report: dict[str, Any] = {
        "status": "PASS_REAL_KIMI_LAYER0_KDA_DENSE_MLP_ATTNRES_BLOCK",
        "model_id": MODEL_ID,
        "revision": REVISION,
        "layer": LAYER,
        "sequence_length": args.sequence_length,
        "verified_tensor_count": stats["verified_payload_tensors"],
        "tensor_names": list(expectations),
        "payload_bytes": payload_bytes,
        "source_shards": sorted(source_shards),
        "runtime_stats": stats,
        "attention_backend": "KimiKDAProjectionRuntime",
        "attention_runtime_status": kda_result.get("status"),
        "mlp_backend": "real_dense_gate_up_down_projection",
        "mlp_activation": "SiTU-GLU",
        "activation_situ_beta": SITU_BETA,
        "activation_situ_linear_beta": SITU_LINEAR_BETA,
        "attnres_backend": "KimiDecoderBlockResidualRuntime",
        "attnres_block_size": 12,
        "block_boundary": layer_result["block_boundary"],
        "block_residual_anchor_count": layer_result["block_residual_anchor_count"],
        "output_kind": "pending_mlp_delta_to_next_decoder_layer",
        "output_dimensions": [len(pending), len(pending[0])],
        "output_sha256": hashlib.sha256(
            json.dumps(flat, separators=(",", ":"), allow_nan=False).encode()
        ).hexdigest(),
        "output_preview": pending[0][:8],
        "synthetic_hidden_embedding_input": True,
        "real_checkpoint_kda_attention_weights_executed": True,
        "real_checkpoint_dense_mlp_weights_executed": True,
        "real_checkpoint_layer_attnres_weights_executed": True,
        "all_23_tensor_payload_hashes_verified": True,
        "layers_1_to_92_executed": False,
        "global_final_attnres_executed": False,
        "tokenizer_embeddings_used": False,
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
