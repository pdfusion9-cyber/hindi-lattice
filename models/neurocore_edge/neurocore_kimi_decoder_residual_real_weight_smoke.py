#!/usr/bin/env python3
"""Smoke-test Kimi AttnRes with exact, hash-verified real checkpoint vectors.

Loads layer-0's six AttnRes/RMSNorm vectors and the model-level final three
vectors. Synthetic embedding/attention/MLP deltas exercise the residual math;
attention and MLP weights are NOT loaded or executed by this smoke.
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
from neurocore_kimi_dsa_real_layer_smoke import (
    MODEL_ID, REVISION, fetch_verified_header,
)
from neurocore_kimi_local_weight_runtime import LocalSparseTensorPayloadRuntime
from neurocore_kimi_sparse_range_ingest import SparseTensorRangeIngestor
from neurocore_kimi_decoder_block_residual import (
    attn_residual_mix,
    load_final_residual_weights,
    load_layer_residual_weights,
)

LAYER = 0
HIDDEN_SIZE = 7168
LAYER_SUFFIX_ROLES = {
    "input_layernorm.weight": ("normalization", [HIDDEN_SIZE]),
    "self_attention_res_norm.weight": ("attention", [HIDDEN_SIZE]),
    "self_attention_res_proj.weight": ("attention", [1, HIDDEN_SIZE]),
    "post_attention_layernorm.weight": ("attention", [HIDDEN_SIZE]),
    "mlp_res_norm.weight": ("normalization", [HIDDEN_SIZE]),
    "mlp_res_proj.weight": ("residual_projection", [1, HIDDEN_SIZE]),
}
GLOBAL_TENSORS = {
    "language_model.model.output_attn_res_norm.weight": ("normalization", [HIDDEN_SIZE]),
    "language_model.model.output_attn_res_proj.weight": ("residual_projection", [1, HIDDEN_SIZE]),
    "language_model.model.norm.weight": ("normalization", [HIDDEN_SIZE]),
}


def synthetic_row(seed: int) -> list[float]:
    return [
        (float(((index * 17 + seed * 29) % 101) - 50) / 50.0)
        for index in range(HIDDEN_SIZE)
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", required=True, type=Path)
    parser.add_argument("--cache", type=Path, default=Path("neurocore-kimi-residual-real-weight-cache"))
    parser.add_argument("--max-payload-bytes", type=int, default=2_000_000)
    parser.add_argument("--token", default=os.environ.get("HF_TOKEN"))
    parser.add_argument("--output", type=Path, default=Path("kimi-residual-real-weight-report.json"))
    args = parser.parse_args()

    if args.max_payload_bytes <= 0:
        raise ValueError("max-payload-bytes must be positive")
    catalog = decode_full_model_map(args.map)
    if catalog.get("model_id") != MODEL_ID or catalog.get("revision") != REVISION:
        raise RuntimeError("tensor map does not match the pinned Kimi revision")

    layer_prefix = f"language_model.model.layers.{LAYER}."
    tensor_expectations = {
        layer_prefix + suffix: (role, shape, LAYER)
        for suffix, (role, shape) in LAYER_SUFFIX_ROLES.items()
    }
    tensor_expectations.update({
        name: (role, shape, None)
        for name, (role, shape) in GLOBAL_TENSORS.items()
    })
    tensors = catalog.get("tensors")
    if not isinstance(tensors, dict):
        raise RuntimeError("pinned tensor map has no tensor inventory")

    names = list(tensor_expectations)
    payload_bytes = 0
    shards: set[str] = set()
    for name, (role, shape, layer) in tensor_expectations.items():
        row = tensors.get(name)
        if not isinstance(row, dict):
            raise RuntimeError(f"required residual tensor is missing: {name}")
        if (row.get("name") != name or row.get("layer") != layer
                or row.get("role") != role or row.get("shape") != shape
                or row.get("dtype") != "BF16" or row.get("storage_kind") != "native"
                or row.get("expert") is not None):
            raise RuntimeError(f"{name}: residual tensor map contract mismatch")
        payload_bytes += int(row["payload_bytes"])
        shards.add(row["shard"])
    if payload_bytes > args.max_payload_bytes:
        raise RuntimeError(f"residual vector payload budget exceeded: {payload_bytes}")

    root = args.cache.resolve()
    root.mkdir(parents=True, exist_ok=True)
    ingestor = SparseTensorRangeIngestor(catalog, root, token=args.token)
    manifest = {name: ingestor.fetch_tensor(name) for name in names}
    headers = {
        shard: fetch_verified_header(catalog, shard, root, args.token)
        for shard in sorted(shards)
    }
    runtime = LocalSparseTensorPayloadRuntime(
        catalog, manifest, root, headers, max_output_elements=HIDDEN_SIZE
    )

    layer_weights = load_layer_residual_weights(
        runtime, catalog, layer_index=LAYER, hidden_size=HIDDEN_SIZE
    )
    final_weights = load_final_residual_weights(
        runtime, catalog, hidden_size=HIDDEN_SIZE
    )

    # Exercise the actual checkpoint AttnRes/RMSNorm vectors on a single
    # deterministic synthetic token and deterministic synthetic sublayer deltas.
    prefix = [synthetic_row(0)]
    pre_attention, prefix_after_pre, anchors = attn_residual_mix(
        prefix, None, [], num_blocks=0, block_write_index=0,
        norm_weight=layer_weights.attention_res_norm,
        projection_weight=layer_weights.attention_res_projection,
        output_norm_weight=layer_weights.input_norm,
    )
    attention_delta = [[((index % 19) - 9) * 0.0001 for index in range(HIDDEN_SIZE)]]
    post_attention, prefix_after_post, anchors = attn_residual_mix(
        attention_delta, None, anchors, num_blocks=1,
        norm_weight=layer_weights.mlp_res_norm,
        projection_weight=layer_weights.mlp_res_projection,
        output_norm_weight=layer_weights.post_attention_norm,
    )
    mlp_delta = [[((index % 13) - 6) * 0.00005 for index in range(HIDDEN_SIZE)]]
    final_output, final_prefix, _ = attn_residual_mix(
        prefix_after_post, mlp_delta, anchors, num_blocks=1,
        norm_weight=final_weights.output_res_norm,
        projection_weight=final_weights.output_res_projection,
        output_norm_weight=final_weights.model_norm,
    )

    output = final_output[0]
    if len(output) != HIDDEN_SIZE or any(not math.isfinite(value) for value in output):
        raise RuntimeError("final real-weight AttnRes output is not finite [7168]")
    stats = runtime.stats()
    if stats.get("verified_payload_tensors") != len(names):
        raise RuntimeError("not all 9 residual vector payload hashes were verified")
    if stats.get("payload_read_bytes", 0) < payload_bytes:
        raise RuntimeError("not all nine residual tensor payload bytes were actually read")
    if stats.get("network_calls_by_runtime") != 0:
        raise RuntimeError("local residual runtime unexpectedly used network")
    if stats.get("decoded_weights_written_to_disk") != 0:
        raise RuntimeError("decoded residual weights were written to disk")

    report: dict[str, Any] = {
        "status": "PASS_REAL_KIMI_ATTnRES_RESIDUAL_VECTOR_SMOKE",
        "model_id": MODEL_ID,
        "revision": REVISION,
        "layer": LAYER,
        "verified_tensor_count": stats["verified_payload_tensors"],
        "tensor_names": names,
        "payload_bytes": payload_bytes,
        "source_shards": sorted(shards),
        "runtime_stats": stats,
        "hidden_size": HIDDEN_SIZE,
        "block_size": 12,
        "synthetic_embedding_input": True,
        "synthetic_attention_delta": True,
        "synthetic_mlp_delta": True,
        "real_checkpoint_layer_residual_and_norm_vectors": True,
        "real_checkpoint_global_output_residual_and_norm_vectors": True,
        "pre_attention_and_post_attention_attnres_executed": True,
        "global_final_attnres_executed": True,
        "output_dimensions": len(output),
        "output_sha256": hashlib.sha256(
            json.dumps(output, separators=(",", ":"), allow_nan=False).encode()
        ).hexdigest(),
        "output_preview": output[:8],
        "attention_weights_executed": False,
        "mlp_or_moe_weights_executed": False,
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
