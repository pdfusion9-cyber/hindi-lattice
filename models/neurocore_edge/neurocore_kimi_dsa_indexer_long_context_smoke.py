#!/usr/bin/env python3
"""Run the real Kimi DSA indexer on 2,049 hidden tokens and compare causal top-k paths.

This is an indexer/top-k long-context smoke, not a full DSA attention or decoder
forward. It fetches only the exact eight pinned tensor payloads needed for the
indexer and never downloads a complete Safetensors shard.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

from kimi_full_model_map_codec import decode_full_model_map
from neurocore_kimi_dsa_cpu import (
    HIDDEN_SIZE,
    INDEX_HEAD_DIM,
    INDEX_HEADS,
    INDEX_TOPK,
    KimiDSAError,
    causal_dsa_topk,
    dsa_topk_for_query,
    layer_norm,
    rms_norm,
)
from neurocore_kimi_dsa_real_layer_smoke import (
    MODEL_ID,
    REVISION,
    fetch_verified_header,
)
from neurocore_kimi_local_weight_runtime import LocalSparseTensorPayloadRuntime
from neurocore_kimi_sparse_range_ingest import SparseTensorRangeIngestor

TENSOR_ROLES = {
    "input_layernorm.weight": "normalization",
    "self_attn.q_a_proj.weight": "attention",
    "self_attn.q_a_layernorm.weight": "attention",
    "self_attn.indexer.wq_b.weight": "attention",
    "self_attn.indexer.wk.weight": "attention",
    "self_attn.indexer.weights_proj.weight": "attention",
    "self_attn.indexer.k_norm.weight": "attention",
    "self_attn.indexer.k_norm.bias": "attention",
}


def synthetic_hidden(sequence_length: int) -> list[list[float]]:
    # Reuse a small immutable scalar table to keep the 2,049 x 7,168 fixture bounded.
    levels = [float(index - 50) / 50.0 for index in range(101)]
    return [
        [levels[(column * 17 + token * 29) % 101] for column in range(HIDDEN_SIZE)]
        for token in range(sequence_length)
    ]


def reshape_index_queries(flat_rows: list[list[float]]) -> list[list[list[float]]]:
    expected_width = INDEX_HEADS * INDEX_HEAD_DIM
    result = []
    for token, row in enumerate(flat_rows):
        if len(row) != expected_width:
            raise RuntimeError(f"index query row {token} has width {len(row)}, expected {expected_width}")
        result.append([
            row[head * INDEX_HEAD_DIM:(head + 1) * INDEX_HEAD_DIM]
            for head in range(INDEX_HEADS)
        ])
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", required=True, type=Path)
    parser.add_argument("--cache", type=Path, default=Path("neurocore-kimi-dsa-long-context-cache"))
    parser.add_argument("--layer", type=int, default=3)
    parser.add_argument("--sequence-length", type=int, default=INDEX_TOPK + 1)
    parser.add_argument("--max-payload-bytes", type=int, default=200_000_000)
    parser.add_argument("--token", default=os.environ.get("HF_TOKEN"))
    parser.add_argument("--output", type=Path, default=Path("dsa-indexer-long-context-report.json"))
    args = parser.parse_args()

    if args.layer not in (3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47,
                          51, 55, 59, 63, 67, 71, 75, 79, 83, 87, 91, 92):
        raise ValueError("layer must be one of the 24 pinned non-KDA layer indices")
    if args.sequence_length != INDEX_TOPK + 1:
        raise ValueError(f"this boundary smoke requires exactly {INDEX_TOPK + 1} tokens")
    if args.max_payload_bytes <= 0:
        raise ValueError("max-payload-bytes must be positive")

    catalog = decode_full_model_map(args.map)
    if catalog.get("model_id") != MODEL_ID or catalog.get("revision") != REVISION:
        raise RuntimeError("tensor map is not the pinned Kimi model/revision")

    prefix = f"language_model.model.layers.{args.layer}."
    tensor_names = [prefix + suffix for suffix in TENSOR_ROLES]
    records = catalog.get("tensors")
    if not isinstance(records, dict):
        raise RuntimeError("pinned tensor map has no tensor inventory")

    payload_bytes = 0
    shards: set[str] = set()
    for name, suffix in zip(tensor_names, TENSOR_ROLES):
        row = records.get(name)
        if not isinstance(row, dict):
            raise RuntimeError(f"required DSA indexer tensor missing: {name}")
        if (row.get("name") != name or row.get("layer") != args.layer
                or row.get("dtype") != "BF16" or row.get("storage_kind") != "native"
                or row.get("role") != TENSOR_ROLES[suffix] or row.get("expert") is not None):
            raise RuntimeError(f"{name}: tensor identity/dtype/storage/role mismatch")
        payload_bytes += int(row["payload_bytes"])
        shards.add(row["shard"])

    if payload_bytes > args.max_payload_bytes:
        raise RuntimeError(f"indexer payload budget exceeded: {payload_bytes} > {args.max_payload_bytes}")

    root = args.cache.resolve()
    root.mkdir(parents=True, exist_ok=True)
    ingestor = SparseTensorRangeIngestor(catalog, root, token=args.token)
    manifest = {name: ingestor.fetch_tensor(name) for name in tensor_names}
    headers = {
        shard: fetch_verified_header(catalog, shard, root, args.token)
        for shard in sorted(shards)
    }
    runtime = LocalSparseTensorPayloadRuntime(
        catalog, manifest, root, headers, max_output_elements=1_000_000
    )

    hidden = synthetic_hidden(args.sequence_length)
    hidden = rms_norm(hidden, runtime.native_vector(prefix + "input_layernorm.weight"))

    q_a = runtime.native_matmul(prefix + "self_attn.q_a_proj.weight", hidden)
    q_lora = rms_norm(q_a, runtime.native_vector(prefix + "self_attn.q_a_layernorm.weight"))
    del q_a

    query_flat = runtime.native_matmul(prefix + "self_attn.indexer.wq_b.weight", q_lora)
    del q_lora
    index_queries = reshape_index_queries(query_flat)
    del query_flat

    key_raw = runtime.native_matmul(prefix + "self_attn.indexer.wk.weight", hidden)
    index_keys = layer_norm(
        key_raw,
        runtime.native_vector(prefix + "self_attn.indexer.k_norm.weight"),
        runtime.native_vector(prefix + "self_attn.indexer.k_norm.bias"),
    )
    del key_raw

    head_gates = runtime.native_matmul(prefix + "self_attn.indexer.weights_proj.weight", hidden)
    del hidden

    full_selections = causal_dsa_topk(
        index_queries, index_keys, head_gates, topk=INDEX_TOPK
    )
    last_query_selection = dsa_topk_for_query(
        index_queries[-1], index_keys, head_gates[-1], topk=INDEX_TOPK
    )

    if len(full_selections) != args.sequence_length:
        raise RuntimeError("full-prefix indexer selection count mismatch")
    if [len(row) for row in full_selections[:-1]] != list(range(1, INDEX_TOPK + 1)):
        raise RuntimeError("causal short-context selections do not grow one key per token")
    if len(full_selections[-1]) != INDEX_TOPK:
        raise RuntimeError("2,049-token query did not select exactly 2,048 keys")
    if full_selections[-1] != sorted(full_selections[-1]):
        raise RuntimeError("selected causal key indices are not in ascending order")
    if any(index < 0 or index >= args.sequence_length for index in full_selections[-1]):
        raise RuntimeError("selected key index is outside the causal prefix")
    if last_query_selection != full_selections[-1]:
        raise RuntimeError("full-prefix and incremental final-query top-k selections differ")

    selection_digest = hashlib.sha256(
        json.dumps(full_selections[-1], separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    stats = runtime.stats()
    if stats.get("verified_payload_tensors") != len(tensor_names):
        raise RuntimeError("not all eight real indexer tensors were payload-hash verified")
    if stats.get("network_calls_by_runtime") != 0:
        raise RuntimeError("local DSA indexer runtime unexpectedly used network")
    if stats.get("decoded_weights_written_to_disk") != 0:
        raise RuntimeError("decoded weights were unexpectedly written to disk")

    report: dict[str, Any] = {
        "status": "PASS_REAL_KIMI_DSA_INDEXER_2049_TOKEN_TOPK",
        "model_id": MODEL_ID,
        "revision": REVISION,
        "layer": args.layer,
        "sequence_length": args.sequence_length,
        "index_topk": INDEX_TOPK,
        "index_heads": INDEX_HEADS,
        "index_head_dim": INDEX_HEAD_DIM,
        "verified_tensor_count": stats["verified_payload_tensors"],
        "tensor_names": tensor_names,
        "payload_bytes": payload_bytes,
        "source_shards": sorted(shards),
        "runtime_stats": stats,
        "causal_prefix_counts_first_2048": [len(row) for row in full_selections[:INDEX_TOPK]],
        "final_selected_key_count": len(full_selections[-1]),
        "final_selected_key_min": min(full_selections[-1]),
        "final_selected_key_max": max(full_selections[-1]),
        "full_prefix_vs_incremental_final_selection_equal": True,
        "final_selection_sha256": selection_digest,
        "input_kind": "deterministic_synthetic_hidden",
        "real_checkpoint_indexer_weights": True,
        "full_main_attention_executed": False,
        "full_decoder_or_text_generation": False,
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
