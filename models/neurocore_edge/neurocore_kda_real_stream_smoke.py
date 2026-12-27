#!/usr/bin/env python3
"""Compare full-sequence and chunked streaming on one real pinned Kimi KDA layer.

All 14 native KDA tensors are fetched as bounded ranges and verified locally.
The input is deterministic synthetic hidden states, not tokenizer embeddings.
This tests only one KDA layer's convolution/recurrent state handoff.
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
    REQUIRED_SUFFIXES, REVISION, fetch_verified_header, synthetic_hidden,
)
from neurocore_kimi_kda_runtime import KimiKDAProjectionRuntime
from neurocore_kimi_kda_stream import KimiKDAStateRegistry
from neurocore_kimi_local_weight_runtime import LocalSparseTensorPayloadRuntime
from neurocore_kimi_sparse_range_ingest import SparseTensorRangeIngestor


def flatten_output(rows: Sequence[Sequence[float]]) -> list[float]:
    return [float(value) for row in rows for value in row]


def flatten_state(state: Any) -> list[float]:
    values: list[float] = []
    for matrix in state.recurrent.values:
        for row in matrix:
            values.extend(float(value) for value in row)
    for cache in (state.q_conv, state.k_conv, state.v_conv):
        for row in cache:
            values.extend(float(value) for value in row)
    return values


def max_abs_difference(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right):
        raise RuntimeError(f"comparison lengths differ: {len(left)} != {len(right)}")
    return max((abs(float(a) - float(b)) for a, b in zip(left, right)), default=0.0)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", required=True, type=Path)
    parser.add_argument("--cache", default="neurocore-kimi-kda-stream-cache", type=Path)
    parser.add_argument("--layer", default=1, type=int)
    parser.add_argument("--sequence-length", default=4, type=int)
    parser.add_argument("--chunk-size", default=2, type=int)
    parser.add_argument("--tolerance", default=5e-4, type=float)
    parser.add_argument("--max-payload-bytes", default=1_200_000_000, type=int)
    parser.add_argument("--token", default=os.environ.get("HF_TOKEN"))
    parser.add_argument("--output", default="kimi-kda-stream-report.json", type=Path)
    args = parser.parse_args()

    if args.sequence_length < 2 or args.sequence_length > 8:
        raise ValueError("sequence-length must be in 2..8")
    if args.chunk_size < 1 or args.chunk_size >= args.sequence_length:
        raise ValueError("chunk-size must be in 1..sequence-length-1")
    if not math.isfinite(args.tolerance) or args.tolerance <= 0:
        raise ValueError("tolerance must be positive and finite")
    if args.max_payload_bytes < 1:
        raise ValueError("max-payload-bytes must be positive")

    catalog = decode_full_model_map(args.map)
    if catalog.get("model_id") != MODEL_ID or catalog.get("revision") != REVISION:
        raise RuntimeError("tensor map is not the pinned Kimi model/revision")

    root_key = f"language_model.model.layers.{args.layer}.self_attn."
    tensor_names = [root_key + suffix for suffix in REQUIRED_SUFFIXES]
    tensors = catalog.get("tensors")
    if not isinstance(tensors, dict):
        raise RuntimeError("pinned tensor map has no tensor inventory")

    payload_bytes = 0
    shard_names: set[str] = set()
    for name in tensor_names:
        row = tensors.get(name)
        if not isinstance(row, dict):
            raise RuntimeError(f"required KDA tensor missing: {name}")
        if (row.get("name") != name or row.get("layer") != args.layer
                or row.get("role") != "attention"
                or row.get("storage_kind") != "native"
                or row.get("expert") is not None):
            raise RuntimeError(f"{name}: unexpected tensor identity/role/storage")
        payload_bytes += int(row["payload_bytes"])
        shard_names.add(row["shard"])
    if payload_bytes > args.max_payload_bytes:
        raise RuntimeError(
            f"payload budget exceeded: {payload_bytes} > {args.max_payload_bytes}"
        )

    root = args.cache.resolve()
    root.mkdir(parents=True, exist_ok=True)
    ingestor = SparseTensorRangeIngestor(catalog, root, token=args.token)
    manifest = {name: ingestor.fetch_tensor(name) for name in tensor_names}
    headers = {
        shard: fetch_verified_header(catalog, shard, root, args.token)
        for shard in sorted(shard_names)
    }
    tensor_runtime = LocalSparseTensorPayloadRuntime(
        catalog, manifest, root, headers, max_output_elements=1_000_000
    )
    layer = KimiKDAProjectionRuntime.from_tensor_catalog(
        tensor_runtime, catalog, layer_index=args.layer,
        hidden_size=HIDDEN_SIZE, num_heads=NUM_HEADS, head_dim=HEAD_DIM,
        conv_kernel_size=CONV_KERNEL_SIZE,
    )

    hidden = synthetic_hidden(args.sequence_length, HIDDEN_SIZE)
    full = layer.forward(hidden)
    if full.get("status") != "PASS_KIMI_KDA_MAPPED_CPU_FORWARD":
        raise RuntimeError("full-sequence KDA forward did not pass")

    registry = KimiKDAStateRegistry()
    chunk_outputs: list[list[float]] = []
    chunk_lengths: list[int] = []
    last_chunk_result: dict[str, Any] | None = None
    for start in range(0, len(hidden), args.chunk_size):
        chunk = hidden[start:start + args.chunk_size]
        if not chunk:
            continue
        result = registry.forward_chunk(layer, chunk)
        chunk_lengths.append(len(chunk))
        chunk_outputs.extend(result["output"])
        last_chunk_result = result

    if last_chunk_result is None or not registry.has_state(args.layer):
        raise RuntimeError("chunked KDA streaming produced no final recurrent state")

    full_output = flatten_output(full["output"])
    streamed_output = flatten_output(chunk_outputs)
    output_error = max_abs_difference(full_output, streamed_output)
    full_state = flatten_state(full["state"])
    streamed_state = flatten_state(registry.state_for(args.layer))
    state_error = max_abs_difference(full_state, streamed_state)

    passed = output_error <= args.tolerance and state_error <= args.tolerance
    report = {
        "status": "PASS_REAL_KIMI_KDA_STREAM_CONTINUITY" if passed
                  else "FAIL_REAL_KIMI_KDA_STREAM_CONTINUITY",
        "model_id": MODEL_ID,
        "revision": REVISION,
        "layer": args.layer,
        "sequence_length": args.sequence_length,
        "chunk_size": args.chunk_size,
        "chunk_lengths": chunk_lengths,
        "input_kind": "deterministic_synthetic_hidden_not_tokenizer_embeddings",
        "required_tensor_count": len(tensor_names),
        "verified_tensor_count": len(tensor_runtime._verified_payloads),
        "payload_bytes_fetched": payload_bytes,
        "source_shards": sorted(shard_names),
        "output_elements_compared": len(full_output),
        "output_max_abs_difference": output_error,
        "state_elements_compared": len(full_state),
        "state_max_abs_difference": state_error,
        "tolerance": args.tolerance,
        "full_output_sha256": hashlib.sha256(
            json.dumps(full_output, separators=(",", ":"), allow_nan=False).encode()
        ).hexdigest(),
        "streamed_output_sha256": hashlib.sha256(
            json.dumps(streamed_output, separators=(",", ":"), allow_nan=False).encode()
        ).hexdigest(),
        "runtime_stats": tensor_runtime.stats(),
        "recurrent_state_shape": [NUM_HEADS, HEAD_DIM, HEAD_DIM],
        "safety": {
            "all_14_tensors_from_pinned_checkpoint": True,
            "all_payload_hashes_verified_before_read": True,
            "all_source_shard_headers_verified": True,
            "bounded_tensor_ranges_only": True,
            "full_shard_downloaded": False,
            "network_calls_by_inference_runtime": 0,
            "decoded_weights_written_to_disk": 0,
            "per_layer_recurrent_state_registry_used": True,
            "synthetic_hidden_input": True,
            "tokenizer_or_real_prompt_embeddings_used": False,
            "other_decoder_layers_executed": False,
            "full_transformer_generation": False,
            "full_model_training": False,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
