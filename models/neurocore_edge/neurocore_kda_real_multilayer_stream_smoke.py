#!/usr/bin/env python3
"""Run independent real-checkpoint KDA streaming checks for multiple KDA layers.

Every layer receives its own exact 14 native checkpoint tensors and its own
recurrent/convolution cache. The same deterministic synthetic hidden sequence
is passed independently to each KDA layer. Results are NOT chained between
layers because intervening decoder operations are not implemented here.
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
from neurocore_kda_real_stream_smoke import (
    CONV_KERNEL_SIZE, HEAD_DIM, HIDDEN_SIZE, MODEL_ID, NUM_HEADS,
    REQUIRED_SUFFIXES, REVISION, fetch_verified_header, flatten_output,
    flatten_state, max_abs_difference, synthetic_hidden,
)
from neurocore_kimi_kda_runtime import KimiKDAProjectionRuntime
from neurocore_kimi_kda_stream import KimiKDAStateRegistry
from neurocore_kimi_local_weight_runtime import LocalSparseTensorPayloadRuntime
from neurocore_kimi_sparse_range_ingest import SparseTensorRangeIngestor


def parse_layers(raw: str) -> list[int]:
    values = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        if not part.isdigit():
            raise ValueError(f"invalid KDA layer index: {part!r}")
        value = int(part)
        if value not in values:
            values.append(value)
    if not values:
        raise ValueError("at least one KDA layer must be specified")
    return values


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", required=True, type=Path)
    parser.add_argument("--cache", default="neurocore-kimi-multilayer-cache", type=Path)
    parser.add_argument("--layers", default="1,2")
    parser.add_argument("--sequence-length", default=4, type=int)
    parser.add_argument("--chunk-size", default=2, type=int)
    parser.add_argument("--tolerance", default=5e-4, type=float)
    parser.add_argument("--max-payload-bytes", default=2_500_000_000, type=int)
    parser.add_argument("--token", default=os.environ.get("HF_TOKEN"))
    parser.add_argument("--output", default="kimi-kda-multilayer-stream-report.json", type=Path)
    args = parser.parse_args()

    layers = parse_layers(args.layers)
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
    tensors = catalog.get("tensors")
    if not isinstance(tensors, dict):
        raise RuntimeError("pinned tensor map has no tensor inventory")

    names_by_layer: dict[int, list[str]] = {}
    all_shards: set[str] = set()
    total_payload_bytes = 0
    for layer_index in layers:
        root = f"language_model.model.layers.{layer_index}.self_attn."
        names = [root + suffix for suffix in REQUIRED_SUFFIXES]
        for name in names:
            row = tensors.get(name)
            if not isinstance(row, dict):
                raise RuntimeError(f"layer {layer_index}: required KDA tensor missing: {name}")
            if (row.get("name") != name or row.get("layer") != layer_index
                    or row.get("role") != "attention"
                    or row.get("storage_kind") != "native"
                    or row.get("expert") is not None):
                raise RuntimeError(f"{name}: unexpected tensor identity/role/storage")
            total_payload_bytes += int(row["payload_bytes"])
            all_shards.add(row["shard"])
        names_by_layer[layer_index] = names

    if total_payload_bytes > args.max_payload_bytes:
        raise RuntimeError(
            f"combined KDA payload budget exceeded: {total_payload_bytes} > {args.max_payload_bytes}"
        )

    root_dir = args.cache.resolve()
    root_dir.mkdir(parents=True, exist_ok=True)
    ingestor = SparseTensorRangeIngestor(catalog, root_dir, token=args.token)
    combined_manifest: dict[str, dict[str, Any]] = {}
    for layer_index in layers:
        for name in names_by_layer[layer_index]:
            combined_manifest[name] = ingestor.fetch_tensor(name)

    headers = {
        shard: fetch_verified_header(catalog, shard, root_dir, args.token)
        for shard in sorted(all_shards)
    }
    tensor_runtime = LocalSparseTensorPayloadRuntime(
        catalog, combined_manifest, root_dir, headers,
        max_output_elements=1_000_000,
    )

    layer_runtimes = {
        index: KimiKDAProjectionRuntime.from_tensor_catalog(
            tensor_runtime, catalog, layer_index=index,
            hidden_size=HIDDEN_SIZE, num_heads=NUM_HEADS, head_dim=HEAD_DIM,
            conv_kernel_size=CONV_KERNEL_SIZE,
        )
        for index in layers
    }
    hidden = synthetic_hidden(args.sequence_length, HIDDEN_SIZE)
    registry = KimiKDAStateRegistry()
    results: dict[int, dict[str, Any]] = {}
    aggregate_pass = True

    for index in layers:
        runtime = layer_runtimes[index]
        full_result = runtime.forward(hidden)
        if full_result.get("status") != "PASS_KIMI_KDA_MAPPED_CPU_FORWARD":
            raise RuntimeError(f"layer {index}: full-sequence KDA forward did not pass")

        chunked_outputs: list[list[float]] = []
        chunk_lengths: list[int] = []
        for start in range(0, len(hidden), args.chunk_size):
            chunk = hidden[start:start + args.chunk_size]
            chunk_result = registry.forward_chunk(runtime, chunk)
            chunked_outputs.extend(chunk_result["output"])
            chunk_lengths.append(len(chunk))

        if not registry.has_state(index):
            raise RuntimeError(f"layer {index}: state registry did not retain recurrent state")
        output_error = max_abs_difference(
            flatten_output(full_result["output"]),
            flatten_output(chunked_outputs),
        )
        state_error = max_abs_difference(
            flatten_state(full_result["state"]),
            flatten_state(registry.state_for(index)),
        )
        layer_pass = output_error <= args.tolerance and state_error <= args.tolerance
        aggregate_pass = aggregate_pass and layer_pass

        results[index] = {
            "status": "PASS" if layer_pass else "FAIL",
            "sequence_length": args.sequence_length,
            "chunk_lengths": chunk_lengths,
            "output_elements_compared": len(flatten_output(full_result["output"])),
            "output_max_abs_difference": output_error,
            "state_elements_compared": len(flatten_state(full_result["state"])),
            "state_max_abs_difference": state_error,
            "full_output_sha256": hashlib.sha256(
                json.dumps(flatten_output(full_result["output"]), separators=(",", ":")).encode()
            ).hexdigest(),
            "streamed_output_sha256": hashlib.sha256(
                json.dumps(flatten_output(chunked_outputs), separators=(",", ":")).encode()
            ).hexdigest(),
            "state_registry_has_layer": registry.has_state(index),
        }

    report = {
        "status": "PASS_REAL_KIMI_MULTI_LAYER_KDA_STREAMING" if aggregate_pass
                  else "FAIL_REAL_KIMI_MULTI_LAYER_KDA_STREAMING",
        "model_id": MODEL_ID,
        "revision": REVISION,
        "layer_indices": layers,
        "layer_count": len(layers),
        "required_tensor_count": len(layers) * len(REQUIRED_SUFFIXES),
        "verified_tensor_count": len(tensor_runtime._verified_payloads),
        "payload_bytes_fetched": total_payload_bytes,
        "source_shards": sorted(all_shards),
        "layers": results,
        "state_registry_layer_indices": list(registry.layer_indices()),
        "tolerance": args.tolerance,
        "runtime_stats": tensor_runtime.stats(),
        "safety": {
            "all_layer_tensors_from_pinned_checkpoint": True,
            "all_payload_hashes_verified_before_read": True,
            "all_source_shard_headers_verified": True,
            "bounded_tensor_ranges_only": True,
            "full_shard_downloaded": False,
            "network_calls_by_inference_runtime": 0,
            "decoded_weights_written_to_disk": 0,
            "independent_per_layer_state_registry": True,
            "same_synthetic_hidden_sequence_tested_independently_per_layer": True,
            "KDA_outputs_chained_between_layers": False,
            "intervening_decoder_blocks_executed": False,
            "tokenizer_or_real_prompt_embeddings_used": False,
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
    return 0 if aggregate_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
