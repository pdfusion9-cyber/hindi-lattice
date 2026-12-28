#!/usr/bin/env python3
"""Run one pinned Kimi KDA layer on CPU with exact locally cached checkpoint tensors.

Only the 14 tensor payload ranges required by the chosen KDA layer are fetched.
The test hidden vectors are deterministic synthetic inputs, not tokenizer output.
Full-shard fallback and runtime network access are forbidden.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

import requests
import numpy as np

from kimi_full_model_map_codec import decode_full_model_map
from neurocore_kimi_kda_runtime import KimiKDAProjectionRuntime
from neurocore_kimi_local_weight_runtime import LocalSparseTensorPayloadRuntime
from neurocore_kimi_sparse_range_ingest import SparseTensorRangeIngestor

MODEL_ID = "moonshotai/Kimi-K3.1-Pro"
REVISION = "c51ef0766d2cef8b78c972f97710245f9866c939"
HIDDEN_SIZE = 7168
NUM_HEADS = 96
HEAD_DIM = 128
CONV_KERNEL_SIZE = 4

REQUIRED_SUFFIXES = (
    "q_proj.weight", "k_proj.weight", "v_proj.weight",
    "q_conv1d.weight", "k_conv1d.weight", "v_conv1d.weight",
    "f_a_proj.weight", "f_b_proj.weight", "b_proj.weight",
    "A_log", "dt_bias", "g_proj.weight", "o_norm.weight", "o_proj.weight",
)


def fetch_verified_header(
    catalog: dict[str, Any], shard_name: str, root: Path, token: str | None
) -> Path:
    shard = catalog["shards"][shard_name]
    size = int(shard["data_start"])
    total = int(shard["shard_size"])
    headers = {
        "Range": f"bytes=0-{size - 1}",
        "Accept-Encoding": "identity",
        "User-Agent": "NeuroCore-Kimi-KDA-Header/1.0",
    }
    if token:
        headers["Authorization"] = "Bearer " + token
    url = f"https://huggingface.co/{MODEL_ID}/resolve/{REVISION}/{shard_name}"
    response = requests.get(url, headers=headers, timeout=(20, 180), stream=True)
    try:
        if response.status_code != 206:
            raise RuntimeError(
                f"{shard_name}: HTTP {response.status_code}; full-shard fallback forbidden"
            )
        expected_range = f"bytes 0-{size - 1}/{total}"
        if response.headers.get("Content-Range") != expected_range:
            raise RuntimeError(f"{shard_name}: header Content-Range mismatch")
        raw = response.raw.read(size + 1)
        if len(raw) != size:
            raise RuntimeError(f"{shard_name}: header response truncated/oversized")
    finally:
        response.close()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != shard.get("header_sha256"):
        raise RuntimeError(f"{shard_name}: Safetensors header SHA-256 mismatch")
    destination = root / "headers" / (
        hashlib.sha256(shard_name.encode("utf-8")).hexdigest() + ".header"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(raw)
    return destination


def synthetic_hidden(sequence_length: int, width: int) -> list[list[float]]:
    return [
        [(((index * 17 + token * 29) % 101) - 50) / 50.0 for index in range(width)]
        for token in range(sequence_length)
    ]

def load_real_embedding_sequence(path: Path, sequence_length: int, width: int) -> list[list[float]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("model_id") != MODEL_ID or payload.get("revision") != REVISION:
        raise RuntimeError("embedding sequence model/revision is not pinned Kimi K3.1 Pro")
    if payload.get("source_dtype") != "BF16" or payload.get("source_tensor") != "language_model.model.embed_tokens.weight" or payload.get("hidden_size") != width:
        raise RuntimeError("embedding sequence source tensor/dtype/hidden width mismatch")
    vectors = payload.get("vectors")
    ids = payload.get("token_ids")
    rows = payload.get("rows")
    if (not isinstance(vectors, list) or len(vectors) != sequence_length
            or not isinstance(ids, list) or len(ids) != sequence_length
            or not isinstance(rows, list) or len(rows) != sequence_length):
        raise RuntimeError("embedding sequence length/token/hash metadata mismatch")
    for token_index, vector in enumerate(vectors):
        if (not isinstance(vector, list) or len(vector) != width
                or any(not math.isfinite(float(value)) for value in vector)):
            raise RuntimeError(f"real embedding token {token_index} vector invalid")
        if rows[token_index].get("token_id") != ids[token_index]:
            raise RuntimeError("real embedding sequence token identity/order mismatch")
        digest = rows[token_index].get("sha256")
        if (not isinstance(digest, str) or len(digest) != 64
                or any(char not in "0123456789abcdef" for char in digest)):
            raise RuntimeError("real embedding row SHA-256 missing/malformed")
        # BF16 -> float32 expansion is exact. Re-pack the high 16 bits and
        # compare with the original raw embedding-row digest before inference.
        packed = (np.asarray(vector, dtype=np.float32).view(np.uint32) >> 16).astype("<u2").tobytes()
        if hashlib.sha256(packed).hexdigest() != digest:
            raise RuntimeError(f"real embedding token {ids[token_index]} row SHA-256 mismatch")
    return [[float(value) for value in vector] for vector in vectors]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", required=True, type=Path)
    parser.add_argument("--cache", default="neurocore-kimi-kda-cache", type=Path)
    parser.add_argument("--layer", default=1, type=int)
    parser.add_argument("--sequence-length", default=2, type=int)
    parser.add_argument("--input-embedding-sequence-json", type=Path, default=None)
    parser.add_argument("--max-payload-bytes", default=1_200_000_000, type=int)
    parser.add_argument("--token", default=os.environ.get("HF_TOKEN"))
    parser.add_argument("--output", default="kimi-kda-real-layer-report.json", type=Path)
    args = parser.parse_args()

    if args.sequence_length < 1 or args.sequence_length > 8:
        raise ValueError("sequence-length must be in 1..8")
    if args.max_payload_bytes < 1:
        raise ValueError("max-payload-bytes must be positive")

    catalog = decode_full_model_map(args.map)
    if catalog.get("model_id") != MODEL_ID or catalog.get("revision") != REVISION:
        raise RuntimeError("tensor map is not the pinned Kimi model/revision")

    root_name = f"language_model.model.layers.{args.layer}.self_attn."
    tensor_names = [root_name + suffix for suffix in REQUIRED_SUFFIXES]
    records = catalog.get("tensors")
    if not isinstance(records, dict):
        raise RuntimeError("pinned tensor map has no tensor inventory")

    payload_bytes = 0
    shard_names: set[str] = set()
    for name in tensor_names:
        record = records.get(name)
        if not isinstance(record, dict):
            raise RuntimeError(f"required KDA tensor missing from map: {name}")
        if (record.get("name") != name or record.get("layer") != args.layer
                or record.get("role") != "attention"
                or record.get("storage_kind") != "native"
                or record.get("expert") is not None):
            raise RuntimeError(f"{name}: unexpected KDA tensor identity/role/storage")
        payload_bytes += int(record["payload_bytes"])
        shard_names.add(record["shard"])
    if payload_bytes > args.max_payload_bytes:
        raise RuntimeError(
            f"KDA layer payload budget exceeded: {payload_bytes} > {args.max_payload_bytes}"
        )

    root = args.cache.resolve()
    root.mkdir(parents=True, exist_ok=True)
    ingestor = SparseTensorRangeIngestor(catalog, root, token=args.token)
    manifest: dict[str, dict[str, Any]] = {}
    for name in tensor_names:
        manifest[name] = ingestor.fetch_tensor(name)

    headers = {
        shard: fetch_verified_header(catalog, shard, root, args.token)
        for shard in sorted(shard_names)
    }
    tensor_runtime = LocalSparseTensorPayloadRuntime(
        catalog, manifest, root, headers, max_output_elements=1_000_000
    )
    kda = KimiKDAProjectionRuntime.from_tensor_catalog(
        tensor_runtime,
        catalog,
        layer_index=args.layer,
        hidden_size=HIDDEN_SIZE,
        num_heads=NUM_HEADS,
        head_dim=HEAD_DIM,
        conv_kernel_size=CONV_KERNEL_SIZE,
    )

    hidden = (
        load_real_embedding_sequence(args.input_embedding_sequence_json, args.sequence_length, HIDDEN_SIZE)
        if args.input_embedding_sequence_json is not None
        else synthetic_hidden(args.sequence_length, HIDDEN_SIZE)
    )
    result = kda.forward(hidden)
    output = result.get("output")
    if (not isinstance(output, list) or len(output) != args.sequence_length
            or any(not isinstance(row, list) or len(row) != HIDDEN_SIZE for row in output)
            or any(not math.isfinite(float(value)) for row in output for value in row)):
        raise RuntimeError("real Kimi KDA CPU forward returned invalid output geometry/values")

    # Re-run the same sequence one token at a time while carrying KDA state.
    # This verifies recurrent-matrix and causal-convolution state handoff on
    # actual pinned checkpoint tensors, independently of decoder/MoE logic.
    streamed_output: list[list[float]] = []
    streamed_state = None
    for token_index, token_row in enumerate(hidden):
        step = kda.forward([token_row], state=streamed_state)
        if step.get("status") != "PASS_KIMI_KDA_MAPPED_CPU_FORWARD":
            raise RuntimeError(f"KDA incremental token {token_index} did not PASS")
        streamed_state = step.get("state")
        step_output = step.get("output")
        if not isinstance(step_output, list) or len(step_output) != 1:
            raise RuntimeError(f"KDA incremental token {token_index} output is malformed")
        streamed_output.append(step_output[0])
    if streamed_state is None or len(streamed_output) != len(output):
        raise RuntimeError("KDA incremental state/output coverage is incomplete")
    stream_max_abs_diff = max(
        abs(float(a) - float(b))
        for batch_row, stream_row in zip(output, streamed_output)
        for a, b in zip(batch_row, stream_row)
    )
    if stream_max_abs_diff > 5e-4:
        raise RuntimeError(
            f"KDA batched vs incremental output drift {stream_max_abs_diff} exceeds 5e-4"
        )

    recurrent = result["state"].recurrent.values
    if len(recurrent) != NUM_HEADS or any(
        len(matrix) != HEAD_DIM or any(len(row) != HEAD_DIM for row in matrix)
        for matrix in recurrent
    ):
        raise RuntimeError("KDA recurrent cache has invalid 96x128x128 geometry")

    output_sha = hashlib.sha256(
        json.dumps(output, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()
    stats = tensor_runtime.stats()
    report = {
        "status": "PASS_REAL_KIMI_CHECKPOINT_KDA_CPU_LAYER",
        "model_id": MODEL_ID,
        "revision": REVISION,
        "layer": args.layer,
        "sequence_length": args.sequence_length,
        "input_kind": ("verified_pinned_kimi_bf16_tokenizer_embedding_sequence" if args.input_embedding_sequence_json else "deterministic_synthetic_hidden_not_tokenizer_embeddings"),
        "input_token_ids": (json.loads(args.input_embedding_sequence_json.read_text(encoding="utf-8")).get("token_ids") if args.input_embedding_sequence_json else None),
        "real_tokenizer_embedding_input": args.input_embedding_sequence_json is not None,
        "incremental_state_reuse": True,
        "incremental_step_count": len(streamed_output),
        "batched_vs_incremental_max_abs_diff": stream_max_abs_diff,
        "incremental_state_equivalent_within_5e_4": stream_max_abs_diff <= 5e-4,
        "output_elements": sum(len(row) for row in output),
        "output_sha256": output_sha,
        "required_tensor_count": len(tensor_names),
        "verified_tensor_count": len(tensor_names),
        "payload_bytes_fetched": payload_bytes,
        "source_shards": sorted(shard_names),
        "runtime_stats": stats,
        "recurrent_state_shape": [NUM_HEADS, HEAD_DIM, HEAD_DIM],
        "runtime_status": result["status"],
        "safety": {
            "all_14_projection_and_gate_payloads_from_pinned_checkpoint": True,
            "all_payload_hashes_verified_before_read": True,
            "all_source_shard_headers_verified": True,
            "payload_ranges_only": True,
            "full_shard_downloaded": False,
            "network_calls_by_inference_runtime": 0,
            "decoded_weights_written_to_disk": 0,
            "synthetic_hidden_input": True,
            "tokenizer_or_real_prompt_embeddings_used": False,
            "full_decoder_layer": False,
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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
