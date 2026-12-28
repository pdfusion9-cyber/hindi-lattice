#!/usr/bin/env python3
"""Run one real pinned Kimi gated-DSA/MLA attention layer on CPU.

Only 14 exact tensor payload ranges plus their source Safetensors headers are
fetched. Hidden input is deterministic synthetic data, not tokenizer output.
The inference runtime itself is local-only and cannot access the network.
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
from neurocore_kimi_dsa_cpu import (
    HIDDEN_SIZE,
    KimiDSAAttentionRuntime,
    NON_KDA_LAYER_INDICES,
)
from neurocore_kimi_local_weight_runtime import LocalSparseTensorPayloadRuntime
from neurocore_kimi_sparse_range_ingest import SparseTensorRangeIngestor

MODEL_ID = "moonshotai/Kimi-K3.1-Pro"
REVISION = "c51ef0766d2cef8b78c972f97710245f9866c939"

REQUIRED_SUFFIXES = (
    "input_layernorm.weight",
    "self_attn.q_a_proj.weight",
    "self_attn.q_b_proj.weight",
    "self_attn.kv_a_proj_with_mqa.weight",
    "self_attn.kv_b_proj.weight",
    "self_attn.g_proj.weight",
    "self_attn.o_proj.weight",
    "self_attn.indexer.wq_b.weight",
    "self_attn.indexer.wk.weight",
    "self_attn.indexer.weights_proj.weight",
    "self_attn.q_a_layernorm.weight",
    "self_attn.kv_a_layernorm.weight",
    "self_attn.indexer.k_norm.weight",
    "self_attn.indexer.k_norm.bias",
)


def fetch_verified_header(
    catalog: dict[str, Any], shard_name: str, root: Path, token: str | None
) -> Path:
    shard = catalog["shards"][shard_name]
    header_bytes = int(shard["data_start"])
    shard_bytes = int(shard["shard_size"])
    headers = {
        "Range": f"bytes=0-{header_bytes - 1}",
        "Accept-Encoding": "identity",
        "User-Agent": "NeuroCore-Kimi-DSA-Header/1.0",
    }
    if token:
        headers["Authorization"] = "Bearer " + token
    url = (
        f"https://huggingface.co/{MODEL_ID}/resolve/{REVISION}/{shard_name}"
    )
    response = requests.get(
        url, headers=headers, timeout=(20, 180), stream=True
    )
    try:
        if response.status_code != 206:
            raise RuntimeError(
                f"{shard_name}: header HTTP {response.status_code}; "
                "full-shard fallback forbidden"
            )
        expected_range = f"bytes 0-{header_bytes - 1}/{shard_bytes}"
        if response.headers.get("Content-Range") != expected_range:
            raise RuntimeError(f"{shard_name}: header Content-Range mismatch")
        raw = response.raw.read(header_bytes + 1)
        if len(raw) != header_bytes:
            raise RuntimeError(f"{shard_name}: header range truncated/oversized")
    finally:
        response.close()

    if hashlib.sha256(raw).hexdigest() != shard.get("header_sha256"):
        raise RuntimeError(f"{shard_name}: Safetensors header SHA-256 mismatch")

    destination = root / "headers" / (
        hashlib.sha256(shard_name.encode("utf-8")).hexdigest() + ".header"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(raw)
    return destination


def synthetic_hidden(sequence_length: int) -> list[list[float]]:
    return [
        [
            ((((index * 17 + token * 29) % 101) - 50) / 50.0)
            for index in range(HIDDEN_SIZE)
        ]
        for token in range(sequence_length)
    ]

def load_real_embedding_sequence(path: Path, sequence_length: int) -> list[list[float]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("model_id") != MODEL_ID or payload.get("revision") != REVISION:
        raise RuntimeError("embedding sequence model/revision is not pinned Kimi K3.1 Pro")
    if payload.get("source_dtype") != "BF16" or payload.get("source_tensor") != "language_model.model.embed_tokens.weight" or payload.get("hidden_size") != HIDDEN_SIZE:
        raise RuntimeError("embedding sequence source tensor/dtype/hidden width mismatch")
    vectors = payload.get("vectors")
    ids = payload.get("token_ids")
    rows = payload.get("rows")
    if (not isinstance(vectors, list) or len(vectors) != sequence_length
            or not isinstance(ids, list) or len(ids) != sequence_length
            or not isinstance(rows, list) or len(rows) != sequence_length):
        raise RuntimeError("embedding sequence length/token/hash metadata mismatch")
    for token_index, vector in enumerate(vectors):
        if (not isinstance(vector, list) or len(vector) != HIDDEN_SIZE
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
    parser.add_argument("--cache", type=Path, default=Path("neurocore-kimi-dsa-cache"))
    parser.add_argument("--layer", type=int, default=3)
    parser.add_argument("--sequence-length", type=int, default=2)
    parser.add_argument("--input-embedding-sequence-json", type=Path, default=None)
    parser.add_argument("--max-payload-bytes", type=int, default=800_000_000)
    parser.add_argument("--token", default=os.environ.get("HF_TOKEN"))
    parser.add_argument(
        "--output", type=Path, default=Path("kimi-dsa-real-layer-report.json")
    )
    args = parser.parse_args()

    if args.layer not in NON_KDA_LAYER_INDICES:
        raise ValueError(
            f"layer must be one of the 24 pinned non-KDA indices: "
            f"{list(NON_KDA_LAYER_INDICES)}"
        )
    if not 1 <= args.sequence_length <= 4:
        raise ValueError("sequence-length must be in 1..4")
    if args.max_payload_bytes < 1:
        raise ValueError("max-payload-bytes must be positive")

    catalog = decode_full_model_map(args.map)
    if catalog.get("model_id") != MODEL_ID or catalog.get("revision") != REVISION:
        raise RuntimeError("tensor map is not the pinned Kimi model/revision")

    prefix = f"language_model.model.layers.{args.layer}."
    tensor_names = [prefix + suffix for suffix in REQUIRED_SUFFIXES]
    records = catalog.get("tensors")
    if not isinstance(records, dict):
        raise RuntimeError("pinned tensor map has no tensor inventory")

    payload_bytes = 0
    source_shards: set[str] = set()
    tensor_metadata: dict[str, dict[str, Any]] = {}
    for name in tensor_names:
        record = records.get(name)
        if not isinstance(record, dict):
            raise RuntimeError(f"required DSA tensor missing from map: {name}")
        if (
            record.get("name") != name
            or record.get("layer") != args.layer
            or record.get("dtype") != "BF16"
            or record.get("storage_kind") != "native"
            or record.get("expert") is not None
        ):
            raise RuntimeError(f"{name}: unexpected DSA tensor identity/dtype/storage")
        expected_role = "normalization" if suffix_is_input_norm(name, prefix) else "attention"
        if record.get("role") != expected_role:
            raise RuntimeError(
                f"{name}: map role {record.get('role')!r} != {expected_role!r}"
            )
        payload_bytes += int(record["payload_bytes"])
        source_shards.add(record["shard"])
        tensor_metadata[name] = {
            "shape": record["shape"],
            "dtype": record["dtype"],
            "role": record["role"],
            "payload_bytes": int(record["payload_bytes"]),
            "shard": record["shard"],
        }

    if payload_bytes > args.max_payload_bytes:
        raise RuntimeError(
            f"DSA tensor payload budget exceeded: "
            f"{payload_bytes} > {args.max_payload_bytes}"
        )

    root = args.cache.resolve()
    root.mkdir(parents=True, exist_ok=True)
    ingestor = SparseTensorRangeIngestor(catalog, root, token=args.token)
    manifest: dict[str, dict[str, Any]] = {}
    for name in tensor_names:
        manifest[name] = ingestor.fetch_tensor(name)

    headers = {
        shard: fetch_verified_header(catalog, shard, root, args.token)
        for shard in sorted(source_shards)
    }
    tensor_runtime = LocalSparseTensorPayloadRuntime(
        catalog,
        manifest,
        root,
        headers,
        max_output_elements=1_000_000,
    )
    attention = KimiDSAAttentionRuntime.from_tensor_catalog(
        tensor_runtime,
        catalog,
        layer_index=args.layer,
        index_topk=2048,
    )

    hidden = (
        load_real_embedding_sequence(args.input_embedding_sequence_json, args.sequence_length)
        if args.input_embedding_sequence_json is not None
        else synthetic_hidden(args.sequence_length)
    )
    result = attention.forward(hidden, include_output=True)
    output_elements = int(result.get("output_elements", 0))
    expected_output_elements = args.sequence_length * HIDDEN_SIZE
    digest = result.get("output_sha256")

    # Compare full-sequence attention against token-by-token streaming using
    # the real checkpoint's DSA cache (positions, indexer keys, K/V payloads).
    streamed_output: list[list[float]] = []
    streamed_state = None
    for token_index, token_row in enumerate(hidden):
        step = attention.forward_chunk(
            [token_row], state=streamed_state, positions=[token_index],
        )
        if step.get("status") != "PASS_KIMI_DSA_STREAM_CHUNK":
            raise RuntimeError(f"DSA incremental token {token_index} did not PASS")
        streamed_state = step.get("state")
        step_output = step.get("output")
        if not isinstance(step_output, list) or len(step_output) != 1:
            raise RuntimeError(f"DSA incremental token {token_index} output is malformed")
        streamed_output.append(step_output[0])
    if streamed_state is None or streamed_state.positions != list(range(args.sequence_length)):
        raise RuntimeError("DSA incremental cache positions do not cover the full sequence")
    stream_max_abs_diff = max(
        abs(float(a) - float(b))
        for batch_row, stream_row in zip(result.get("output", []), streamed_output)
        for a, b in zip(batch_row, stream_row)
    )
    if stream_max_abs_diff > 5e-4:
        raise RuntimeError(
            f"DSA batched vs incremental output drift {stream_max_abs_diff} exceeds 5e-4"
        )
    stats = tensor_runtime.stats()

    if result.get("status") != "PASS_KIMI_MAPPED_DSA_MLA_CPU_ATTENTION":
        raise RuntimeError(f"unexpected DSA runtime status: {result.get('status')}")
    if output_elements != expected_output_elements:
        raise RuntimeError(
            f"DSA output size {output_elements} != {expected_output_elements}"
        )
    if not isinstance(digest, str) or len(digest) != 64:
        raise RuntimeError("DSA output SHA-256 missing or malformed")
    if stats.get("verified_payload_tensors") != len(tensor_names):
        raise RuntimeError("not all 14 DSA payloads were hash-verified")
    if stats.get("network_calls_by_runtime") != 0:
        raise RuntimeError("local DSA inference runtime unexpectedly used network")
    if stats.get("decoded_weights_written_to_disk") != 0:
        raise RuntimeError("decoded weights were unexpectedly written to disk")
    if stats.get("payload_read_bytes", 0) < payload_bytes:
        raise RuntimeError("not all mapped DSA payload bytes were read")

    report = {
        "status": "PASS_REAL_KIMI_CHECKPOINT_GATED_DSA_MLA_CPU_LAYER",
        "model_id": MODEL_ID,
        "revision": REVISION,
        "layer": args.layer,
        "sequence_length": args.sequence_length,
        "input_kind": ("verified_pinned_kimi_bf16_tokenizer_embedding_sequence" if args.input_embedding_sequence_json else "deterministic_synthetic_hidden_not_tokenizer_embeddings"),
        "input_token_ids": (json.loads(args.input_embedding_sequence_json.read_text(encoding="utf-8")).get("token_ids") if args.input_embedding_sequence_json else None),
        "real_tokenizer_embedding_input": args.input_embedding_sequence_json is not None,
        "incremental_state_reuse": True,
        "incremental_step_count": len(streamed_output),
        "incremental_cache_positions": streamed_state.positions,
        "batched_vs_incremental_max_abs_diff": stream_max_abs_diff,
        "incremental_state_equivalent_within_5e_4": stream_max_abs_diff <= 5e-4,
        "attention_family": "GATED_DSA_MLA",
        "dsa_index_topk": 2048,
        "dsa_index_heads": 32,
        "dsa_index_head_dim": 128,
        "main_attention_heads": 96,
        "main_attention_nope_dim": 128,
        "main_attention_unrotated_positional_dim": 64,
        "required_tensor_count": len(tensor_names),
        "verified_tensor_count": stats["verified_payload_tensors"],
        "tensor_metadata": tensor_metadata,
        "payload_bytes_fetched": payload_bytes,
        "source_shards": sorted(source_shards),
        "runtime_stats": stats,
        "selected_key_counts": result["selected_key_counts"],
        "selected_key_indices": result["selected_key_indices"],
        "output_elements": output_elements,
        "output_sha256": digest,
        "output_preview": result["output_preview"],
        "safety": {
            "all_14_payload_hashes_verified_before_read": True,
            "all_source_shard_headers_verified": True,
            "payload_ranges_only": True,
            "full_shard_downloaded": False,
            "network_calls_by_inference_runtime": 0,
            "decoded_weights_written_to_disk": 0,
            "synthetic_hidden_input": True,
            "tokenizer_or_real_prompt_embeddings_used": False,
            "decoder_residual_and_post_attention_norm": False,
            "mlp_or_moe_path": False,
            "autoregressive_generation": False,
            "full_transformer_generation": False,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


def suffix_is_input_norm(name: str, prefix: str) -> bool:
    return name == prefix + "input_layernorm.weight"


if __name__ == "__main__":
    raise SystemExit(main())
