#!/usr/bin/env python3
"""Run one real-weight Kimi DSA main-attention query over a 2,049-token context.

The full context's K/V and DSA indexer keys are projected in bounded chunks.
Only the final query's sparse main-attention output is evaluated. This is not
a full 2,049-token decoder forward or autoregressive text generation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np

from kimi_full_model_map_codec import decode_full_model_map
from neurocore_kimi_dsa_cpu import (
    HIDDEN_SIZE,
    INDEX_HEAD_DIM,
    INDEX_HEADS,
    INDEX_TOPK,
    KV_LORA_RANK,
    NUM_HEADS,
    QK_NOPE_DIM,
    QK_ROPE_DIM,
    V_HEAD_DIM,
    KimiDSAError,
    dsa_topk_for_query,
    layer_norm,
    rms_norm,
)
from neurocore_kimi_dsa_real_layer_smoke import (
    MODEL_ID,
    REVISION,
    REQUIRED_SUFFIXES,
    fetch_verified_header,
    suffix_is_input_norm,
)
from neurocore_kimi_local_weight_runtime import LocalSparseTensorPayloadRuntime
from neurocore_kimi_sparse_range_ingest import SparseTensorRangeIngestor

LAYER_CHOICES = (
    3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47,
    51, 55, 59, 63, 67, 71, 75, 79, 83, 87, 91, 92,
)


def synthetic_hidden(token_index: int) -> list[float]:
    return [
        (float(((column * 17 + token_index * 29) % 101) - 50) / 50.0)
        for column in range(HIDDEN_SIZE)
    ]


def load_native_matrix(runtime: LocalSparseTensorPayloadRuntime, tensor_name: str) -> np.ndarray:
    """Load one exact payload via the runtime's hash-verified local reader."""
    record = runtime._record(tensor_name)
    if record.get("storage_kind", "native") != "native" or len(record.get("shape", [])) != 2:
        raise RuntimeError(f"{tensor_name}: expected rank-2 native projection")
    raw = runtime._payload_bytes(tensor_name)
    shape = tuple(record["shape"])
    dtype = record["dtype"]
    if dtype == "BF16":
        words = np.frombuffer(raw, dtype="<u2").astype(np.uint32)
        matrix = (words << 16).view(np.float32).reshape(shape)
    elif dtype == "F32":
        matrix = np.frombuffer(raw, dtype="<f4").reshape(shape)
    elif dtype == "F16":
        matrix = np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(shape)
    else:
        raise RuntimeError(f"{tensor_name}: unsupported native projection dtype {dtype}")
    if not np.isfinite(matrix).all():
        raise RuntimeError(f"{tensor_name}: projection contains non-finite values")
    return matrix


def project(matrix: np.ndarray, rows: np.ndarray, label: str) -> np.ndarray:
    if rows.ndim != 2 or rows.shape[1] != matrix.shape[1]:
        raise RuntimeError(f"{label}: projection input shape mismatch")
    result = (matrix @ rows.T).T.astype(np.float32, copy=False)
    if not np.isfinite(result).all():
        raise RuntimeError(f"{label}: projection produced non-finite values")
    return result


def reshape_query_heads(flat: np.ndarray, heads: int, width: int, label: str) -> np.ndarray:
    if flat.shape != (1, heads * width):
        raise RuntimeError(f"{label}: expected [1,{heads * width}], got {flat.shape}")
    return flat.reshape(heads, width)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", required=True, type=Path)
    parser.add_argument("--cache", type=Path, default=Path("neurocore-kimi-dsa-long-context-attention-cache"))
    parser.add_argument("--layer", type=int, default=3)
    parser.add_argument("--sequence-length", type=int, default=INDEX_TOPK + 1)
    parser.add_argument("--chunk-size", type=int, default=16)
    parser.add_argument("--max-payload-bytes", type=int, default=800_000_000)
    parser.add_argument("--token", default=os.environ.get("HF_TOKEN"))
    parser.add_argument("--output", type=Path, default=Path("dsa-long-context-attention-report.json"))
    args = parser.parse_args()

    if args.layer not in LAYER_CHOICES:
        raise ValueError("layer must be one of the 24 pinned non-KDA layer indices")
    if args.sequence_length != INDEX_TOPK + 1:
        raise ValueError(f"this smoke requires exactly {INDEX_TOPK + 1} context tokens")
    if not 1 <= args.chunk_size <= 64:
        raise ValueError("chunk size must be in 1..64")
    if args.max_payload_bytes <= 0:
        raise ValueError("payload budget must be positive")

    catalog = decode_full_model_map(args.map)
    if catalog.get("model_id") != MODEL_ID or catalog.get("revision") != REVISION:
        raise RuntimeError("tensor map is not the pinned Kimi model/revision")

    prefix = f"language_model.model.layers.{args.layer}."
    tensor_names = [prefix + suffix for suffix in REQUIRED_SUFFIXES]
    records = catalog.get("tensors")
    if not isinstance(records, dict):
        raise RuntimeError("pinned tensor map has no tensor inventory")

    payload_bytes = 0
    shards: set[str] = set()
    for name in tensor_names:
        record = records.get(name)
        if not isinstance(record, dict):
            raise RuntimeError(f"required DSA attention tensor missing: {name}")
        expected_role = "normalization" if suffix_is_input_norm(name, prefix) else "attention"
        if (record.get("name") != name or record.get("layer") != args.layer
                or record.get("dtype") != "BF16" or record.get("storage_kind") != "native"
                or record.get("role") != expected_role or record.get("expert") is not None):
            raise RuntimeError(f"{name}: pinned tensor identity/dtype/storage/role mismatch")
        payload_bytes += int(record["payload_bytes"])
        shards.add(record["shard"])
    if payload_bytes > args.max_payload_bytes:
        raise RuntimeError(f"14-tensor payload budget exceeded: {payload_bytes} > {args.max_payload_bytes}")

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

    keys: dict[str, str] = {
        "input_norm": prefix + "input_layernorm.weight",
        "q_a": prefix + "self_attn.q_a_proj.weight",
        "q_a_norm": prefix + "self_attn.q_a_layernorm.weight",
        "q_b": prefix + "self_attn.q_b_proj.weight",
        "kv_a": prefix + "self_attn.kv_a_proj_with_mqa.weight",
        "kv_a_norm": prefix + "self_attn.kv_a_layernorm.weight",
        "kv_b": prefix + "self_attn.kv_b_proj.weight",
        "gate": prefix + "self_attn.g_proj.weight",
        "o_proj": prefix + "self_attn.o_proj.weight",
        "index_q": prefix + "self_attn.indexer.wq_b.weight",
        "index_k": prefix + "self_attn.indexer.wk.weight",
        "index_weights": prefix + "self_attn.indexer.weights_proj.weight",
        "index_k_norm_weight": prefix + "self_attn.indexer.k_norm.weight",
        "index_k_norm_bias": prefix + "self_attn.indexer.k_norm.bias",
    }

    input_norm_weight = np.asarray(runtime.native_vector(keys["input_norm"]), dtype=np.float32)
    kv_a_norm = runtime.native_vector(keys["kv_a_norm"])
    index_k_norm_weight = runtime.native_vector(keys["index_k_norm_weight"])
    index_k_norm_bias = runtime.native_vector(keys["index_k_norm_bias"])

    # Load the context projections once, then apply them to bounded hidden-state chunks.
    kv_a_matrix = load_native_matrix(runtime, keys["kv_a"])
    kv_b_matrix = load_native_matrix(runtime, keys["kv_b"])
    index_k_matrix = load_native_matrix(runtime, keys["index_k"])
    index_weights_matrix = load_native_matrix(runtime, keys["index_weights"])

    index_key_chunks: list[np.ndarray] = []
    index_gate_last: np.ndarray | None = None
    key_nope_chunks: list[np.ndarray] = []
    key_pe_chunks: list[np.ndarray] = []
    value_chunks: list[np.ndarray] = []

    for start in range(0, args.sequence_length, args.chunk_size):
        end = min(start + args.chunk_size, args.sequence_length)
        hidden_rows = [synthetic_hidden(token_index) for token_index in range(start, end)]
        hidden_norm = np.asarray(
            rms_norm(hidden_rows, input_norm_weight.tolist()), dtype=np.float32
        )

        # DSA index key and per-head gate projections for each context position.
        index_k_raw = project(index_k_matrix, hidden_norm, "DSA index key")
        index_k_rows = layer_norm(
            index_k_raw.tolist(), index_k_norm_weight, index_k_norm_bias
        )
        index_key_chunks.append(np.asarray(index_k_rows, dtype=np.float32))
        gates = project(index_weights_matrix, hidden_norm, "DSA index gates")
        if end == args.sequence_length:
            index_gate_last = gates[-1].copy()

        # MLA compressed K/V latent, then per-head K_nope and V expansion.
        kv_a_rows = project(kv_a_matrix, hidden_norm, "KV-A")
        kv_latent_rows = rms_norm(
            kv_a_rows[:, :KV_LORA_RANK].tolist(), kv_a_norm
        )
        kv_expanded = project(kv_b_matrix, np.asarray(kv_latent_rows, dtype=np.float32), "KV-B")
        expected_width = NUM_HEADS * (QK_NOPE_DIM + V_HEAD_DIM)
        if kv_expanded.shape != (end - start, expected_width):
            raise RuntimeError("KV-B output shape does not match pinned head geometry")
        kv_heads = kv_expanded.reshape(end - start, NUM_HEADS, QK_NOPE_DIM + V_HEAD_DIM)
        key_nope_chunks.append(kv_heads[:, :, :QK_NOPE_DIM].copy())
        value_chunks.append(kv_heads[:, :, QK_NOPE_DIM:].copy())
        key_pe_chunks.append(kv_a_rows[:, KV_LORA_RANK:].copy())

        del hidden_rows, hidden_norm, index_k_raw, index_k_rows, gates
        del kv_a_rows, kv_latent_rows, kv_expanded, kv_heads

    del kv_a_matrix, kv_b_matrix, index_k_matrix, index_weights_matrix

    index_keys = np.concatenate(index_key_chunks, axis=0)
    key_nope = np.concatenate(key_nope_chunks, axis=0)
    key_pe = np.concatenate(key_pe_chunks, axis=0)
    values = np.concatenate(value_chunks, axis=0)
    del index_key_chunks, key_nope_chunks, key_pe_chunks, value_chunks

    if index_gate_last is None or index_keys.shape != (args.sequence_length, INDEX_HEAD_DIM):
        raise RuntimeError("full context DSA index-key cache is incomplete")
    if key_nope.shape != (args.sequence_length, NUM_HEADS, QK_NOPE_DIM):
        raise RuntimeError("full context MLA K-nope cache has invalid shape")
    if key_pe.shape != (args.sequence_length, QK_ROPE_DIM):
        raise RuntimeError("full context MLA K-position cache has invalid shape")
    if values.shape != (args.sequence_length, NUM_HEADS, V_HEAD_DIM):
        raise RuntimeError("full context MLA value cache has invalid shape")

    # Project only the final token's query through q_a, q_b and the DSA indexer.
    last_hidden = np.asarray(
        rms_norm([synthetic_hidden(args.sequence_length - 1)], input_norm_weight.tolist()),
        dtype=np.float32,
    )
    q_a_matrix = load_native_matrix(runtime, keys["q_a"])
    q_a_raw = project(q_a_matrix, last_hidden, "Q-A")
    del q_a_matrix
    q_lora = np.asarray(rms_norm(
        q_a_raw.tolist(), runtime.native_vector(keys["q_a_norm"])
    ), dtype=np.float32)
    del q_a_raw

    index_q_matrix = load_native_matrix(runtime, keys["index_q"])
    index_q_flat = project(index_q_matrix, q_lora, "DSA index query")
    del index_q_matrix
    index_queries = reshape_query_heads(index_q_flat, INDEX_HEADS, INDEX_HEAD_DIM, "DSA index query")

    index_key_lists = index_keys.tolist()
    selected = dsa_topk_for_query(
        index_queries.tolist(), index_key_lists, index_gate_last.tolist(), topk=INDEX_TOPK
    )
    if len(selected) != INDEX_TOPK or selected != sorted(selected):
        raise RuntimeError("final DSA sparse selection did not return sorted Top-2048 indices")
    if any(index < 0 or index >= args.sequence_length for index in selected):
        raise RuntimeError("final DSA selection contains an out-of-prefix key")

    q_b_matrix = load_native_matrix(runtime, keys["q_b"])
    q_flat = project(q_b_matrix, q_lora, "Q-B")
    del q_b_matrix, q_lora
    q_heads = reshape_query_heads(
        q_flat, NUM_HEADS, QK_NOPE_DIM + QK_ROPE_DIM, "main DSA query"
    )
    q_nope = q_heads[:, :QK_NOPE_DIM]
    q_pe = q_heads[:, QK_NOPE_DIM:]

    selected_array = np.asarray(selected, dtype=np.int64)
    selected_key_nope = key_nope[selected_array]
    selected_key_pe = key_pe[selected_array]
    selected_values = values[selected_array]

    scale = 1.0 / math.sqrt(QK_NOPE_DIM + QK_ROPE_DIM)
    dot_nope = np.einsum("hd,khd->hk", q_nope, selected_key_nope, optimize=True)
    dot_pe = np.einsum("hd,kd->hk", q_pe, selected_key_pe, optimize=True)
    logits = (dot_nope + dot_pe) * scale
    logits -= np.max(logits, axis=1, keepdims=True)
    probabilities = np.exp(logits)
    probabilities /= np.sum(probabilities, axis=1, keepdims=True)
    attention_heads = np.einsum("hk,khd->hd", probabilities, selected_values, optimize=True)
    if attention_heads.shape != (NUM_HEADS, V_HEAD_DIM) or not np.isfinite(attention_heads).all():
        raise RuntimeError("long-context attention head output is invalid")

    gate_matrix = load_native_matrix(runtime, keys["gate"])
    gate_logits = project(gate_matrix, last_hidden, "main DSA output gate")[0]
    del gate_matrix
    gate_values = 1.0 / (1.0 + np.exp(-np.clip(gate_logits, -80.0, 80.0)))
    gated_attention = (attention_heads.reshape(1, -1) * gate_values.reshape(1, -1)).astype(np.float32)

    o_matrix = load_native_matrix(runtime, keys["o_proj"])
    final_output = project(o_matrix, gated_attention, "main DSA output projection")[0]
    del o_matrix
    if final_output.shape != (HIDDEN_SIZE,) or not np.isfinite(final_output).all():
        raise RuntimeError("o_proj output is not a finite 7,168-dimensional vector")

    digest = hashlib.sha256(final_output.astype("<f4", copy=False).tobytes()).hexdigest()
    stats = runtime.stats()
    if stats.get("verified_payload_tensors") != len(tensor_names):
        raise RuntimeError("not all 14 DSA attention tensors were hash-verified")
    if stats.get("network_calls_by_runtime") != 0:
        raise RuntimeError("local DSA attention runtime unexpectedly used network")
    if stats.get("decoded_weights_written_to_disk") != 0:
        raise RuntimeError("decoded weights were unexpectedly written to disk")

    report: dict[str, Any] = {
        "status": "PASS_REAL_KIMI_DSA_SINGLE_QUERY_LONG_CONTEXT_ATTENTION",
        "model_id": MODEL_ID,
        "revision": REVISION,
        "layer": args.layer,
        "sequence_length": args.sequence_length,
        "query_position": args.sequence_length - 1,
        "projection_chunk_size": args.chunk_size,
        "index_topk": INDEX_TOPK,
        "index_heads": INDEX_HEADS,
        "attention_heads": NUM_HEADS,
        "verified_tensor_count": stats["verified_payload_tensors"],
        "tensor_names": tensor_names,
        "payload_bytes": payload_bytes,
        "source_shards": sorted(shards),
        "runtime_stats": stats,
        "selected_key_count": len(selected),
        "selected_key_min": min(selected),
        "selected_key_max": max(selected),
        "selected_key_sha256": hashlib.sha256(
            json.dumps(selected, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
        "output_dimensions": int(final_output.size),
        "output_sha256": digest,
        "output_preview": final_output[:8].tolist(),
        "input_kind": "deterministic_synthetic_hidden",
        "real_checkpoint_attention_weights": True,
        "full_context_kv_cache_built": True,
        "single_final_query_attention_executed": True,
        "all_context_queries_executed": False,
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
