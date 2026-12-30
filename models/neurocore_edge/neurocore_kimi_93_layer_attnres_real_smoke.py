#!/usr/bin/env python3
"""Execute the complete 93-layer Kimi K3.1 decoder using eight 12-layer AttnRes blocks and final output residual.

The pinned map uses the four-layer DSA/MLA cadence at layers 3,7,...,91, with
its map-confirmed terminal DSA/MLA layer at 92; all remaining layers use KDA. Layer 0 has a dense SiTU MLP; layers 1-92 use their own checkpoint
router, selected top-16 MXFP4 experts, latent-MoE projections and shared experts.
All layer deltas are chained through eight 12-layer AttnRes blocks, with the final
block containing layers 84-92. The model-level final AttnRes and RMSNorm are applied.

The single-token embedding input is synthetic. This executes all 93 real-weight
decoder layers and final output residual/norm, not tokenizer-backed generation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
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
    load_final_residual_weights,
)
from neurocore_kimi_hidden_state_route_trace import (
    REAL_EMBEDDING_SEQUENCE_SOURCE,
    build_kimi_hidden_state_route_record,
    build_kimi_hidden_state_route_trace_payload,
)


LAYER0 = 0
LAYER1 = 1
LAYER2 = 2
BLOCK_LAYERS = tuple(range(93))
DSA_LAYERS = tuple(range(3, 92, 4)) + (92,)
KDA_LAYERS = tuple(layer for layer in BLOCK_LAYERS if layer not in DSA_LAYERS)
MOE_LAYERS = tuple(range(1, 93))
FINAL_LAYER_INDEX: int | None = None  # model-level output tensors use a null layer locator


def attention_family_for_layer(layer_index: int) -> str:
    if type(layer_index) is not int or layer_index not in BLOCK_LAYERS:
        raise ValueError("layer index must be in the configured 93-layer span")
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


def _record_contract(catalog: dict[str, Any], name: str, layer: int | None, expected: tuple) -> dict[str, Any]:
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
    parser.add_argument("--cache", type=Path, default=Path("neurocore-kimi-93-layer-attnres-cache"))
    parser.add_argument("--max-common-payload-bytes", type=int, default=150_000_000_000)
    parser.add_argument("--max-expert-payload-bytes", type=int, default=500_000_000)
    parser.add_argument("--token", default=os.environ.get("HF_TOKEN"))
    parser.add_argument(
        "--input-vector-json", type=Path, default=None,
        help="JSON with one real Kimi embedding vector (float list or {token_id,vector}); "
             "must contain exactly 7168 finite values. If omitted, synthetic test input is used.",
    )
    parser.add_argument(
        "--input-embedding-sequence-json", type=Path, default=None,
        help="ordered Kimi BF16 tokenizer embedding suffix with token_ids, rows and vectors",
    )
    parser.add_argument(
        "--incremental-real-token-sequence", action="store_true",
        help="execute the ordered embedding suffix through the real-weight 93-layer incremental driver",
    )
    parser.add_argument(
        "--output-vector-json", type=Path, default=None,
        help="Optional export of the complete final [1,7168] decoder hidden vector for LM-head projection.",
    )
    parser.add_argument(
        "--state-checkpoint-output", type=Path, default=None,
        help="Optional Safetensors directory export of complete committed 69-KDA/24-DSA incremental state.",
    )
    parser.add_argument(
        "--state-checkpoint-input", type=Path, default=None,
        help="Restore verified committed real KDA/DSA state before beginning one new token.",
    )
    parser.add_argument(
        "--inflight-checkpoint-input", type=Path, default=None,
        help="Restore an uncommitted token-step checkpoint, including exact AttnRes cursor and pending MLP delta.",
    )
    parser.add_argument(
        "--inflight-checkpoint-output", type=Path, default=None,
        help="Write the current uncommitted token-step checkpoint after a bounded layer chunk.",
    )
    parser.add_argument(
        "--max-layers-per-chunk", type=int, default=None,
        help="Execute at most this many consecutive layers; requires a committed or in-flight checkpoint.",
    )
    parser.add_argument(
        "--route-trace-output", type=Path, default=None,
        help="Export per-token routes from the actual hidden states and checkpoint router tensors; "
             "requires a verified tokenizer-backed embedding sequence.",
    )
    parser.add_argument("--output", type=Path, default=Path("kimi-93-layer-attnres-report.json"))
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

    # Model-level output tensors have a null layer locator in the pinned NCMAP inventory.
    FINAL_LAYER_INDEX = None
    final_residual_contracts = {
        "output_attn_res_norm.weight": ("normalization", [HIDDEN_SIZE], "BF16", "native"),
        "output_attn_res_proj.weight": ("residual_projection", [1, HIDDEN_SIZE], "BF16", "native"),
        "norm.weight": ("normalization", [HIDDEN_SIZE], "BF16", "native"),
    }
    for suffix, expected in final_residual_contracts.items():
        name = "language_model.model." + suffix
        if name not in records:
            raise RuntimeError(f"required final decoder tensor missing: {name}")
        expectations[name] = (FINAL_LAYER_INDEX, expected)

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
    header_cache_root = root / "verified-header-cache"

    def verified_header(shard_name: str) -> Path:
        shard = catalog["shards"][shard_name]
        header_path = (
            header_cache_root / "headers" /
            (hashlib.sha256(shard_name.encode("utf-8")).hexdigest() + ".header")
        )
        if header_path.is_file():
            raw = header_path.read_bytes()
            if (len(raw) == int(shard["data_start"])
                    and hashlib.sha256(raw).hexdigest() == shard["header_sha256"]):
                return header_path
            header_path.unlink(missing_ok=True)
        return fetch_verified_header(catalog, shard_name, header_cache_root, args.token)

    def load_common_layer(layer_index: int | None):
        layer_names = [
            name for name, (declared_layer, _) in expectations.items()
            if declared_layer == layer_index
        ]
        if not layer_names:
            raise RuntimeError(f"layer {layer_index}: common tensor plan is empty")
        layer_root = root / "common-layer-cache" / f"layer-{layer_index}"
        layer_root.mkdir(parents=True, exist_ok=True)
        layer_ingestor = SparseTensorRangeIngestor(catalog, layer_root, token=args.token)
        manifest = {name: layer_ingestor.fetch_tensor(name) for name in layer_names}
        layer_shards = sorted({
            catalog["tensors"][name]["shard"] for name in layer_names
        })
        headers = {shard: verified_header(shard) for shard in layer_shards}
        layer_runtime = LocalSparseTensorPayloadRuntime(
            catalog, manifest, layer_root, headers, max_output_elements=1_000_000,
        )
        expected_bytes = sum(
            int(catalog["tensors"][name]["payload_bytes"]) for name in layer_names
        )
        return layer_runtime, layer_root, layer_names, expected_bytes

    def accumulate_stats(total: dict[str, int], current: dict[str, int]) -> None:
        for key, value in current.items():
            total[key] = total.get(key, 0) + int(value)

    common_stats: dict[str, int] = {
        "network_calls_by_runtime": 0,
        "decoded_weights_written_to_disk": 0,
        "verified_payload_tensors": 0,
        "payload_read_bytes": 0,
        "payload_read_operations": 0,
        "verified_shards_headers": 0,
    }
    expert_stats_by_layer: dict[int, dict[str, int]] = {}
    attention_status: dict[int, str] = {}
    moe_reports: dict[int, dict[str, Any]] = {}
    incremental_expert_payload_bytes: list[int] = []
    layer_results: dict[int, dict[str, Any]] = {}
    route_trace_events: list[dict[str, Any]] = []
    active_route_token: dict[str, int] | None = None

    decoder = KimiDecoderBlockResidualRuntime(
        hidden_size=HIDDEN_SIZE, block_size=12, layer_count=93
    )
    input_vector_source = "synthetic"
    input_token_id = None
    incremental_token_ids: list[int] | None = None

    if args.max_layers_per_chunk is not None and (
        type(args.max_layers_per_chunk) is not int
        or not 1 <= args.max_layers_per_chunk <= len(BLOCK_LAYERS)
    ):
        raise RuntimeError("--max-layers-per-chunk must be in 1..93")
    if args.inflight_checkpoint_input is not None and args.state_checkpoint_input is not None:
        raise RuntimeError("choose either committed-state or in-flight checkpoint input, not both")
    inflight_resume = False
    inflight_state_bank = None
    inflight_manifest = None
    continuation_context_token_ids: list[int] | None = None
    continuation_checkpoint_sha256: str | None = None
    is_autoregressive_continuation = False
    if args.inflight_checkpoint_input is not None:
        if (args.input_embedding_sequence_json is not None or args.incremental_real_token_sequence
                or args.input_vector_json is None):
            raise RuntimeError("in-flight resume requires exactly one --input-vector-json and no input sequence")
        if args.max_layers_per_chunk is None:
            raise RuntimeError("in-flight resume requires --max-layers-per-chunk")
        raw_input = json.loads(args.input_vector_json.read_text(encoding="utf-8"))
        if not isinstance(raw_input, dict) or not isinstance(raw_input.get("vector"), list):
            raise RuntimeError("in-flight resume vector JSON must be {token_id, vector}")
        input_token_id = raw_input.get("token_id")
        raw_vector = raw_input["vector"]
        if type(input_token_id) is not int or not 0 <= input_token_id < 163840:
            raise RuntimeError("in-flight resume token ID is invalid")
        if len(raw_vector) != HIDDEN_SIZE or any(
            isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(float(value)) for value in raw_vector
        ):
            raise RuntimeError("in-flight resume vector must be exactly 7168 finite values")
        from neurocore_kimi_inflight_checkpoint import load_inflight_checkpoint
        inflight_manifest_path = args.inflight_checkpoint_input / "manifest.json"
        if not inflight_manifest_path.is_file():
            raise RuntimeError("in-flight checkpoint manifest is missing")
        inflight_manifest = json.loads(inflight_manifest_path.read_text(encoding="utf-8"))
        continuation_context_token_ids = inflight_manifest.get("token_history")
        if not isinstance(continuation_context_token_ids, list):
            raise RuntimeError("in-flight checkpoint committed token history is invalid")
        continuation_checkpoint_sha256 = inflight_manifest.get("tensor_sha256")
        is_autoregressive_continuation = bool(continuation_context_token_ids)
        inflight_state_bank = load_inflight_checkpoint(args.inflight_checkpoint_input)
        pending_token = getattr(inflight_state_bank, "_pending", None)
        residual_state = getattr(inflight_state_bank, "_decoder_residual_state", None)
        if (pending_token is None or pending_token.token_id != input_token_id
                or residual_state is None
                or not 0 < residual_state.next_layer_index < len(BLOCK_LAYERS)):
            raise RuntimeError("in-flight checkpoint token or layer cursor does not match resume input")
        initial_embeddings = [list(map(float, raw_vector))]
        input_vector_source = "pinned_kimi_greedy_next_token_embedding_json"
        incremental_token_ids = [input_token_id]
        inflight_resume = True
        resume_manifest = None
    elif args.state_checkpoint_input is not None:
        if args.input_embedding_sequence_json is not None or args.incremental_real_token_sequence:
            raise RuntimeError("checkpoint resume accepts exactly one next-token vector, not an input sequence")
        checkpoint_dir = args.state_checkpoint_input
        manifest_path = checkpoint_dir / "manifest.json"
        tensor_path = checkpoint_dir / "attention_state.safetensors"
        if not manifest_path.is_file() or not tensor_path.is_file():
            raise RuntimeError("checkpoint resume requires manifest.json and attention_state.safetensors")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        committed_count = manifest.get("committed_tokens")
        continuation_context_token_ids = manifest.get("token_history")
        if (manifest.get("model_id") != MODEL_ID or manifest.get("revision") != REVISION
                or manifest.get("dtype") != "float32"
                or manifest.get("tensor_file") != "attention_state.safetensors"
                or not isinstance(committed_count, str) or not committed_count.isdigit()
                or int(committed_count) < 1
                or not isinstance(continuation_context_token_ids, list)
                or len(continuation_context_token_ids) != int(committed_count)
                or len(manifest.get("kda_layers", [])) != 69
                or len(manifest.get("dsa_layers", [])) != 24):
            raise RuntimeError("checkpoint manifest does not match pinned non-empty 69-KDA/24-DSA state")
        continuation_checkpoint_sha256 = manifest.get("tensor_sha256")
        is_autoregressive_continuation = bool(continuation_context_token_ids)
        actual_hash = hashlib.sha256(tensor_path.read_bytes()).hexdigest()
        if actual_hash != manifest.get("tensor_sha256"):
            raise RuntimeError("checkpoint Safetensors SHA-256 mismatch")
        if args.input_vector_json is None:
            raise RuntimeError("checkpoint resume requires --input-vector-json for exactly one new token")
        raw_input = json.loads(args.input_vector_json.read_text(encoding="utf-8"))
        if not isinstance(raw_input, dict) or not isinstance(raw_input.get("vector"), list):
            raise RuntimeError("checkpoint resume vector JSON must be {token_id, vector}")
        input_token_id = raw_input.get("token_id")
        raw_vector = raw_input["vector"]
        if type(input_token_id) is not int or not 0 <= input_token_id < 163840:
            raise RuntimeError("checkpoint resume token ID is invalid")
        if len(raw_vector) != HIDDEN_SIZE or any(
            isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(float(value)) for value in raw_vector
        ):
            raise RuntimeError("checkpoint resume vector must be exactly 7168 finite values")
        initial_embeddings = [list(map(float, raw_vector))]
        input_vector_source = "pinned_kimi_greedy_next_token_embedding_json"
        incremental_token_ids = [input_token_id]
        resume_manifest = manifest
    else:
        resume_manifest = None

    if args.input_embedding_sequence_json is not None:
        sequence_payload = json.loads(
            args.input_embedding_sequence_json.read_text(encoding="utf-8")
        )
        if (sequence_payload.get("model_id") != MODEL_ID
                or sequence_payload.get("revision") != REVISION
                or sequence_payload.get("source_tensor") != "language_model.model.embed_tokens.weight"
                or sequence_payload.get("source_dtype") != "BF16"
                or sequence_payload.get("hidden_size") != HIDDEN_SIZE):
            raise RuntimeError("input embedding sequence is not from the pinned Kimi BF16 embedding tensor")
        incremental_token_ids = sequence_payload.get("token_ids")
        sequence_vectors = sequence_payload.get("vectors")
        sequence_rows = sequence_payload.get("rows")
        if (not isinstance(incremental_token_ids, list)
                or not isinstance(sequence_vectors, list)
                or not isinstance(sequence_rows, list)
                or len(incremental_token_ids) < 1
                or len(incremental_token_ids) != len(sequence_vectors)
                or len(incremental_token_ids) != len(sequence_rows)):
            raise RuntimeError("real tokenizer embedding sequence token/vector/row counts mismatch")
        initial_embeddings = []
        for token_index, (token_id, vector, row) in enumerate(
            zip(incremental_token_ids, sequence_vectors, sequence_rows)
        ):
            if (type(token_id) is not int or not 0 <= token_id < 163840
                    or not isinstance(row, dict) or row.get("token_id") != token_id):
                raise RuntimeError(f"embedding sequence token identity invalid at index {token_index}")
            if (not isinstance(vector, list) or len(vector) != HIDDEN_SIZE
                    or any(isinstance(value, bool) or not isinstance(value, (int, float))
                           or not math.isfinite(float(value)) for value in vector)):
                raise RuntimeError(f"embedding sequence vector invalid at index {token_index}")
            digest = row.get("sha256")
            if (not isinstance(digest, str) or len(digest) != 64
                    or any(char not in "0123456789abcdef" for char in digest)):
                raise RuntimeError(f"embedding row SHA-256 malformed at index {token_index}")
            packed = (np.asarray(vector, dtype=np.float32).view(np.uint32) >> 16).astype("<u2").tobytes()
            if hashlib.sha256(packed).hexdigest() != digest:
                raise RuntimeError(f"embedding row SHA-256 mismatch at index {token_index}")
            initial_embeddings.append([float(value) for value in vector])
        input_vector_source = "pinned_kimi_bf16_tokenizer_embedding_sequence_json"
        input_token_id = incremental_token_ids[-1]
    elif args.input_vector_json is None and not inflight_resume and args.state_checkpoint_input is None:
        initial_embeddings = synthetic_hidden(1, HIDDEN_SIZE)
    elif not inflight_resume and args.state_checkpoint_input is None:
        raw_input = json.loads(args.input_vector_json.read_text(encoding="utf-8"))
        if isinstance(raw_input, dict):
            input_token_id = raw_input.get("token_id")
            raw_vector = raw_input.get("vector")
        else:
            raw_vector = raw_input
        if not isinstance(raw_vector, list) or len(raw_vector) != HIDDEN_SIZE:
            raise RuntimeError(
                f"real embedding input must be a JSON list of exactly {HIDDEN_SIZE} values"
            )
        if any(isinstance(value, bool) or not isinstance(value, (int, float))
               or not math.isfinite(float(value)) for value in raw_vector):
            raise RuntimeError("real embedding input vector must contain finite numbers only")
        if input_token_id is not None and (
            isinstance(input_token_id, bool) or not isinstance(input_token_id, int)
            or not 0 <= input_token_id < 163840
        ):
            raise RuntimeError("input token_id must be a valid pinned Kimi vocabulary ID")
        initial_embeddings = [list(map(float, raw_vector))]
        input_vector_source = "pinned_kimi_embedding_vector_json"

    if args.incremental_real_token_sequence and incremental_token_ids is None:
        raise RuntimeError("--incremental-real-token-sequence requires --input-embedding-sequence-json")
    if (incremental_token_ids is not None
            and not args.incremental_real_token_sequence
            and not inflight_resume
            and args.state_checkpoint_input is None):
        raise RuntimeError("embedding sequence JSON requires --incremental-real-token-sequence")
    if args.route_trace_output is not None and (
        not incremental_token_ids
        or not (
            (args.incremental_real_token_sequence
             and input_vector_source == REAL_EMBEDDING_SEQUENCE_SOURCE)
            or ((resume_manifest is not None or inflight_resume)
                and input_vector_source == "pinned_kimi_greedy_next_token_embedding_json")
        )
    ):
        raise RuntimeError(
            "--route-trace-output requires a verified pinned Kimi tokenizer-backed token embedding"
        )
    if args.max_layers_per_chunk is not None and not (
        args.state_checkpoint_input is not None
        or inflight_resume
        or (args.incremental_real_token_sequence and args.input_embedding_sequence_json is not None)
    ):
        raise RuntimeError(
            "--max-layers-per-chunk requires a committed/in-flight checkpoint or a tokenizer-backed new token"
        )
    if args.inflight_checkpoint_output is not None and args.max_layers_per_chunk is None:
        raise RuntimeError("--inflight-checkpoint-output requires --max-layers-per-chunk")
    state = KimiDecoderResidualState.from_embeddings(
        initial_embeddings, HIDDEN_SIZE
    )

    def attention_for(layer_index: int, layer_runtime: LocalSparseTensorPayloadRuntime):
        if layer_index in DSA_LAYERS:
            attention_runtime = KimiDSAAttentionRuntime.from_tensor_catalog(
                layer_runtime, catalog, layer_index=layer_index,
            )
        else:
            attention_runtime = KimiKDAProjectionRuntime.from_tensor_catalog(
                layer_runtime, catalog, layer_index=layer_index,
                hidden_size=HIDDEN_SIZE, num_heads=NUM_HEADS,
                head_dim=HEAD_DIM, conv_kernel_size=CONV_KERNEL_SIZE,
            )

        def run_attention(hidden_rows: list[list[float]]) -> list[list[float]]:
            if layer_index in DSA_LAYERS:
                result = attention_runtime.forward(
                    hidden_rows, include_output=True, input_is_normalized=True,
                )
                expected_status = "PASS_KIMI_MAPPED_DSA_MLA_CPU_ATTENTION"
            else:
                result = attention_runtime.forward(hidden_rows)
                expected_status = "PASS_KIMI_KDA_MAPPED_CPU_FORWARD"
            if result.get("status") != expected_status:
                raise RuntimeError(
                    f"layer {layer_index}: {attention_family_for_layer(layer_index)} attention failed"
                )
            output = result.get("output")
            if not isinstance(output, list) or len(output) != len(hidden_rows):
                raise RuntimeError(
                    f"layer {layer_index}: attention output missing or malformed"
                )
            attention_status[layer_index] = result["status"]
            return output
        return run_attention

    def make_moe_backend(
        layer_index: int, layer_runtime: LocalSparseTensorPayloadRuntime
    ):
        layer_prefix = f"language_model.model.layers.{layer_index}."
        report: dict[str, Any] = {}
        moe_reports[layer_index] = report

        def run_moe(hidden_rows: list[list[float]]) -> list[list[float]]:
            if len(hidden_rows) != 1 or len(hidden_rows[0]) != HIDDEN_SIZE:
                raise RuntimeError("MoE smoke requires one [1,7168] token")
            hidden = hidden_rows[0]
            gate_logits = layer_runtime.native_matmul(
                layer_prefix + "block_sparse_moe.gate.weight", [hidden]
            )[0]
            correction_bias = layer_runtime.native_vector(
                layer_prefix + "block_sparse_moe.gate.e_score_correction_bias"
            )
            selected, route_weights = route_topk(gate_logits, correction_bias)
            if args.route_trace_output is not None and active_route_token is not None:
                route_event = build_kimi_hidden_state_route_record(
                    layer_index, hidden, gate_logits, correction_bias,
                )
                if route_event["native_selected_expert_ids"] != selected:
                    raise RuntimeError(
                        f"layer {layer_index}: trace route differs from executed native top-16"
                    )
                if any(
                    not math.isclose(float(actual), float(recorded),
                                     rel_tol=1e-12, abs_tol=1e-12)
                    for actual, recorded in zip(
                        route_weights, route_event["native_top16_route_weights"]
                    )
                ):
                    raise RuntimeError(
                        f"layer {layer_index}: trace mixing weights differ from executed native top-16"
                    )
                route_trace_events.append({
                    **route_event,
                    "token_index": active_route_token["token_index"],
                    "token_id": active_route_token["token_id"],
                })

            latent = layer_runtime.native_matvec(
                layer_prefix + "block_sparse_moe.routed_expert_down_proj.weight", hidden
            )
            latent_norm_weight = layer_runtime.native_vector(
                layer_prefix + "block_sparse_moe.routed_expert_norm.weight"
            )
            shared_gate = layer_runtime.native_matvec(
                layer_prefix + "block_sparse_moe.shared_experts.gate_proj.weight", hidden
            )
            shared_up = layer_runtime.native_matvec(
                layer_prefix + "block_sparse_moe.shared_experts.up_proj.weight", hidden
            )
            shared_activated = situ_glu(
                [shared_gate], [shared_up], beta=SITU_BETA,
                linear_beta=SITU_LINEAR_BETA,
            )[0]
            shared_output = layer_runtime.native_matvec(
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
            incremental_expert_payload_bytes.append(expert_payload)
            if expert_payload > args.max_expert_payload_bytes:
                raise RuntimeError(
                    f"layer {layer_index}: selected expert payload {expert_payload} exceeds cap"
                )

            expert_root = root / f"selected-experts-layer-{layer_index}"
            expert_ingestor = SparseTensorRangeIngestor(
                catalog, expert_root, token=args.token
            )
            expert_manifest = {
                name: expert_ingestor.fetch_tensor(name) for name in expert_names
            }
            expert_headers = {
                shard: verified_header(shard) for shard in sorted(expert_shards)
            }
            expert_runtime = LocalSparseTensorPayloadRuntime(
                catalog, expert_manifest, expert_root, expert_headers,
                max_output_elements=1_000_000,
            )

            routed_latent = [0.0] * MOE_LATENT_SIZE
            expert_output_hashes: dict[str, str] = {}
            for expert_id, mixing_weight in zip(selected, route_weights):
                expert_prefix = f"{layer_prefix}block_sparse_moe.experts.{expert_id}."
                gate = expert_runtime.matvec(expert_prefix + "w1.weight_packed", latent)
                up = expert_runtime.matvec(expert_prefix + "w3.weight_packed", latent)
                activated = situ_glu(
                    [gate], [up], beta=SITU_BETA, linear_beta=SITU_LINEAR_BETA,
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
                    json.dumps(
                        expert_output, separators=(",", ":"), allow_nan=False
                    ).encode()
                ).hexdigest()
                del gate, up, activated, expert_output

            routed_latent = rms_norm_vector(routed_latent, latent_norm_weight, eps=1e-5)
            routed_hidden = layer_runtime.native_matvec(
                layer_prefix + "block_sparse_moe.routed_expert_up_proj.weight",
                routed_latent,
            )
            if len(routed_hidden) != HIDDEN_SIZE or len(shared_output) != HIDDEN_SIZE:
                raise RuntimeError(f"layer {layer_index}: invalid shared/routed output width")
            combined = [a + b for a, b in zip(routed_hidden, shared_output)]
            if any(not math.isfinite(value) for value in combined):
                raise RuntimeError(f"layer {layer_index}: non-finite MoE output")

            expert_stats = expert_runtime.stats()
            if expert_stats["verified_payload_tensors"] != len(expert_names):
                raise RuntimeError(
                    f"layer {layer_index}: selected expert tensor hash count mismatch"
                )
            if expert_stats["payload_read_bytes"] < expert_payload:
                raise RuntimeError(
                    f"layer {layer_index}: selected expert payload readback incomplete"
                )
            if expert_stats["network_calls_by_runtime"] != 0:
                raise RuntimeError(
                    f"layer {layer_index}: expert runtime unexpectedly used network"
                )
            if expert_stats["decoded_weights_written_to_disk"] != 0:
                raise RuntimeError(
                    f"layer {layer_index}: decoded expert weights written to disk"
                )
            expert_stats_by_layer[layer_index] = expert_stats
            shutil.rmtree(expert_root)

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


    if args.incremental_real_token_sequence or resume_manifest is not None or inflight_resume:
        from neurocore_kimi_incremental_decoder import KimiIncrementalDecoder
        from neurocore_kimi_incremental_state import KimiIncrementalStateBank

        if len(incremental_token_ids or []) > 2:
            raise RuntimeError("initial real-weight incremental smoke is intentionally capped at two tokens")

        active_layer: dict[str, Any] = {}

        def release_active_layer() -> None:
            entry = active_layer.pop("entry", None)
            if entry is None:
                return
            runtime = entry["runtime"]
            stats = runtime.stats()
            if stats["verified_payload_tensors"] != len(entry["names"]):
                raise RuntimeError(
                    f"layer {entry['layer']}: common tensor SHA count mismatch"
                )
            if stats["payload_read_bytes"] < entry["expected_bytes"]:
                raise RuntimeError(
                    f"layer {entry['layer']}: common tensor payload readback incomplete"
                )
            if stats["network_calls_by_runtime"] != 0:
                raise RuntimeError(
                    f"layer {entry['layer']}: local execution unexpectedly made network calls"
                )
            if stats["decoded_weights_written_to_disk"] != 0:
                raise RuntimeError(
                    f"layer {entry['layer']}: decoded common weights were written to disk"
                )
            accumulate_stats(common_stats, stats)
            shutil.rmtree(entry["cache_root"], ignore_errors=True)
            del runtime

        def real_layer_context_provider(layer_index: int) -> dict[str, Any]:
            release_active_layer()
            layer_runtime, layer_root, layer_names, layer_expected = load_common_layer(layer_index)
            residual_weights = load_layer_residual_weights(
                layer_runtime, catalog, layer_index=layer_index
            )
            if layer_index in DSA_LAYERS:
                attention_runtime = KimiDSAAttentionRuntime.from_tensor_catalog(
                    layer_runtime, catalog, layer_index=layer_index,
                )
            else:
                attention_runtime = KimiKDAProjectionRuntime.from_tensor_catalog(
                    layer_runtime, catalog, layer_index=layer_index,
                    hidden_size=HIDDEN_SIZE, num_heads=NUM_HEADS,
                    head_dim=HEAD_DIM, conv_kernel_size=CONV_KERNEL_SIZE,
                )

            if layer_index == 0:
                layer_prefix = f"language_model.model.layers.{layer_index}."
                def mlp_or_moe(hidden_rows: list[list[float]]) -> list[list[float]]:
                    gate = layer_runtime.native_matmul(
                        layer_prefix + "mlp.gate_proj.weight", hidden_rows
                    )
                    up = layer_runtime.native_matmul(
                        layer_prefix + "mlp.up_proj.weight", hidden_rows
                    )
                    activated = situ_glu(
                        gate, up, beta=SITU_BETA, linear_beta=SITU_LINEAR_BETA
                    )
                    del gate, up
                    output = layer_runtime.native_matmul(
                        layer_prefix + "mlp.down_proj.weight", activated
                    )
                    del activated
                    return output
            else:
                mlp_or_moe = make_moe_backend(layer_index, layer_runtime)

            active_layer["entry"] = {
                "layer": layer_index,
                "runtime": layer_runtime,
                "cache_root": layer_root,
                "names": layer_names,
                "expected_bytes": layer_expected,
            }
            return {
                "residual_weights": residual_weights,
                "attention_runtime": attention_runtime,
                "mlp_or_moe": mlp_or_moe,
            }

        final_runtime, final_root, final_names, final_expected = load_common_layer(
            FINAL_LAYER_INDEX
        )
        final_weights = load_final_residual_weights(final_runtime, catalog)
        final_stats = final_runtime.stats()
        if final_stats["verified_payload_tensors"] != len(final_names):
            raise RuntimeError("final output residual tensor hash count mismatch")
        if final_stats["payload_read_bytes"] < final_expected:
            raise RuntimeError("final output residual payload readback incomplete")
        if final_stats["network_calls_by_runtime"] != 0:
            raise RuntimeError("final output inference runtime unexpectedly used network")
        if final_stats["decoded_weights_written_to_disk"] != 0:
            raise RuntimeError("decoded final output weights were written to disk")
        accumulate_stats(common_stats, final_stats)
        shutil.rmtree(final_root, ignore_errors=True)
        del final_runtime, final_stats

        state_bank = KimiIncrementalStateBank()
        resume_residual_state = None
        resume_mlp_delta = None
        resume_route_events = []
        if inflight_resume:
            state_bank = inflight_state_bank
            resume_residual_state = getattr(state_bank, "_decoder_residual_state", None)
            resume_mlp_delta = getattr(state_bank, "_pending_mlp_delta", None)
            resume_route_events = getattr(state_bank, "_route_trace_events", [])
            pending_token = getattr(state_bank, "_pending", None)
            if (pending_token is None
                    or pending_token.token_id != incremental_token_ids[0]
                    or resume_residual_state is None
                    or resume_mlp_delta is None):
                raise RuntimeError("restored in-flight token transaction is incomplete")
            route_trace_events.extend(resume_route_events)
        elif resume_manifest is not None:
            state_bank = KimiIncrementalStateBank.load(args.state_checkpoint_input)
            restored_coverage = state_bank.coverage()
            if (restored_coverage.get("committed_tokens") != len(continuation_context_token_ids or [])
                    or restored_coverage.get("kda_layer_count") != 69
                    or restored_coverage.get("dsa_layer_count") != 24
                    or restored_coverage.get("complete_attention_state") is not True):
                raise RuntimeError("restored KDA/DSA checkpoint did not recover its complete committed context")
        incremental_decoder = KimiIncrementalDecoder(
            real_layer_context_provider, final_weights,
            hidden_size=HIDDEN_SIZE, layer_count=93, block_size=12,
            state_bank=state_bank,
        )
        token_reports: list[dict[str, Any]] = []
        decoder_vectors: list[list[float]] = []
        chunk_result: dict[str, Any] | None = None
        chunk_executed_layers: list[int] = []
        chunk_execution = args.max_layers_per_chunk is not None
        if chunk_execution:
            token_id = incremental_token_ids[0]
            embedding_vector = initial_embeddings[0]
            if inflight_resume:
                state = resume_residual_state
                pending_delta = resume_mlp_delta
                start_layer = state.next_layer_index
            else:
                if resume_manifest is not None:
                    state_bank = KimiIncrementalStateBank.load(args.state_checkpoint_input)
                    incremental_decoder.state_bank = state_bank
                elif not args.incremental_real_token_sequence:
                    raise RuntimeError("a fresh bounded chunk requires a verified tokenizer embedding sequence")
                state_bank.begin_token(token_id)
                state = KimiDecoderResidualState.from_embeddings(
                    [embedding_vector], HIDDEN_SIZE,
                )
                pending_delta = None
                start_layer = 0
            stop_layer = min(
                len(BLOCK_LAYERS) - 1,
                start_layer + args.max_layers_per_chunk - 1,
            )
            if args.route_trace_output is not None:
                active_route_token = {"token_index": 0, "token_id": token_id}
            try:
                chunk_result = incremental_decoder.resume_step(
                    token_id, embedding_vector,
                    start_layer=start_layer, stop_layer=stop_layer,
                    state=state, pending_mlp_delta=pending_delta,
                    finalize=(stop_layer == len(BLOCK_LAYERS) - 1),
                )
            finally:
                active_route_token = None
            if chunk_result.get("status") != "PASS_KIMI_INCREMENTAL_LAYER_CHUNK":
                raise RuntimeError("bounded real-weight decoder chunk did not return PASS")
            chunk_executed_layers = chunk_result.get("executed_layer_indices", [])
            if chunk_executed_layers != list(range(start_layer, stop_layer + 1)):
                raise RuntimeError("bounded real-weight decoder chunk layer coverage mismatch")
            release_active_layer()
            if not chunk_result.get("token_committed"):
                if args.inflight_checkpoint_output is None:
                    raise RuntimeError("non-final layer chunk requires --inflight-checkpoint-output")
                from neurocore_kimi_inflight_checkpoint import save_inflight_checkpoint
                inflight_save_report = save_inflight_checkpoint(
                    state_bank, args.inflight_checkpoint_output,
                    decoder_residual_state=chunk_result["decoder_residual_state"],
                    pending_mlp_delta=chunk_result["pending_mlp_delta"],
                    route_trace_events=route_trace_events,
                )
                if (inflight_save_report.get("status") != "PASS_KIMI_INFLIGHT_CHECKPOINT"
                        or inflight_save_report.get("next_layer_index") != stop_layer + 1):
                    raise RuntimeError("real-weight in-flight checkpoint save did not verify cursor")
                partial_report = {
                    "status": "IN_PROGRESS_REAL_KIMI_93_LAYER_INFLIGHT_CHUNK",
                    "model_id": MODEL_ID,
                    "revision": REVISION,
                    "token_id": token_id,
                    "committed_context_token_ids": list(state_bank.token_history),
                    "start_layer": start_layer,
                    "stop_layer": stop_layer,
                    "next_layer_index": stop_layer + 1,
                    "executed_layer_indices": chunk_executed_layers,
                    "executed_layer_count": len(chunk_executed_layers),
                    "pending_token_committed": False,
                    "attention_state_coverage": state_bank.coverage(),
                    "route_event_count": len(route_trace_events),
                    "inflight_checkpoint": inflight_save_report,
                    "inflight_checkpoint_output": str(args.inflight_checkpoint_output),
                    "real_checkpoint_weights_used": True,
                    "weights_compressed_or_modified": False,
                    "training_or_weight_transfer_performed": False,
                }
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(
                    json.dumps(partial_report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8",
                )
                print(json.dumps(partial_report, ensure_ascii=False, indent=2, allow_nan=False))
                return 0
            vector = chunk_result.get("decoder_vector")
            if not isinstance(vector, list) or len(vector) != HIDDEN_SIZE:
                raise RuntimeError("final resumed real decoder vector shape mismatch")
            decoder_vectors.append(vector)
            token_reports.append({
                "token_id": token_id,
                "position": chunk_result["position"],
                "executed_layer_count": len(BLOCK_LAYERS),
                "attnres_block_count": len(state.block_residual),
                "attention_state_coverage": chunk_result["attention_state_coverage"],
                "decoder_vector_sha256": hashlib.sha256(
                    json.dumps(vector, separators=(",", ":"), allow_nan=False).encode("utf-8")
                ).hexdigest(),
            })
        else:
            for token_index, (token_id, embedding_vector) in enumerate(zip(
                incremental_token_ids or [], initial_embeddings
            )):
                if args.route_trace_output is not None:
                    active_route_token = {"token_index": token_index, "token_id": token_id}
                try:
                    result = incremental_decoder.step(token_id, embedding_vector)
                finally:
                    active_route_token = None
                if result.get("status") != "PASS_KIMI_INCREMENTAL_93_LAYER_TOKEN_STEP":
                    raise RuntimeError(f"token {token_id}: incremental 93-layer driver status is not PASS")
                if result.get("executed_layer_indices") != list(BLOCK_LAYERS):
                    raise RuntimeError(f"token {token_id}: not all 93 pinned layers executed")
                vector = result.get("decoder_vector")
                if not isinstance(vector, list) or len(vector) != HIDDEN_SIZE:
                    raise RuntimeError(f"token {token_id}: final decoder vector shape mismatch")
                decoder_vectors.append(vector)
                token_reports.append({
                    "token_id": token_id,
                    "position": result["position"],
                    "executed_layer_count": result["executed_layer_count"],
                    "attnres_block_count": result["attnres_block_count"],
                    "attention_state_coverage": result["attention_state_coverage"],
                    "decoder_vector_sha256": hashlib.sha256(
                        json.dumps(vector, separators=(",", ":"), allow_nan=False).encode("utf-8")
                    ).hexdigest(),
                })
            release_active_layer()

        route_trace_metadata = None
        if args.route_trace_output is not None:
            route_trace_payload = build_kimi_hidden_state_route_trace_payload(
                route_trace_events,
                incremental_token_ids or [],
                input_vector_source=input_vector_source,
            )
            trace_bytes = (
                json.dumps(
                    route_trace_payload, ensure_ascii=False, indent=2, allow_nan=False
                ) + "\n"
            ).encode("utf-8")
            args.route_trace_output.parent.mkdir(parents=True, exist_ok=True)
            args.route_trace_output.write_bytes(trace_bytes)
            route_trace_metadata = {
                "status": route_trace_payload["status"],
                "routing_origin": route_trace_payload["routing_origin"],
                "input_token_count": route_trace_payload["input_token_count"],
                "route_event_count": route_trace_payload["route_event_count"],
                "expected_route_event_count": route_trace_payload["expected_route_event_count"],
                "moe_layer_count": route_trace_payload["moe_layer_count"],
                "native_kimi_top_k": route_trace_payload["native_kimi_top_k"],
                "neurocore_top_k": route_trace_payload["neurocore_top_k"],
                "top2_is_truncated_native_top16": route_trace_payload["top2_is_truncated_native_top16"],
                "raw_prompt_or_raw_gate_logits_retained": route_trace_payload["raw_prompt_or_raw_gate_logits_retained"],
                "all_92_moe_layers_present_for_each_token": route_trace_payload["all_92_moe_layers_present_for_each_token"],
                "artifact_path": str(args.route_trace_output),
                "artifact_sha256": hashlib.sha256(trace_bytes).hexdigest(),
            }

        state_coverage = state_bank.coverage()
        if (not state_coverage.get("complete_attention_state")
                or state_coverage.get("committed_tokens") != (len(continuation_context_token_ids or []) + len(incremental_token_ids or []))
                or state_coverage.get("kda_layer_count") != 69
                or state_coverage.get("dsa_layer_count") != 24):
            raise RuntimeError("incremental decoder did not commit complete 69-KDA/24-DSA state")

        state_checkpoint_report = None
        if args.state_checkpoint_output is not None:
            state_checkpoint_report = state_bank.save(args.state_checkpoint_output)
            if (state_checkpoint_report.get("status") != "PASS_KIMI_INCREMENTAL_STATE_CHECKPOINT"
                    or state_checkpoint_report.get("committed_tokens") != (len(continuation_context_token_ids or []) + len(incremental_token_ids or []))
                    or state_checkpoint_report.get("kda_layers") != 69
                    or state_checkpoint_report.get("dsa_layers") != 24):
                raise RuntimeError("saved incremental state checkpoint did not verify complete layer coverage")

        total_selected_expert_bytes = sum(incremental_expert_payload_bytes)
        token_steps = len(incremental_token_ids or [])
        per_layer_common_payload = common_payload - final_expected
        if chunk_execution:
            if chunk_result is None:
                raise RuntimeError("bounded chunk did not produce a result")
            expected_chunk_names = [
                name for name, (declared_layer, _) in expectations.items()
                if declared_layer in set(chunk_executed_layers)
            ]
            expected_common_payload_reads = sum(
                int(catalog["tensors"][name]["payload_bytes"])
                for name in expected_chunk_names
            ) + final_expected
            expected_common_tensor_reads = len(expected_chunk_names) + len(final_names)
        else:
            expected_common_payload_reads = per_layer_common_payload * token_steps + final_expected
            expected_common_tensor_reads = (
                (len(expectations) - len(final_names)) * token_steps + len(final_names)
            )
        # In chunk mode, prior layer payloads were verified in previous jobs and
        # are represented by the integrity-checked in-flight checkpoint. Verify
        # only this invocation's layer range plus the shared final tensors.
        if common_stats["verified_payload_tensors"] < expected_common_tensor_reads:
            raise RuntimeError(
                "incremental pass did not verify all per-layer tensors plus shared final tensors"
            )
        if common_stats["payload_read_bytes"] < expected_common_payload_reads:
            raise RuntimeError(
                "incremental pass did not read every per-token layer payload and shared final payload"
            )
        if common_stats["network_calls_by_runtime"] != 0:
            raise RuntimeError("incremental layer runtime used network during local forward")
        if common_stats["decoded_weights_written_to_disk"] != 0:
            raise RuntimeError("incremental runtime wrote decoded common weights to disk")

        decoder_vector_hashes = [
            hashlib.sha256(
                json.dumps(vector, separators=(",", ":"), allow_nan=False).encode("utf-8")
            ).hexdigest()
            for vector in decoder_vectors
        ]
        if resume_manifest is not None:
            if len(decoder_vectors) != 1 or len(token_reports) != 1:
                raise RuntimeError("checkpoint continuation must execute exactly one new token")
            resumed_vector_hash = hashlib.sha256(
                json.dumps(decoder_vectors[0], separators=(",", ":"), allow_nan=False).encode()
            ).hexdigest()
            resumed_payload = {
                "status": "PASS_REAL_KIMI_93_LAYER_STATE_RESUME_ONE_TOKEN_OUTPUT_VECTOR",
                "model_id": MODEL_ID,
                "revision": REVISION,
                "sequence_length": 1,
                "dimensions": [HIDDEN_SIZE],
                "vector": decoder_vectors[0],
                "vector_sha256": resumed_vector_hash,
                "output_kind": "final_decoder_hidden_state_after_output_attnres_and_model_norm",
                "restored_from_state_checkpoint": True,
                "state_checkpoint_input_sha256": resume_manifest.get("tensor_sha256"),
                "context_token_ids_before_step": resume_manifest.get("token_history"),
                "greedy_continuation_step": True,
                "input_token_id": incremental_token_ids[0],
                "input_token_embedding_sha256": raw_input.get("source_row_sha256"),
                "full_prompt_context_processed": False,
                "autoregressive_generation": True,
            }
            if args.output_vector_json is not None:
                args.output_vector_json.parent.mkdir(parents=True, exist_ok=True)
                args.output_vector_json.write_text(
                    json.dumps(resumed_payload, ensure_ascii=False, indent=2, allow_nan=False) + "\\n",
                    encoding="utf-8",
                )
            resumed_report = {
                "status": "PASS_REAL_KIMI_93_LAYER_STATE_RESUME_ONE_TOKEN",
                "model_id": MODEL_ID,
                "revision": REVISION,
                "restored_from_state_checkpoint": True,
                "state_checkpoint_input_sha256": resume_manifest.get("tensor_sha256"),
                "context_token_ids_before_step": resume_manifest.get("token_history"),
                "new_token_id": incremental_token_ids[0],
                "new_token_embedding_sha256": raw_input.get("source_row_sha256"),
                "decoder_vector_sha256": resumed_vector_hash,
                "decoder_output_vector_artifact": str(args.output_vector_json) if args.output_vector_json else None,
                "state_coverage": state_coverage,
                "state_checkpoint": state_checkpoint_report,
                "one_new_token_step_executed": True,
                "all_93_layers_executed_for_new_token": True,
                "full_prompt_context_processed": False,
                "autoregressive_generation": True,
                "training_or_weight_transfer_performed": False,
            }
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(
                json.dumps(resumed_report, ensure_ascii=False, indent=2, allow_nan=False) + "\\n",
                encoding="utf-8",
            )
            print(json.dumps(resumed_report, ensure_ascii=False, indent=2, allow_nan=False))
            return 0

        vector_payload = {
            "status": "PASS_REAL_KIMI_93_LAYER_INCREMENTAL_DECODER_VECTORS",
            "input_vector_source": input_vector_source,
            "input_token_ids": incremental_token_ids,
            "model_id": MODEL_ID,
            "revision": REVISION,
            "token_ids": incremental_token_ids,
            "sequence_length": len(decoder_vectors),
            "dimensions": [len(decoder_vectors), HIDDEN_SIZE],
            "vectors": decoder_vectors,
            "decoder_vector_sha256s": decoder_vector_hashes,
            "state_coverage": state_coverage,
            "state_checkpoint": state_checkpoint_report,
            "full_prompt_context_processed": False,
            "teacher_forced_input_sequence": not is_autoregressive_continuation,
            "restored_from_state_checkpoint": is_autoregressive_continuation,
            "state_checkpoint_input_sha256": continuation_checkpoint_sha256,
            "context_token_ids_before_step": continuation_context_token_ids,
            "greedy_continuation_step": is_autoregressive_continuation,
            "autoregressive_generation": is_autoregressive_continuation,
        }
        if args.output_vector_json is not None:
            args.output_vector_json.parent.mkdir(parents=True, exist_ok=True)
            args.output_vector_json.write_text(
                json.dumps(vector_payload, indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
            )

        incremental_report = {
            "status": "PASS_REAL_KIMI_93_LAYER_INCREMENTAL_TOKEN_SEQUENCE",
            "model_id": MODEL_ID,
            "revision": REVISION,
            "input_kind": input_vector_source,
            "input_token_ids": incremental_token_ids,
            "input_embedding_rows_verified_by_sha256": True,
            "sequence_length": len(token_reports),
            "token_reports": token_reports,
            "real_hidden_state_route_trace": route_trace_metadata,
            "executed_layer_indices_per_token": list(BLOCK_LAYERS),
            "kda_layer_count": len(KDA_LAYERS),
            "dsa_layer_count": len(DSA_LAYERS),
            "attnres_block_count": 8,
            "state_coverage": state_coverage,
            "state_checkpoint": state_checkpoint_report,
            "verified_common_tensor_count": common_stats["verified_payload_tensors"],
            "expected_common_tensor_count_per_token": len(expectations) - len(final_names),
            "expected_common_tensor_count_total": expected_common_tensor_reads,
            "common_payload_bytes_per_token": per_layer_common_payload,
            "shared_final_payload_bytes_read_once": final_expected,
            "expected_common_payload_bytes_read": expected_common_payload_reads,
            "total_common_payload_bytes_read": common_stats["payload_read_bytes"],
            "total_selected_expert_payload_bytes": total_selected_expert_bytes,
            "selected_expert_tensor_route_calls": len(incremental_expert_payload_bytes),
            "common_runtime_stats": common_stats,
            "full_prompt_context_processed": False,
            "input_is_ordered_tokenizer_suffix": resume_manifest is None,
            "teacher_forced_input_sequence": resume_manifest is None,
            "restored_from_state_checkpoint": resume_manifest is not None,
            "state_checkpoint_input_sha256": (
                resume_manifest.get("tensor_sha256") if resume_manifest is not None else None
            ),
            "context_token_ids_before_step": (
                resume_manifest.get("token_history") if resume_manifest is not None else None
            ),
            "greedy_continuation_step": resume_manifest is not None,
            "full_vocabulary_logits_executed": False,
            "next_token_sampled": False,
            "autoregressive_generation": resume_manifest is not None,
            "training_or_weight_transfer_performed": False,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(incremental_report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        print(json.dumps(incremental_report, ensure_ascii=False, indent=2, allow_nan=False))
        return 0

    # Layer 0: load only its tensors, execute, verify, and evict.
    runtime0, common_root0, common_names0, common_expected0 = load_common_layer(LAYER0)
    residual_weights0 = load_layer_residual_weights(runtime0, catalog, layer_index=LAYER0)
    l0_prefix = f"language_model.model.layers.{LAYER0}."

    def dense_layer0(hidden_rows: list[list[float]]) -> list[list[float]]:
        gate = runtime0.native_matmul(l0_prefix + "mlp.gate_proj.weight", hidden_rows)
        up = runtime0.native_matmul(l0_prefix + "mlp.up_proj.weight", hidden_rows)
        activated = situ_glu(gate, up, beta=SITU_BETA, linear_beta=SITU_LINEAR_BETA)
        del gate, up
        output = runtime0.native_matmul(l0_prefix + "mlp.down_proj.weight", activated)
        del activated
        return output

    layer0_result = decoder.forward(
        None, layer_index=LAYER0, state=state,
        weights=residual_weights0,
        attention=attention_for(LAYER0, runtime0),
        mlp_or_moe=dense_layer0,
    )
    layer0_stats = runtime0.stats()
    if layer0_stats["verified_payload_tensors"] != len(common_names0):
        raise RuntimeError("layer 0 common tensor hash count mismatch")
    if layer0_stats["payload_read_bytes"] < common_expected0:
        raise RuntimeError("layer 0 common payload readback incomplete")
    if layer0_stats["network_calls_by_runtime"] != 0:
        raise RuntimeError("layer 0 inference runtime unexpectedly used network")
    accumulate_stats(common_stats, layer0_stats)
    layer_results[LAYER0] = {
        "block_residual_anchor_count": layer0_result["block_residual_anchor_count"]
    }
    pending = layer0_result["pending_mlp_delta"]
    shutil.rmtree(common_root0)
    del runtime0, residual_weights0, layer0_result, layer0_stats

    # One layer's common payloads and selected experts reside on disk at a time.
    for layer_index in MOE_LAYERS:
        layer_runtime, common_root, common_names, common_expected = load_common_layer(
            layer_index
        )
        residual_weights = load_layer_residual_weights(
            layer_runtime, catalog, layer_index=layer_index
        )
        result = decoder.forward(
            pending, layer_index=layer_index, state=state,
            weights=residual_weights,
            attention=attention_for(layer_index, layer_runtime),
            mlp_or_moe=make_moe_backend(layer_index, layer_runtime),
        )
        layer_stats = layer_runtime.stats()
        if layer_stats["verified_payload_tensors"] != len(common_names):
            raise RuntimeError(
                f"layer {layer_index}: common tensor hash count mismatch"
            )
        if layer_stats["payload_read_bytes"] < common_expected:
            raise RuntimeError(
                f"layer {layer_index}: common payload readback incomplete"
            )
        if layer_stats["network_calls_by_runtime"] != 0:
            raise RuntimeError(
                f"layer {layer_index}: common inference runtime unexpectedly used network"
            )
        if layer_stats["decoded_weights_written_to_disk"] != 0:
            raise RuntimeError(
                f"layer {layer_index}: decoded common weights written to disk"
            )
        accumulate_stats(common_stats, layer_stats)
        pending = result["pending_mlp_delta"]
        layer_results[layer_index] = {
            "block_residual_anchor_count": result["block_residual_anchor_count"]
        }
        shutil.rmtree(common_root)
        del layer_runtime, residual_weights, result, layer_stats

    # Apply the model-level output AttnRes and RMSNorm after all 93 layers.
    final_runtime, final_root, final_names, final_expected = load_common_layer(
        FINAL_LAYER_INDEX
    )
    final_weights = load_final_residual_weights(final_runtime, catalog)
    finalized = decoder.finalize(pending, state=state, weights=final_weights)
    final_stats = final_runtime.stats()
    if final_stats["verified_payload_tensors"] != len(final_names):
        raise RuntimeError("final output residual tensor hash count mismatch")
    if final_stats["payload_read_bytes"] < final_expected:
        raise RuntimeError("final output residual payload readback incomplete")
    if final_stats["network_calls_by_runtime"] != 0:
        raise RuntimeError("final output inference runtime unexpectedly used network")
    if final_stats["decoded_weights_written_to_disk"] != 0:
        raise RuntimeError("decoded final output weights were written to disk")
    accumulate_stats(common_stats, final_stats)
    pending = finalized["output"]
    shutil.rmtree(final_root)
    del final_runtime, final_weights, final_stats, finalized

    if state.next_layer_index != 93:
        raise RuntimeError(f"93-layer chaining stopped at layer {state.next_layer_index}")
    if len(state.block_residual) != 8:
        raise RuntimeError(
            f"93-layer AttnRes should retain eight block anchors, found {len(state.block_residual)}"
        )

    if common_stats["verified_payload_tensors"] != len(expectations):
        raise RuntimeError("not all common layer tensors passed SHA-256 verification")
    if common_stats["payload_read_bytes"] < common_payload:
        raise RuntimeError("not all common checkpoint payload bytes were read")
    if common_stats["network_calls_by_runtime"] != 0:
        raise RuntimeError("common inference runtime unexpectedly used network")
    if common_stats["decoded_weights_written_to_disk"] != 0:
        raise RuntimeError("decoded common weights were written to disk")
    if set(expert_stats_by_layer) != set(MOE_LAYERS):
        raise RuntimeError("not every MoE layer produced a verified expert runtime report")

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
        raise RuntimeError("final decoder output must be [1,7168]")
    if any(not math.isfinite(value) for value in flat):
        raise RuntimeError("final decoder output contains non-finite values")
    output_sha256 = hashlib.sha256(
        json.dumps(flat, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()

    if args.output_vector_json is not None:
        if input_vector_source != "pinned_kimi_embedding_vector_json":
            raise RuntimeError(
                "refusing to export an LM-head input vector from synthetic decoder input"
            )
        vector_payload = {
            "status": "PASS_REAL_KIMI_93_LAYER_DECODER_OUTPUT_VECTOR",
            "model_id": MODEL_ID,
            "revision": REVISION,
            "sequence_length": len(pending),
            "dimensions": [len(pending[0])],
            "output_kind": "final_decoder_hidden_state_after_output_attnres_and_model_norm",
            "input_vector_source": input_vector_source,
            "input_token_id": input_token_id,
            "vector_sha256": output_sha256,
            "vector": flat,
        }
        args.output_vector_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_vector_json.write_text(
            json.dumps(vector_payload, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )

    report: dict[str, Any] = {
        "status": "PASS_REAL_KIMI_93_LAYER_EIGHT_BLOCK_ATTNRES_FINALIZED",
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
        "block_residual_anchor_count": layer_results[92]["block_residual_anchor_count"],
        "block_residual_anchor_count_total": len(state.block_residual),
        "next_layer_index": state.next_layer_index,
        "output_kind": "final_decoder_hidden_state_after_output_attnres_and_model_norm",
        "output_dimensions": [len(pending), len(pending[0])],
        "output_sha256": output_sha256,
        "output_preview": pending[0][:8],
        "output_vector_exported": args.output_vector_json is not None,
        "output_vector_sha256": output_sha256 if args.output_vector_json is not None else None,
        "synthetic_embedding_input": input_vector_source == "synthetic",
        "input_vector_source": input_vector_source,
        "input_token_id": input_token_id,
        "real_tokenizer_embedding_vector_used_as_decoder_input": (
            input_vector_source == "pinned_kimi_embedding_vector_json"
        ),
        "real_checkpoint_attention_weights_executed_for_all_93_layers": True,
        "real_checkpoint_mlp_or_moe_weights_executed_for_all_93_layers": True,
        "real_checkpoint_dsa_pre_norm_contract_used": True,
        "attnres_block_size": 12,
        "attnres_block_count_executed": 8,
        "real_checkpoint_kda_paths_executed": list(KDA_LAYERS),
        "real_checkpoint_dsa_mla_paths_executed": list(DSA_LAYERS),
        "actual_router_selected_experts_used_for_all_moe_layers": True,
        "selected_expert_mxfp4_decode_and_matvec_executed": True,
        "all_93_layer_hidden_state_deltas_chained_through_attnres": True,
        "attnres_block_boundary_at_layer_12_verified": True,
        "attnres_block_boundary_at_layer_24_verified": True,
        "attnres_block_boundary_at_layer_36_verified": True,
        "attnres_block_boundary_at_layer_48_verified": True,
        "attnres_block_boundary_at_layer_60_verified": True,
        "attnres_block_boundary_at_layer_72_verified": True,
        "attnres_block_boundary_at_layer_84_verified": True,
        "all_layers_0_to_92_executed": True,
        "all_layers_72_to_92_executed": True,
        "full_decoder_layer_stack_executed": True,
        "final_output_attnres_and_model_norm_executed": True,
        "language_model_head_or_logits_executed": False,
        "full_decoder_forward": True,
        "autoregressive_generation": False,
        "full_shard_downloaded": False,
        "network_calls_by_inference_runtime": 0,
        "decoded_weights_written_to_disk": 0,
        "bounded_layer_cache_eviction": True,
        "common_layer_payload_cache_evicted_after_each_layer": True,
        "selected_expert_payload_cache_evicted_after_each_layer": True,
        "common_cache_evicted_layer_count": len(BLOCK_LAYERS),
        "final_output_cache_evicted": True,
        "expert_cache_evicted_layer_count": len(MOE_LAYERS),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
