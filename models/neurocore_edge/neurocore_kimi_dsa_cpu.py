#!/usr/bin/env python3
"""Reference CPU path for one pinned Kimi K3.1 gated DSA/MLA attention layer.

The runtime consumes exact local native BF16 tensors through
LocalSparseTensorPayloadRuntime. It performs the DSA indexer, causal sparse
selection, MLA-equivalent attention, sigmoid output gate and o_proj. It does
not implement decoder residuals/MLP, tokenizer, image inputs or generation.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

MODEL_ID = "moonshotai/Kimi-K3.1-Pro"
REVISION = "c51ef0766d2cef8b78c972f97710245f9866c939"
HIDDEN_SIZE = 7168
NUM_HEADS = 96
Q_LORA_RANK = 1536
KV_LORA_RANK = 512
QK_NOPE_DIM = 128
QK_ROPE_DIM = 64
V_HEAD_DIM = 128
INDEX_HEADS = 32
INDEX_HEAD_DIM = 128
INDEX_TOPK = 2048
RMS_EPS = 1e-5
INDEX_LAYER_NORM_EPS = 1e-5
ROPE_THETA = 10000.0
NON_KDA_LAYER_INDICES = (
    3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47,
    51, 55, 59, 63, 67, 71, 75, 79, 83, 87, 91, 92,
)

ATTENTION_SHAPES = {
    "self_attn.q_a_proj.weight": [Q_LORA_RANK, HIDDEN_SIZE],
    "self_attn.q_b_proj.weight": [NUM_HEADS * (QK_NOPE_DIM + QK_ROPE_DIM), Q_LORA_RANK],
    "self_attn.kv_a_proj_with_mqa.weight": [KV_LORA_RANK + QK_ROPE_DIM, HIDDEN_SIZE],
    "self_attn.kv_b_proj.weight": [NUM_HEADS * (QK_NOPE_DIM + V_HEAD_DIM), KV_LORA_RANK],
    "self_attn.g_proj.weight": [NUM_HEADS * V_HEAD_DIM, HIDDEN_SIZE],
    "self_attn.o_proj.weight": [HIDDEN_SIZE, NUM_HEADS * V_HEAD_DIM],
    "self_attn.indexer.wq_b.weight": [INDEX_HEADS * INDEX_HEAD_DIM, Q_LORA_RANK],
    "self_attn.indexer.wk.weight": [INDEX_HEAD_DIM, HIDDEN_SIZE],
    "self_attn.indexer.weights_proj.weight": [INDEX_HEADS, HIDDEN_SIZE],
}
NORM_SHAPES = {
    "input_layernorm.weight": [HIDDEN_SIZE],
    "self_attn.q_a_layernorm.weight": [Q_LORA_RANK],
    "self_attn.kv_a_layernorm.weight": [KV_LORA_RANK],
    "self_attn.indexer.k_norm.weight": [INDEX_HEAD_DIM],
    "self_attn.indexer.k_norm.bias": [INDEX_HEAD_DIM],
}
REQUIRED_SUFFIXES = tuple(ATTENTION_SHAPES) + tuple(NORM_SHAPES)


class KimiDSAError(ValueError):
    """Invalid pinned DSA map, tensor geometry, or CPU attention input."""


def _finite_vector(values: Sequence[float], width: int, name: str) -> list[float]:
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)) or len(values) != width:
        raise KimiDSAError(f"{name}: expected vector width {width}")
    result = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise KimiDSAError(f"{name}: values must be finite numbers")
        result.append(float(value))
    return result


def rms_norm(rows: Sequence[Sequence[float]], weight: Sequence[float], eps: float = RMS_EPS) -> list[list[float]]:
    """Kimi q_a/kv_a RMSNorm, with BF16 weights decoded by the tensor runtime."""
    if not math.isfinite(eps) or eps <= 0:
        raise KimiDSAError("RMSNorm epsilon must be positive and finite")
    gamma = _finite_vector(weight, len(weight), "RMSNorm weight")
    out = []
    for row_index, row in enumerate(rows):
        x = _finite_vector(row, len(gamma), f"RMSNorm row {row_index}")
        inv = 1.0 / math.sqrt(math.fsum(v * v for v in x) / len(x) + eps)
        out.append([v * inv * g for v, g in zip(x, gamma)])
    return out


def layer_norm(rows: Sequence[Sequence[float]], weight: Sequence[float],
               bias: Sequence[float], eps: float = INDEX_LAYER_NORM_EPS) -> list[list[float]]:
    """Kimi DSA index-key LayerNorm (not RMSNorm)."""
    gamma = _finite_vector(weight, len(weight), "indexer LayerNorm weight")
    beta = _finite_vector(bias, len(gamma), "indexer LayerNorm bias")
    if not math.isfinite(eps) or eps <= 0:
        raise KimiDSAError("LayerNorm epsilon must be positive and finite")
    result = []
    for row_index, row in enumerate(rows):
        x = _finite_vector(row, len(gamma), f"LayerNorm row {row_index}")
        mean = math.fsum(x) / len(x)
        variance = math.fsum((v - mean) ** 2 for v in x) / len(x)
        inv = 1.0 / math.sqrt(variance + eps)
        result.append([(v - mean) * inv * g + b for v, g, b in zip(x, gamma, beta)])
    return result


def rope_vector(vector: Sequence[float], position: int, theta: float = ROPE_THETA) -> list[float]:
    """Apply the model's default NeoX-style rotary transform to one even-width vector."""
    x = _finite_vector(vector, len(vector), "RoPE input")
    if type(position) is not int or position < 0:
        raise KimiDSAError("RoPE position must be a non-negative integer")
    if not math.isfinite(theta) or theta <= 0 or len(x) % 2:
        raise KimiDSAError("RoPE theta must be positive and vector width even")
    half = len(x) // 2
    left, right = x[:half], x[half:]
    out_left, out_right = [], []
    for i in range(half):
        inv_freq = theta ** (-(2.0 * i) / len(x))
        angle = position * inv_freq
        c, s = math.cos(angle), math.sin(angle)
        out_left.append(left[i] * c - right[i] * s)
        out_right.append(left[i] * s + right[i] * c)
    return out_left + out_right


def causal_dsa_topk(
    index_queries: Sequence[Sequence[Sequence[float]]],
    index_keys: Sequence[Sequence[float]],
    head_gates: Sequence[Sequence[float]],
    *,
    topk: int = INDEX_TOPK,
) -> list[list[int]]:
    """Kimi DSA score: sum_h gate_h * ReLU(q_h·k / sqrt(index_head_dim)).

    Every query is causal. For contexts no longer than index_topk, Kimi's
    reference path returns every visible key without computing logits.
    """
    sequence = len(index_keys)
    if sequence < 1 or len(index_queries) != sequence or len(head_gates) != sequence:
        raise KimiDSAError("DSA query/key/gate sequence lengths must match and be nonzero")
    if type(topk) is not int or topk < 1:
        raise KimiDSAError("DSA topk must be a positive integer")
    heads = len(head_gates[0])
    if heads < 1 or len(index_queries[0]) != heads:
        raise KimiDSAError("DSA index head counts do not match")
    dim = len(index_keys[0])
    if dim < 1:
        raise KimiDSAError("DSA index head dimension must be positive")
    queries = []
    keys = []
    gates = []
    for t in range(sequence):
        if len(index_queries[t]) != heads or len(head_gates[t]) != heads:
            raise KimiDSAError("DSA head count changed within sequence")
        queries.append([_finite_vector(q, dim, "DSA index query") for q in index_queries[t]])
        keys.append(_finite_vector(index_keys[t], dim, "DSA index key"))
        gates.append(_finite_vector(head_gates[t], heads, "DSA head gates"))

    score_scale = 1.0 / math.sqrt(dim * heads)
    selections: list[list[int]] = []
    for t in range(sequence):
        # For a causal prefix no longer than topk, every visible key is selected.
        # Skip scoring while retaining the exact full-prefix selection result.
        if t + 1 <= topk:
            selections.append(list(range(t + 1)))
            continue
        scored = []
        for key_index in range(t + 1):
            score = 0.0
            key = keys[key_index]
            for head in range(heads):
                dot = math.fsum(a * b for a, b in zip(queries[t][head], key))
                score += gates[t][head] * max(0.0, dot) * score_scale
            scored.append((score, key_index))
        # Stable tie-break gives deterministic reports; attention is invariant to key order.
        chosen = sorted(scored, key=lambda item: (-item[0], item[1]))[:topk]
        selections.append(sorted(index for _, index in chosen))
    return selections



def dsa_topk_for_query(
    query_heads: Sequence[Sequence[float]],
    index_keys: Sequence[Sequence[float]],
    head_gates: Sequence[float],
    *,
    topk: int = INDEX_TOPK,
) -> list[int]:
    """Causal Kimi DSA top-k for one query against cached index keys."""
    if not index_keys or not query_heads or len(query_heads) != len(head_gates):
        raise KimiDSAError("single-query DSA needs keys and matching query/gate heads")
    heads = len(head_gates)
    dim = len(index_keys[0])
    if type(topk) is not int or topk < 1 or dim < 1:
        raise KimiDSAError("invalid single-query DSA top-k or key dimension")
    queries = [_finite_vector(row, dim, "single-query index head") for row in query_heads]
    keys = [_finite_vector(row, dim, "single-query index key") for row in index_keys]
    gates = _finite_vector(head_gates, heads, "single-query index gates")
    # Exact causal short-context path: every key is visible and fits in top-k.
    if len(keys) <= topk:
        return list(range(len(keys)))
    scale = 1.0 / math.sqrt(dim * heads)
    scored = []
    for key_index, key in enumerate(keys):
        score = 0.0
        for head, gate in enumerate(gates):
            dot = math.fsum(a * b for a, b in zip(queries[head], key))
            score += gate * max(0.0, dot) * scale
        scored.append((score, key_index))
    selected = sorted(scored, key=lambda row: (-row[0], row[1]))[:topk]
    return sorted(index for _, index in selected)


def _sigmoid(value: float) -> float:
    value = max(-80.0, min(80.0, value))
    return 1.0 / (1.0 + math.exp(-value))


def _dot(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right):
        raise KimiDSAError("dot-product widths do not match")
    return math.fsum(float(a) * float(b) for a, b in zip(left, right))


def _softmax(values: Sequence[float]) -> list[float]:
    if not values or any(not math.isfinite(x) for x in values):
        raise KimiDSAError("softmax requires finite non-empty logits")
    peak = max(values)
    exps = [math.exp(x - peak) for x in values]
    denom = math.fsum(exps)
    if not math.isfinite(denom) or denom <= 0:
        raise KimiDSAError("softmax denominator is invalid")
    return [x / denom for x in exps]


@dataclass(frozen=True)
class KimiDSAProjectionKeys:
    q_a: str
    q_b: str
    kv_a: str
    kv_b: str
    gate: str
    o_proj: str
    index_q: str
    index_k: str
    index_weights: str
    input_norm: str
    q_a_norm: str
    kv_a_norm: str
    index_k_norm_weight: str
    index_k_norm_bias: str


@dataclass
class KimiDSAState:
    """Per-layer incremental CPU cache for MLA K/V and DSA index keys."""

    layer_index: int
    positions: list[int]
    index_keys: list[list[float]]
    k_nope: list[list[list[float]]]
    k_pe: list[list[float]]
    values: list[list[list[float]]]

    @classmethod
    def empty(cls, layer_index: int) -> "KimiDSAState":
        return cls(layer_index, [], [], [], [], [])

    @property
    def token_count(self) -> int:
        return len(self.positions)


class KimiDSAAttentionRuntime:
    """Single-layer CPU DSA/MLA attention over exact local pinned checkpoint tensors."""

    def __init__(self, tensor_runtime: Any, keys: KimiDSAProjectionKeys, *, layer_index: int,
                 index_topk: int = INDEX_TOPK, rope_theta: float = ROPE_THETA):
        if type(layer_index) is not int or layer_index not in NON_KDA_LAYER_INDICES:
            raise KimiDSAError("layer index is not one of the 24 pinned non-KDA layers")
        if type(index_topk) is not int or index_topk < 1:
            raise KimiDSAError("index_topk must be positive")
        if not math.isfinite(rope_theta) or rope_theta <= 0:
            raise KimiDSAError("rope_theta must be positive and finite")
        self.tensor_runtime = tensor_runtime
        self.keys = keys
        self.layer_index = layer_index
        self.index_topk = index_topk
        self.rope_theta = float(rope_theta)

    @classmethod
    def from_tensor_catalog(cls, tensor_runtime: Any, catalog: Mapping[str, Any], *,
                            layer_index: int, index_topk: int = INDEX_TOPK,
                            rope_theta: float = ROPE_THETA) -> "KimiDSAAttentionRuntime":
        if catalog.get("model_id") != MODEL_ID or catalog.get("revision") != REVISION:
            raise KimiDSAError("tensor catalog is not the pinned Kimi checkpoint revision")
        if type(layer_index) is not int or layer_index not in NON_KDA_LAYER_INDICES:
            raise KimiDSAError("requested layer is not a pinned non-KDA attention layer")
        prefix = f"language_model.model.layers.{layer_index}."
        keys = KimiDSAProjectionKeys(
            q_a=prefix + "self_attn.q_a_proj.weight",
            q_b=prefix + "self_attn.q_b_proj.weight",
            kv_a=prefix + "self_attn.kv_a_proj_with_mqa.weight",
            kv_b=prefix + "self_attn.kv_b_proj.weight",
            gate=prefix + "self_attn.g_proj.weight",
            o_proj=prefix + "self_attn.o_proj.weight",
            index_q=prefix + "self_attn.indexer.wq_b.weight",
            index_k=prefix + "self_attn.indexer.wk.weight",
            index_weights=prefix + "self_attn.indexer.weights_proj.weight",
            input_norm=prefix + "input_layernorm.weight",
            q_a_norm=prefix + "self_attn.q_a_layernorm.weight",
            kv_a_norm=prefix + "self_attn.kv_a_layernorm.weight",
            index_k_norm_weight=prefix + "self_attn.indexer.k_norm.weight",
            index_k_norm_bias=prefix + "self_attn.indexer.k_norm.bias",
        )
        tensors = catalog.get("tensors")
        if not isinstance(tensors, Mapping):
            raise KimiDSAError("tensor catalog does not contain a tensor map")
        expected = {keys.q_a: ([Q_LORA_RANK, HIDDEN_SIZE], "attention"),
                    keys.q_b: (ATTENTION_SHAPES["self_attn.q_b_proj.weight"], "attention"),
                    keys.kv_a: (ATTENTION_SHAPES["self_attn.kv_a_proj_with_mqa.weight"], "attention"),
                    keys.kv_b: (ATTENTION_SHAPES["self_attn.kv_b_proj.weight"], "attention"),
                    keys.gate: (ATTENTION_SHAPES["self_attn.g_proj.weight"], "attention"),
                    keys.o_proj: (ATTENTION_SHAPES["self_attn.o_proj.weight"], "attention"),
                    keys.index_q: (ATTENTION_SHAPES["self_attn.indexer.wq_b.weight"], "attention"),
                    keys.index_k: (ATTENTION_SHAPES["self_attn.indexer.wk.weight"], "attention"),
                    keys.index_weights: (ATTENTION_SHAPES["self_attn.indexer.weights_proj.weight"], "attention"),
                    keys.input_norm: ([HIDDEN_SIZE], "normalization"),
                    keys.q_a_norm: ([Q_LORA_RANK], "attention"),
                    keys.kv_a_norm: ([KV_LORA_RANK], "attention"),
                    keys.index_k_norm_weight: ([INDEX_HEAD_DIM], "attention"),
                    keys.index_k_norm_bias: ([INDEX_HEAD_DIM], "attention")}
        for name, (shape, role) in expected.items():
            row = tensors.get(name)
            if not isinstance(row, Mapping):
                raise KimiDSAError(f"pinned map is missing required tensor: {name}")
            if (row.get("name", name) != name or row.get("layer") != layer_index
                    or row.get("shape") != shape or row.get("dtype") != "BF16"
                    or row.get("storage_kind") != "native" or row.get("role") != role
                    or row.get("expert") is not None):
                raise KimiDSAError(f"{name}: pinned tensor metadata does not match DSA contract")
        return cls(tensor_runtime, keys, layer_index=layer_index,
                   index_topk=index_topk, rope_theta=rope_theta)

    @staticmethod
    def _reshape_heads(rows: Sequence[Sequence[float]], heads: int, width: int) -> list[list[list[float]]]:
        out = []
        for token, row in enumerate(rows):
            if len(row) != heads * width:
                raise KimiDSAError(f"projected row {token} width does not match head geometry")
            out.append([list(row[h * width:(h + 1) * width]) for h in range(heads)])
        return out


    def forward_chunk(
        self,
        hidden_states: Sequence[Sequence[float]],
        state: KimiDSAState | None = None,
        positions: Sequence[int] | None = None,
        *,
        input_is_normalized: bool = False,
    ) -> dict[str, Any]:
        """Incrementally process tokens; optionally accept AttnRes-pre-normalized inputs."""
        if type(input_is_normalized) is not bool:
            raise KimiDSAError("input_is_normalized must be a boolean")
        if state is None:
            state = KimiDSAState.empty(self.layer_index)
        if not isinstance(state, KimiDSAState) or state.layer_index != self.layer_index:
            raise KimiDSAError("streaming state belongs to a different DSA layer")
        if not isinstance(hidden_states, Sequence) or isinstance(hidden_states, (str, bytes)) or not hidden_states:
            raise KimiDSAError("hidden_states chunk must be a non-empty token sequence")
        hidden = [_finite_vector(row, HIDDEN_SIZE, f"chunk hidden state {i}")
                  for i, row in enumerate(hidden_states)]
        chunk_len = len(hidden)
        if positions is None:
            first = state.positions[-1] + 1 if state.positions else 0
            pos = list(range(first, first + chunk_len))
        else:
            pos = list(positions)
        if len(pos) != chunk_len or any(type(p) is not int or p < 0 for p in pos):
            raise KimiDSAError("chunk positions must contain non-negative integers")
        if state.positions and pos[0] <= state.positions[-1]:
            raise KimiDSAError("streaming positions must advance beyond cached positions")
        if any(pos[i] >= pos[i + 1] for i in range(len(pos) - 1)):
            raise KimiDSAError("positions within a chunk must be strictly increasing")

        # Match the full attention forward: input RMSNorm precedes every projection.
        if not input_is_normalized:
            input_norm_weight = self.tensor_runtime.native_vector(self.keys.input_norm)
            hidden = rms_norm(hidden, input_norm_weight)
        q_lora_raw = self.tensor_runtime.native_matmul(self.keys.q_a, hidden)
        q_a_weight = self.tensor_runtime.native_vector(self.keys.q_a_norm)
        q_lora = rms_norm(q_lora_raw, q_a_weight)
        q_flat = self.tensor_runtime.native_matmul(self.keys.q_b, q_lora)
        q_heads = self._reshape_heads(q_flat, NUM_HEADS, QK_NOPE_DIM + QK_ROPE_DIM)
        q_nope = [[head[:QK_NOPE_DIM] for head in token] for token in q_heads]
        q_pe = [[head[QK_NOPE_DIM:] for head in token] for token in q_heads]

        kv_flat = self.tensor_runtime.native_matmul(self.keys.kv_a, hidden)
        kv_a_weight = self.tensor_runtime.native_vector(self.keys.kv_a_norm)
        kv_a_raw = [row[:KV_LORA_RANK] for row in kv_flat]
        k_pe_new = [row[KV_LORA_RANK:] for row in kv_flat]
        kv_latent = rms_norm(kv_a_raw, kv_a_weight)
        kv_expanded = self.tensor_runtime.native_matmul(self.keys.kv_b, kv_latent)
        kv_heads = self._reshape_heads(kv_expanded, NUM_HEADS, QK_NOPE_DIM + V_HEAD_DIM)
        k_nope_new = [[head[:QK_NOPE_DIM] for head in token] for token in kv_heads]
        values_new = [[head[QK_NOPE_DIM:] for head in token] for token in kv_heads]

        # Both Kimi config flags are pinned: mla_use_nope=true and index_rope_dim=0.
        # Therefore the trailing 64-D main-attention component is stored unrotated.
        q_pe = [[list(head) for head in token] for token in q_pe]
        k_pe_new = [list(row) for row in k_pe_new]

        index_q_flat = self.tensor_runtime.native_matmul(self.keys.index_q, q_lora)
        index_q_new = self._reshape_heads(index_q_flat, INDEX_HEADS, INDEX_HEAD_DIM)
        index_k_raw = self.tensor_runtime.native_matmul(self.keys.index_k, hidden)
        index_k_weight = self.tensor_runtime.native_vector(self.keys.index_k_norm_weight)
        index_k_bias = self.tensor_runtime.native_vector(self.keys.index_k_norm_bias)
        index_k_new = layer_norm(index_k_raw, index_k_weight, index_k_bias)
        index_gates_new = self.tensor_runtime.native_matmul(self.keys.index_weights, hidden)
        gate_flat = self.tensor_runtime.native_matmul(self.keys.gate, hidden)

        # Copy cache containers so the caller's previous state remains immutable.
        cache_positions = list(state.positions)
        cache_index_keys = list(state.index_keys)
        cache_k_nope = list(state.k_nope)
        cache_k_pe = list(state.k_pe)
        cache_values = list(state.values)
        selected_per_token: list[list[int]] = []
        attention_rows: list[list[float]] = []
        scale = 1.0 / math.sqrt(QK_NOPE_DIM + QK_ROPE_DIM)

        for token in range(chunk_len):
            # Append this token's key before selection: causal attention includes self.
            cache_positions.append(pos[token])
            cache_index_keys.append(index_k_new[token])
            cache_k_nope.append(k_nope_new[token])
            cache_k_pe.append(k_pe_new[token])
            cache_values.append(values_new[token])

            selected = dsa_topk_for_query(
                index_q_new[token],
                cache_index_keys,
                index_gates_new[token],
                topk=self.index_topk,
            )
            selected_per_token.append(selected)
            token_heads: list[list[float]] = []
            for head in range(NUM_HEADS):
                logits = []
                for key_index in selected:
                    dot_nope = _dot(q_nope[token][head], cache_k_nope[key_index][head])
                    dot_pe = _dot(q_pe[token][head], cache_k_pe[key_index])
                    logits.append((dot_nope + dot_pe) * scale)
                probs = _softmax(logits)
                token_heads.append([
                    math.fsum(
                        probs[j] * cache_values[key_index][head][dim]
                        for j, key_index in enumerate(selected)
                    )
                    for dim in range(V_HEAD_DIM)
                ])
            attention_rows.append([value for head in token_heads for value in head])

        gated = [
            [
                value * _sigmoid(gate_flat[token][index])
                for index, value in enumerate(attention_rows[token])
            ]
            for token in range(chunk_len)
        ]
        output = self.tensor_runtime.native_matmul(self.keys.o_proj, gated)
        flat_output = [value for row in output for value in row]
        digest = hashlib.sha256(
            json.dumps(flat_output, separators=(",", ":"), allow_nan=False).encode()
        ).hexdigest()
        next_state = KimiDSAState(
            layer_index=self.layer_index,
            positions=cache_positions,
            index_keys=cache_index_keys,
            k_nope=cache_k_nope,
            k_pe=cache_k_pe,
            values=cache_values,
        )
        return {
            "status": "PASS_KIMI_DSA_STREAM_CHUNK",
            "layer_index": self.layer_index,
            "chunk_length": chunk_len,
            "cache_tokens": next_state.token_count,
            "selected_key_indices": selected_per_token,
            "selected_key_counts": [len(row) for row in selected_per_token],
            "output": output,
            "output_elements": len(flat_output),
            "output_sha256": digest,
            "output": output,
            "state": next_state,
        }

    def forward(self, hidden_states: Sequence[Sequence[float]],
                positions: Sequence[int] | None = None,
                *, include_output: bool = False,
                input_is_normalized: bool = False) -> dict[str, Any]:
        """Run DSA attention; skip input RMSNorm when called inside decoder AttnRes.

        Standalone DSA smoke tests pass raw hidden states and retain the default
        checkpoint input_layernorm. Integrated decoder layers pass the output
        of Kimi AttnRes, which has already applied input_layernorm, and set
        input_is_normalized=True to avoid applying it twice.
        """
        if type(input_is_normalized) is not bool:
            raise KimiDSAError("input_is_normalized must be a boolean")
        if not isinstance(hidden_states, Sequence) or isinstance(hidden_states, (str, bytes)) or not hidden_states:
            raise KimiDSAError("hidden_states must be a non-empty token sequence")
        hidden = [_finite_vector(row, HIDDEN_SIZE, f"hidden state {i}")
                  for i, row in enumerate(hidden_states)]
        seq_len = len(hidden)
        pos = list(range(seq_len)) if positions is None else list(positions)
        if len(pos) != seq_len or any(type(p) is not int or p < 0 for p in pos):
            raise KimiDSAError("positions must contain one non-negative integer per token")

        if not input_is_normalized:
            input_norm_weight = self.tensor_runtime.native_vector(self.keys.input_norm)
            hidden = rms_norm(hidden, input_norm_weight)
        q_lora_raw = self.tensor_runtime.native_matmul(self.keys.q_a, hidden)
        q_a_weight = self.tensor_runtime.native_vector(self.keys.q_a_norm)
        q_lora = rms_norm(q_lora_raw, q_a_weight)
        q_flat = self.tensor_runtime.native_matmul(self.keys.q_b, q_lora)
        q_heads = self._reshape_heads(q_flat, NUM_HEADS, QK_NOPE_DIM + QK_ROPE_DIM)
        q_nope = [ [head[:QK_NOPE_DIM] for head in token] for token in q_heads ]
        q_pe = [ [head[QK_NOPE_DIM:] for head in token] for token in q_heads ]

        kv_flat = self.tensor_runtime.native_matmul(self.keys.kv_a, hidden)
        kv_a_weight = self.tensor_runtime.native_vector(self.keys.kv_a_norm)
        kv_a_raw = [row[:KV_LORA_RANK] for row in kv_flat]
        k_pe = [row[KV_LORA_RANK:] for row in kv_flat]
        kv_latent = rms_norm(kv_a_raw, kv_a_weight)
        kv_expanded = self.tensor_runtime.native_matmul(self.keys.kv_b, kv_latent)
        kv_heads = self._reshape_heads(kv_expanded, NUM_HEADS, QK_NOPE_DIM + V_HEAD_DIM)
        k_nope = [ [head[:QK_NOPE_DIM] for head in token] for token in kv_heads ]
        values = [ [head[QK_NOPE_DIM:] for head in token] for token in kv_heads ]

        # Pinned Kimi config sets mla_use_nope=true. The 64-d q_pe/k_pe
        # components are therefore unrotated and enter attention as an additive
        # score term (the official Kimi MLA reference leaves rotary_emb=None).
        q_pe = [[list(head) for head in token] for token in q_pe]
        k_pe = [list(row) for row in k_pe]

        # Indexer projections. The model's index_rope_dim is 0; the optional
        # shared Hadamard rotation is omitted because it is orthogonal and
        # applied to both q and k, leaving their dot products unchanged.
        index_q_flat = self.tensor_runtime.native_matmul(self.keys.index_q, q_lora)
        index_q = self._reshape_heads(index_q_flat, INDEX_HEADS, INDEX_HEAD_DIM)
        index_k_raw = self.tensor_runtime.native_matmul(self.keys.index_k, hidden)
        index_k_weight = self.tensor_runtime.native_vector(self.keys.index_k_norm_weight)
        index_k_bias = self.tensor_runtime.native_vector(self.keys.index_k_norm_bias)
        index_k = layer_norm(index_k_raw, index_k_weight, index_k_bias)
        index_gates = self.tensor_runtime.native_matmul(self.keys.index_weights, hidden)
        selected = causal_dsa_topk(index_q, index_k, index_gates, topk=self.index_topk)

        scale = 1.0 / math.sqrt(QK_NOPE_DIM + QK_ROPE_DIM)
        attention_output: list[list[float]] = []
        for t in range(seq_len):
            token_heads: list[list[float]] = []
            for h in range(NUM_HEADS):
                logits = []
                for key_index in selected[t]:
                    dot_nope = _dot(q_nope[t][h], k_nope[key_index][h])
                    dot_rope = _dot(q_pe[t][h], k_pe[key_index])
                    logits.append((dot_nope + dot_rope) * scale)
                probs = _softmax(logits)
                token_heads.append([
                    math.fsum(probs[j] * values[key_index][h][d]
                              for j, key_index in enumerate(selected[t]))
                    for d in range(V_HEAD_DIM)
                ])
            attention_output.append([value for head in token_heads for value in head])

        gate_flat = self.tensor_runtime.native_matmul(self.keys.gate, hidden)
        gated = []
        for token, attn_row in enumerate(attention_output):
            row_gate = gate_flat[token]
            gated.append([
                value * _sigmoid(row_gate[i])
                for i, value in enumerate(attn_row)
            ])
        output = self.tensor_runtime.native_matmul(self.keys.o_proj, gated)
        flat_output = [value for row in output for value in row]
        digest = hashlib.sha256(
            json.dumps(flat_output, separators=(",", ":"), allow_nan=False).encode()
        ).hexdigest()
        result = {
            "status": "PASS_KIMI_MAPPED_DSA_MLA_CPU_ATTENTION",
            "layer_index": self.layer_index,
            "sequence_length": seq_len,
            "selected_key_indices": selected,
            "selected_key_counts": [len(x) for x in selected],
            "index_topk": self.index_topk,
            "short_context_all_keys_selected": seq_len <= self.index_topk,
            "output_elements": len(flat_output),
            "output_sha256": digest,
            "output_preview": flat_output[:8],
            "indexer_query_heads": INDEX_HEADS,
            "attention_heads": NUM_HEADS,
            "safety": {
                "all_projection_weights_from_pinned_map": True,
                "input_layernorm_applied_from_pinned_checkpoint": not input_is_normalized,
                "input_pre_normalized_by_decoder_attnres": input_is_normalized,
                "synthetic_hidden_input": True,
                "indexer_rope_dim": 0,
                "mla_use_nope": True,
                "main_attention_rotary_applied": False,
                "indexer_unquantized_cpu_reference": True,
                "decoder_residual_and_post_attention_norm_path_included": False,
                "mlp_or_moe_path_included": False,
                "tokenizer_or_real_prompt_embeddings_used": False,
                "autoregressive_generation": False,
                "full_transformer_generation": False,
            },
        }
        if include_output:
            result["output"] = output
        return result
