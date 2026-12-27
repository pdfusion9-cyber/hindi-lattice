#!/usr/bin/env python3
"""CPU reference for Kimi Block Attention Residuals (AttnRes).

The module implements only depth-wise residual aggregation/state transitions.
Attention and MLP operators remain external callers; this module does not
pretend to be a complete decoder layer or text-generation runtime.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

MODEL_ID = "moonshotai/Kimi-K3.1-Pro"
REVISION = "c51ef0766d2cef8b78c972f97710245f9866c939"
HIDDEN_SIZE = 7168
ATTN_RES_BLOCK_SIZE = 12
RMS_NORM_EPS = 1e-5


class AttnResError(ValueError):
    """Invalid AttnRes tensor geometry, state transition, or model metadata."""


def _finite_matrix(
    rows: Sequence[Sequence[float]],
    *,
    width: int | None = None,
    label: str = "matrix",
) -> list[list[float]]:
    if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)) or not rows:
        raise AttnResError(f"{label} must be a non-empty token-by-hidden matrix")
    out: list[list[float]] = []
    actual_width = len(rows[0]) if width is None else width
    if actual_width < 1:
        raise AttnResError(f"{label} hidden width must be positive")
    for token, row in enumerate(rows):
        if not isinstance(row, Sequence) or isinstance(row, (str, bytes)) or len(row) != actual_width:
            raise AttnResError(f"{label} token {token} must have width {actual_width}")
        values: list[float] = []
        for value in row:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise AttnResError(f"{label} values must be numeric")
            number = float(value)
            if not math.isfinite(number):
                raise AttnResError(f"{label} values must be finite")
            values.append(number)
        out.append(values)
    return out


def _finite_vector(values: Sequence[float], width: int, label: str) -> list[float]:
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)) or len(values) != width:
        raise AttnResError(f"{label} must have width {width}")
    out = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise AttnResError(f"{label} values must be numeric")
        number = float(value)
        if not math.isfinite(number):
            raise AttnResError(f"{label} values must be finite")
        out.append(number)
    return out


def _add_matrices(
    left: Sequence[Sequence[float]],
    right: Sequence[Sequence[float]],
    *,
    label: str,
) -> list[list[float]]:
    a = _finite_matrix(left, label=f"{label} left")
    b = _finite_matrix(right, width=len(a[0]), label=f"{label} right")
    if len(a) != len(b):
        raise AttnResError(f"{label} token counts do not match")
    return [[x + y for x, y in zip(arow, brow)] for arow, brow in zip(a, b)]


def block_attn_residual_aggregate(
    sources: Sequence[Sequence[Sequence[float]]],
    norm_weight: Sequence[float],
    pseudo_query: Sequence[float],
    *,
    eps: float = RMS_NORM_EPS,
) -> list[list[float]]:
    """Aggregate completed block states plus the active partial block.

    For each token, logits are q dot RMSNorm(source_i); softmax is over depth
    sources (not tokens), and the weighted sum uses the unnormalized source
    values. All inputs are [tokens, hidden].
    """
    if not isinstance(sources, Sequence) or not sources:
        raise AttnResError("at least one depth source is required")
    first = _finite_matrix(sources[0], label="depth source 0")
    token_count, hidden_size = len(first), len(first[0])
    gamma = _finite_vector(norm_weight, hidden_size, "AttnRes RMSNorm weight")
    query = _finite_vector(pseudo_query, hidden_size, "AttnRes pseudo-query")
    if not math.isfinite(eps) or eps <= 0:
        raise AttnResError("RMSNorm epsilon must be positive and finite")

    matrices = [first]
    for index, source in enumerate(sources[1:], start=1):
        matrix = _finite_matrix(source, width=hidden_size, label=f"depth source {index}")
        if len(matrix) != token_count:
            raise AttnResError("all depth sources must have the same token count")
        matrices.append(matrix)

    # logits[source][token], softmaxed over source for each token.
    logits: list[list[float]] = []
    for source in matrices:
        source_logits: list[float] = []
        for row in source:
            mean_square = math.fsum(value * value for value in row) / hidden_size
            inverse_rms = 1.0 / math.sqrt(mean_square + eps)
            normalized = [value * inverse_rms * scale for value, scale in zip(row, gamma)]
            source_logits.append(math.fsum(a * b for a, b in zip(query, normalized)))
        logits.append(source_logits)

    output = [[0.0] * hidden_size for _ in range(token_count)]
    for token in range(token_count):
        token_logits = [logits[source][token] for source in range(len(matrices))]
        peak = max(token_logits)
        exponents = [math.exp(value - peak) for value in token_logits]
        denominator = math.fsum(exponents)
        if not math.isfinite(denominator) or denominator <= 0:
            raise AttnResError("AttnRes depth-softmax denominator is invalid")
        weights = [value / denominator for value in exponents]
        output[token] = [
            math.fsum(weights[source] * matrices[source][token][dimension]
                      for source in range(len(matrices)))
            for dimension in range(hidden_size)
        ]
    if any(not math.isfinite(value) for row in output for value in row):
        raise AttnResError("AttnRes aggregate contains non-finite values")
    return output


@dataclass
class BlockAttnResState:
    """Depth state for one token batch; partial is the active block accumulator."""

    completed_blocks: list[list[list[float]]] = field(default_factory=list)
    partial_block: list[list[float]] | None = None
    next_layer_index: int = 0
    phase: str = "attention"
    token_count: int = 0
    hidden_size: int = HIDDEN_SIZE


class KimiBlockAttnResidualRuntime:
    """Apply the checkpoint's per-layer AttnRes norms and pseudo-query vectors."""

    def __init__(
        self,
        tensor_runtime: Any,
        *,
        layer_index: int,
        hidden_size: int = HIDDEN_SIZE,
        block_size: int = ATTN_RES_BLOCK_SIZE,
        eps: float = RMS_NORM_EPS,
    ) -> None:
        if type(layer_index) is not int or not 0 <= layer_index < 93:
            raise AttnResError("layer_index must be in 0..92")
        if type(hidden_size) is not int or hidden_size < 1:
            raise AttnResError("hidden_size must be positive")
        if type(block_size) is not int or block_size < 2 or block_size % 2:
            raise AttnResError("AttnRes block_size must be a positive even sublayer count")
        if not math.isfinite(eps) or eps <= 0:
            raise AttnResError("RMSNorm epsilon must be positive and finite")
        self.tensor_runtime = tensor_runtime
        self.layer_index = layer_index
        self.hidden_size = hidden_size
        self.block_size = block_size
        self.layers_per_block = block_size // 2
        self.eps = float(eps)

        prefix = f"language_model.model.layers.{layer_index}."
        self.keys = {
            "attention_norm": prefix + "self_attention_res_norm.weight",
            "attention_proj": prefix + "self_attention_res_proj.weight",
            "mlp_norm": prefix + "mlp_res_norm.weight",
            "mlp_proj": prefix + "mlp_res_proj.weight",
        }
        self.attention_norm_weight = _finite_vector(
            tensor_runtime.native_vector(self.keys["attention_norm"]),
            hidden_size, self.keys["attention_norm"],
        )
        self.attention_pseudo_query = _finite_vector(
            tensor_runtime.native_tensor_values(self.keys["attention_proj"]),
            hidden_size, self.keys["attention_proj"],
        )
        self.mlp_norm_weight = _finite_vector(
            tensor_runtime.native_vector(self.keys["mlp_norm"]),
            hidden_size, self.keys["mlp_norm"],
        )
        self.mlp_pseudo_query = _finite_vector(
            tensor_runtime.native_tensor_values(self.keys["mlp_proj"]),
            hidden_size, self.keys["mlp_proj"],
        )

    @classmethod
    def from_tensor_catalog(
        cls,
        tensor_runtime: Any,
        catalog: Mapping[str, Any],
        *,
        layer_index: int,
        hidden_size: int = HIDDEN_SIZE,
        block_size: int = ATTN_RES_BLOCK_SIZE,
        eps: float = RMS_NORM_EPS,
    ) -> "KimiBlockAttnResidualRuntime":
        if not isinstance(catalog, Mapping):
            raise AttnResError("catalog must be a mapping")
        if catalog.get("model_id") != MODEL_ID or catalog.get("revision") != REVISION:
            raise AttnResError("catalog does not match the pinned Kimi model revision")
        records = catalog.get("tensors")
        if not isinstance(records, Mapping):
            raise AttnResError("catalog does not contain a tensor inventory")
        prefix = f"language_model.model.layers.{layer_index}."
        expected = {
            prefix + "self_attention_res_norm.weight": ([hidden_size], "attention"),
            prefix + "self_attention_res_proj.weight": ([1, hidden_size], "attention"),
            prefix + "mlp_res_norm.weight": ([hidden_size], "normalization"),
            prefix + "mlp_res_proj.weight": ([1, hidden_size], "residual_projection"),
        }
        for name, (shape, role) in expected.items():
            row = records.get(name)
            if not isinstance(row, Mapping):
                raise AttnResError(f"required AttnRes tensor missing: {name}")
            if (row.get("name") != name or row.get("layer") != layer_index
                    or row.get("shape") != shape or row.get("dtype") != "BF16"
                    or row.get("storage_kind") != "native" or row.get("role") != role
                    or row.get("expert") is not None):
                raise AttnResError(f"{name}: checkpoint AttnRes tensor contract mismatch")
        return cls(
            tensor_runtime, layer_index=layer_index, hidden_size=hidden_size,
            block_size=block_size, eps=eps,
        )

    @staticmethod
    def initial_state(embeddings: Sequence[Sequence[float]]) -> BlockAttnResState:
        matrix = _finite_matrix(embeddings, label="token embeddings")
        return BlockAttnResState(
            completed_blocks=[],
            partial_block=matrix,
            next_layer_index=0,
            phase="attention",
            token_count=len(matrix),
            hidden_size=len(matrix[0]),
        )

    def _validate_state(self, state: BlockAttnResState, expected_phase: str) -> None:
        if not isinstance(state, BlockAttnResState):
            raise AttnResError("state must be a BlockAttnResState")
        if state.next_layer_index != self.layer_index:
            raise AttnResError(
                f"state expects layer {state.next_layer_index}, runtime is layer {self.layer_index}"
            )
        if state.phase != expected_phase:
            raise AttnResError(f"expected state phase {expected_phase!r}, got {state.phase!r}")
        if state.hidden_size != self.hidden_size or state.token_count < 1:
            raise AttnResError("state token/hidden dimensions do not match this runtime")
        for index, block in enumerate(state.completed_blocks):
            matrix = _finite_matrix(block, width=self.hidden_size, label=f"completed block {index}")
            if len(matrix) != state.token_count:
                raise AttnResError("completed block token count mismatch")
        if state.partial_block is not None:
            matrix = _finite_matrix(state.partial_block, width=self.hidden_size, label="partial block")
            if len(matrix) != state.token_count:
                raise AttnResError("partial block token count mismatch")

    def prepare_attention(self, state: BlockAttnResState) -> list[list[float]]:
        """Depth-aggregate prior blocks/current partial before attention RMSNorm."""
        self._validate_state(state, "attention")
        sources = list(state.completed_blocks)
        if state.partial_block is not None:
            sources.append(state.partial_block)
        if not sources:
            raise AttnResError("no completed or partial depth source before attention")
        hidden = block_attn_residual_aggregate(
            sources, self.attention_norm_weight, self.attention_pseudo_query, eps=self.eps
        )
        # attn_res_block_size counts attention + MLP sublayers. At each new
        # block, snapshot the preceding partial accumulator after it supplied
        # this layer's pre-attention representation, then start a fresh block.
        if self.layer_index > 0 and self.layer_index % self.layers_per_block == 0:
            if state.partial_block is None:
                raise AttnResError("cannot close an empty AttnRes block")
            state.completed_blocks.append(
                [list(row) for row in state.partial_block]
            )
            state.partial_block = None
        state.phase = "await_attention_output"
        return hidden

    def record_attention_output(
        self, state: BlockAttnResState, attention_output: Sequence[Sequence[float]]
    ) -> None:
        self._validate_state(state, "await_attention_output")
        output = _finite_matrix(
            attention_output, width=self.hidden_size, label="attention sublayer output"
        )
        if len(output) != state.token_count:
            raise AttnResError("attention output token count mismatch")
        state.partial_block = (
            output if state.partial_block is None
            else _add_matrices(state.partial_block, output, label="attention residual")
        )
        state.phase = "mlp"

    def prepare_mlp(self, state: BlockAttnResState) -> list[list[float]]:
        """Depth-aggregate block states before the post-attention RMSNorm/MLP."""
        self._validate_state(state, "mlp")
        sources = list(state.completed_blocks)
        if state.partial_block is not None:
            sources.append(state.partial_block)
        if not sources:
            raise AttnResError("no completed or partial depth source before MLP")
        hidden = block_attn_residual_aggregate(
            sources, self.mlp_norm_weight, self.mlp_pseudo_query, eps=self.eps
        )
        state.phase = "await_mlp_output"
        return hidden

    def record_mlp_output(
        self, state: BlockAttnResState, mlp_output: Sequence[Sequence[float]]
    ) -> None:
        self._validate_state(state, "await_mlp_output")
        output = _finite_matrix(mlp_output, width=self.hidden_size, label="MLP sublayer output")
        if len(output) != state.token_count:
            raise AttnResError("MLP output token count mismatch")
        state.partial_block = (
            output if state.partial_block is None
            else _add_matrices(state.partial_block, output, label="MLP residual")
        )
        state.next_layer_index += 1
        state.phase = "attention"

    def snapshot(self, state: BlockAttnResState) -> dict[str, Any]:
        self._validate_state(state, "attention")
        return {
            "next_layer_index": state.next_layer_index,
            "completed_block_count": len(state.completed_blocks),
            "partial_block_present": state.partial_block is not None,
            "token_count": state.token_count,
            "hidden_size": state.hidden_size,
            "block_size_sublayers": self.block_size,
            "layers_per_block": self.layers_per_block,
        }
