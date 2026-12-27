#!/usr/bin/env python3
"""CPU reference for Kimi's 12-layer attention-residual decoder wiring.

This module implements only the decoder residual/norm orchestration described
by the pinned Kimi config and reference layer. Attention and MLP/MoE operators
are injected callables; this is not a complete checkpoint decoder by itself.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence


class KimiDecoderResidualError(ValueError):
    """Invalid hidden-state geometry, residual cache, or layer ordering."""


Rows = Sequence[Sequence[float]]
Projection = Callable[[list[list[float]]], list[list[float]]]


def _finite_rows(rows: Rows, width: int, label: str) -> list[list[float]]:
    if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)) or not rows:
        raise KimiDecoderResidualError(f"{label} must be a non-empty row sequence")
    result: list[list[float]] = []
    for row_index, row in enumerate(rows):
        if (not isinstance(row, Sequence) or isinstance(row, (str, bytes))
                or len(row) != width):
            raise KimiDecoderResidualError(
                f"{label}[{row_index}] must have width {width}"
            )
        values: list[float] = []
        for value in row:
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(float(value))):
                raise KimiDecoderResidualError(f"{label} must contain finite numbers")
            values.append(float(value))
        result.append(values)
    return result


def rms_norm_rows(rows: Rows, weight: Sequence[float], eps: float = 1e-5) -> list[list[float]]:
    """Checkpoint RMSNorm: x * rsqrt(mean(x**2) + eps) * gamma."""
    if not math.isfinite(eps) or eps <= 0:
        raise KimiDecoderResidualError("RMSNorm epsilon must be positive and finite")
    gamma = [float(value) for value in weight]
    if not gamma:
        raise KimiDecoderResidualError("RMSNorm weight must be non-empty")
    if any(not math.isfinite(value) for value in gamma):
        raise KimiDecoderResidualError("RMSNorm weight must be finite")
    values = _finite_rows(rows, len(gamma), "RMSNorm input")
    output: list[list[float]] = []
    for row in values:
        inv = 1.0 / math.sqrt(math.fsum(value * value for value in row) / len(row) + eps)
        output.append([value * inv * gain for value, gain in zip(row, gamma)])
    return output


def apply_attention_residual(
    current_prefix_sum: Rows,
    block_residual: Sequence[Rows],
    norm_weight: Sequence[float],
    projection_weight: Sequence[float],
    *,
    eps: float = 1e-5,
) -> list[list[float]]:
    """Kimi _apply_attn_res: softmax-mix block anchors and current prefix sum.

    For each token, candidates are the stored block residuals followed by the
    current prefix sum. Each candidate is RMS-normalized only for scoring;
    the returned mixture is over the original, unnormalized candidate vectors.
    """
    gamma = [float(value) for value in norm_weight]
    proj = [float(value) for value in projection_weight]
    if not gamma or len(gamma) != len(proj):
        raise KimiDecoderResidualError("attention-residual norm/projection widths differ")
    if (any(not math.isfinite(value) for value in gamma)
            or any(not math.isfinite(value) for value in proj)):
        raise KimiDecoderResidualError("attention-residual weights must be finite")
    current = _finite_rows(current_prefix_sum, len(gamma), "current prefix sum")
    anchors = [
        _finite_rows(anchor, len(gamma), f"block residual {index}")
        for index, anchor in enumerate(block_residual)
    ]
    if any(len(anchor) != len(current) for anchor in anchors):
        raise KimiDecoderResidualError("block residual token count differs from current sequence")
    if not math.isfinite(eps) or eps <= 0:
        raise KimiDecoderResidualError("attention-residual epsilon must be positive and finite")

    result: list[list[float]] = []
    for token_index, current_row in enumerate(current):
        candidates = [anchor[token_index] for anchor in anchors] + [current_row]
        scores: list[float] = []
        for candidate in candidates:
            inv = 1.0 / math.sqrt(
                math.fsum(value * value for value in candidate) / len(candidate) + eps
            )
            score = math.fsum(
                (value * inv) * gain * weight
                for value, gain, weight in zip(candidate, gamma, proj)
            )
            scores.append(score)
        peak = max(scores)
        exp_scores = [math.exp(score - peak) for score in scores]
        total = math.fsum(exp_scores)
        if not math.isfinite(total) or total <= 0:
            raise KimiDecoderResidualError("attention-residual softmax denominator is invalid")
        probabilities = [value / total for value in exp_scores]
        result.append([
            math.fsum(probability * candidate[column]
                      for probability, candidate in zip(probabilities, candidates))
            for column in range(len(gamma))
        ])
    return result


@dataclass
class KimiDecoderResidualState:
    """Per-sequence block anchors, retained across the ordered 93-layer stack."""
    block_residual: list[list[list[float]]] = field(default_factory=list)
    next_layer_index: int = 0


@dataclass
class KimiDecoderBlockResidualRuntime:
    """One Kimi decoder layer's attention-residual + RMSNorm + residual shell.

    Attention callable receives pre-attention RMS-normalized rows. MLP/MoE
    callable receives post-attention-residual RMS-normalized rows. Both must
    return [time, hidden] rows. Their architecture-specific operators remain
    independent modules and are not substituted with synthetic outputs here.
    """
    hidden_size: int = 7168
    block_size: int = 12
    eps: float = 1e-5

    def __post_init__(self) -> None:
        if type(self.hidden_size) is not int or self.hidden_size < 1:
            raise KimiDecoderResidualError("hidden_size must be a positive integer")
        if type(self.block_size) is not int or self.block_size < 1:
            raise KimiDecoderResidualError("block_size must be a positive integer")
        if not math.isfinite(self.eps) or self.eps <= 0:
            raise KimiDecoderResidualError("epsilon must be positive and finite")

    def forward(
        self,
        hidden_states: Rows,
        *,
        layer_index: int,
        state: KimiDecoderResidualState,
        input_norm_weight: Sequence[float],
        self_attention_res_norm_weight: Sequence[float],
        self_attention_res_proj_weight: Sequence[float],
        post_attention_norm_weight: Sequence[float],
        mlp_res_norm_weight: Sequence[float],
        mlp_res_proj_weight: Sequence[float],
        attention: Projection,
        mlp_or_moe: Projection,
    ) -> dict[str, Any]:
        if type(layer_index) is not int or not 0 <= layer_index < 93:
            raise KimiDecoderResidualError("layer_index must be in 0..92")
        if not isinstance(state, KimiDecoderResidualState):
            raise KimiDecoderResidualError("state must be KimiDecoderResidualState")
        if state.next_layer_index != layer_index:
            raise KimiDecoderResidualError(
                f"decoder layer order violation: expected {state.next_layer_index}, got {layer_index}"
            )
        if not callable(attention) or not callable(mlp_or_moe):
            raise KimiDecoderResidualError("attention and mlp_or_moe must be callable")

        prefix_sum = _finite_rows(hidden_states, self.hidden_size, "decoder hidden states")
        token_count = len(prefix_sum)

        # Kimi reference order: apply existing block anchors, then save a new
        # anchor at layers 0, 12, 24, ... before attention is evaluated.
        if state.block_residual:
            attention_input = apply_attention_residual(
                prefix_sum, state.block_residual,
                self_attention_res_norm_weight, self_attention_res_proj_weight,
                eps=self.eps,
            )
        else:
            attention_input = [row[:] for row in prefix_sum]

        if layer_index % self.block_size == 0:
            state.block_residual.append([row[:] for row in prefix_sum])

        normalized_attention_input = rms_norm_rows(
            attention_input, input_norm_weight, self.eps
        )
        attention_output = _finite_rows(
            attention(normalized_attention_input), self.hidden_size, "attention output"
        )
        if len(attention_output) != token_count:
            raise KimiDecoderResidualError("attention output token count mismatch")

        # Attention residual branch and the separate MLP-residual mixture.
        prefix_after_attention = [
            [left + right for left, right in zip(residual, output)]
            for residual, output in zip(prefix_sum, attention_output)
        ]
        mlp_input = apply_attention_residual(
            prefix_after_attention, state.block_residual,
            mlp_res_norm_weight, mlp_res_proj_weight,
            eps=self.eps,
        )
        normalized_mlp_input = rms_norm_rows(
            mlp_input, post_attention_norm_weight, self.eps
        )
        mlp_output = _finite_rows(
            mlp_or_moe(normalized_mlp_input), self.hidden_size, "MLP/MoE output"
        )
        if len(mlp_output) != token_count:
            raise KimiDecoderResidualError("MLP/MoE output token count mismatch")

        output = [
            [left + right for left, right in zip(residual, branch)]
            for residual, branch in zip(prefix_after_attention, mlp_output)
        ]
        state.next_layer_index = layer_index + 1
        return {
            "status": "PASS_KIMI_DECODER_BLOCK_RESIDUAL_SHELL",
            "layer_index": layer_index,
            "token_count": token_count,
            "block_residual_anchor_count": len(state.block_residual),
            "output": output,
            "state": state,
            "safety": {
                "checkpoint_rmsnorm_and_attention_residual_formula": True,
                "ordered_layer_state_enforced": True,
                "attention_backend_injected": True,
                "mlp_or_moe_backend_injected": True,
                "real_checkpoint_attention_or_moe_payloads_loaded_here": False,
                "complete_decoder_layer_claimed": False,
                "full_transformer_generation": False,
            },
        }
