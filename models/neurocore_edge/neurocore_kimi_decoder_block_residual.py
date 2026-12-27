#!/usr/bin/env python3
"""CPU reference for Kimi K3.1 block Attention Residual (AttnRes).

The state follows the pinned 12-layer block schedule. Attention and MLP outputs
are separate deltas: each is accumulated into the running prefix at the next
AttnRes call, while block anchors are written before attention at layers
0, 12, 24, ... . Attention and MLP/MoE operators are injected callables; this
is not a complete decoder or text-generation runtime.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

class KimiDecoderResidualError(ValueError):
    """Invalid hidden-state geometry, residual cache, or layer ordering."""

Rows = Sequence[Sequence[float]]
Projection = Callable[[list[list[float]]], list[list[float]]]


def _finite_vector(values: Sequence[float], width: int, label: str) -> list[float]:
    if (not isinstance(values, Sequence) or isinstance(values, (str, bytes))
            or len(values) != width):
        raise KimiDecoderResidualError(f"{label} must have width {width}")
    result = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise KimiDecoderResidualError(f"{label} must contain finite numbers")
        result.append(float(value))
    return result


def _finite_rows(rows: Rows, width: int, label: str) -> list[list[float]]:
    if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)) or not rows:
        raise KimiDecoderResidualError(f"{label} must be a non-empty row sequence")
    return [_finite_vector(row, width, f"{label}[{i}]") for i, row in enumerate(rows)]


def rms_norm_rows(rows: Rows, weight: Sequence[float], eps: float = 1e-5) -> list[list[float]]:
    gamma = list(weight)
    if not gamma:
        raise KimiDecoderResidualError("RMSNorm weight must be non-empty")
    gamma = _finite_vector(gamma, len(gamma), "RMSNorm weight")
    if not math.isfinite(eps) or eps <= 0:
        raise KimiDecoderResidualError("RMSNorm epsilon must be positive and finite")
    values = _finite_rows(rows, len(gamma), "RMSNorm input")
    result = []
    for row in values:
        inv = 1.0 / math.sqrt(math.fsum(x * x for x in row) / len(row) + eps)
        result.append([x * inv * gain for x, gain in zip(row, gamma)])
    return result


def attn_residual_mix(
    prefix_sum: Rows,
    delta: Rows | None,
    block_residual: Sequence[Rows],
    *,
    num_blocks: int,
    block_write_index: int = -1,
    norm_weight: Sequence[float],
    projection_weight: Sequence[float],
    output_norm_weight: Sequence[float] | None,
    score_eps: float = 1e-5,
    output_norm_eps: float = 1e-5,
) -> tuple[list[list[float]], list[list[float]], list[list[list[float]]]]:
    """Mirror Kimi attn_res: add delta, optionally write anchor, mix sources, then norm.

    Candidate scores are computed from RMS-normalized sources multiplied by the
    learned norm vector and one-row projection. The weighted mixture itself uses
    the original unnormalized source vectors.
    """
    gamma_raw = list(norm_weight)
    if not gamma_raw:
        raise KimiDecoderResidualError("AttnRes norm weight must be non-empty")
    gamma = _finite_vector(gamma_raw, len(gamma_raw), "AttnRes norm weight")
    query = _finite_vector(projection_weight, len(gamma), "AttnRes projection weight")
    if not math.isfinite(score_eps) or score_eps <= 0:
        raise KimiDecoderResidualError("AttnRes score epsilon must be positive and finite")
    if not math.isfinite(output_norm_eps) or output_norm_eps <= 0:
        raise KimiDecoderResidualError("AttnRes output epsilon must be positive and finite")
    if type(num_blocks) is not int or num_blocks < 0 or num_blocks > len(block_residual):
        raise KimiDecoderResidualError("num_blocks exceeds the available block anchors")
    if type(block_write_index) is not int or block_write_index < -1:
        raise KimiDecoderResidualError("block_write_index must be -1 or nonnegative")

    prefix = _finite_rows(prefix_sum, len(gamma), "AttnRes prefix")
    if delta is None:
        updated_prefix = [row[:] for row in prefix]
    else:
        delta_rows = _finite_rows(delta, len(gamma), "AttnRes delta")
        if len(delta_rows) != len(prefix):
            raise KimiDecoderResidualError("AttnRes delta token count mismatch")
        updated_prefix = [
            [a + b for a, b in zip(base, add)]
            for base, add in zip(prefix, delta_rows)
        ]

    bank = [
        _finite_rows(anchor, len(gamma), f"block residual {i}")
        for i, anchor in enumerate(block_residual)
    ]
    if any(len(anchor) != len(updated_prefix) for anchor in bank):
        raise KimiDecoderResidualError("block residual token count differs from prefix")
    if block_write_index >= 0:
        if block_write_index > len(bank):
            raise KimiDecoderResidualError("block residual write would leave a bank gap")
        saved = [row[:] for row in updated_prefix]
        if block_write_index == len(bank):
            bank.append(saved)
        else:
            bank[block_write_index] = saved

    mixed = []
    for token_index, current in enumerate(updated_prefix):
        sources = [anchor[token_index] for anchor in bank[:num_blocks]] + [current]
        scores = []
        for source in sources:
            inv = 1.0 / math.sqrt(
                math.fsum(value * value for value in source) / len(source) + score_eps
            )
            scores.append(math.fsum(
                value * inv * norm_gain * query_gain
                for value, norm_gain, query_gain in zip(source, gamma, query)
            ))
        peak = max(scores)
        exps = [math.exp(score - peak) for score in scores]
        denominator = math.fsum(exps)
        if not math.isfinite(denominator) or denominator <= 0:
            raise KimiDecoderResidualError("AttnRes softmax denominator is invalid")
        probs = [value / denominator for value in exps]
        mixed.append([
            math.fsum(prob * source[column] for prob, source in zip(probs, sources))
            for column in range(len(gamma))
        ])

    if output_norm_weight is not None:
        mixed = rms_norm_rows(mixed, output_norm_weight, output_norm_eps)
    return mixed, updated_prefix, bank


@dataclass
class KimiDecoderResidualState:
    prefix_sum: list[list[float]]
    block_residual: list[list[list[float]]] = field(default_factory=list)
    next_layer_index: int = 0

    @classmethod
    def from_embeddings(cls, embeddings: Rows, hidden_size: int = 7168) -> "KimiDecoderResidualState":
        return cls(prefix_sum=_finite_rows(embeddings, hidden_size, "token embeddings"))


@dataclass(frozen=True)
class KimiDecoderLayerResidualWeights:
    input_norm: list[float]
    attention_res_norm: list[float]
    attention_res_projection: list[float]
    post_attention_norm: list[float]
    mlp_res_norm: list[float]
    mlp_res_projection: list[float]


@dataclass(frozen=True)
class KimiDecoderFinalResidualWeights:
    output_res_norm: list[float]
    output_res_projection: list[float]
    model_norm: list[float]


def _mapped_weight(
    runtime: Any, catalog: Mapping[str, Any], name: str,
    *, shape: list[int], role: str,
) -> list[float]:
    tensors = catalog.get("tensors")
    row = tensors.get(name) if isinstance(tensors, Mapping) else None
    if (not isinstance(row, Mapping) or row.get("name") != name
            or row.get("shape") != shape or row.get("dtype") != "BF16"
            or row.get("storage_kind") != "native" or row.get("role") != role
            or row.get("expert") is not None):
        raise KimiDecoderResidualError(f"{name}: pinned tensor metadata mismatch")
    return _finite_vector(runtime.native_tensor_values(name), math.prod(shape), name)


def load_layer_residual_weights(
    runtime: Any, catalog: Mapping[str, Any], *,
    layer_index: int, hidden_size: int = 7168,
) -> KimiDecoderLayerResidualWeights:
    if (catalog.get("model_id") != "moonshotai/Kimi-K3.1-Pro"
            or catalog.get("revision") != "c51ef0766d2cef8b78c972f97710245f9866c939"):
        raise KimiDecoderResidualError("tensor map is not the pinned Kimi K3.1 Pro revision")
    if type(layer_index) is not int or not 0 <= layer_index < 93:
        raise KimiDecoderResidualError("layer_index must be in 0..92")
    p = f"language_model.model.layers.{layer_index}."
    return KimiDecoderLayerResidualWeights(
        input_norm=_mapped_weight(runtime, catalog, p + "input_layernorm.weight", shape=[hidden_size], role="normalization"),
        attention_res_norm=_mapped_weight(runtime, catalog, p + "self_attention_res_norm.weight", shape=[hidden_size], role="attention"),
        attention_res_projection=_mapped_weight(runtime, catalog, p + "self_attention_res_proj.weight", shape=[1, hidden_size], role="attention"),
        post_attention_norm=_mapped_weight(runtime, catalog, p + "post_attention_layernorm.weight", shape=[hidden_size], role="attention"),
        mlp_res_norm=_mapped_weight(runtime, catalog, p + "mlp_res_norm.weight", shape=[hidden_size], role="normalization"),
        mlp_res_projection=_mapped_weight(runtime, catalog, p + "mlp_res_proj.weight", shape=[1, hidden_size], role="residual_projection"),
    )


def load_final_residual_weights(
    runtime: Any, catalog: Mapping[str, Any], *, hidden_size: int = 7168,
) -> KimiDecoderFinalResidualWeights:
    if (catalog.get("model_id") != "moonshotai/Kimi-K3.1-Pro"
            or catalog.get("revision") != "c51ef0766d2cef8b78c972f97710245f9866c939"):
        raise KimiDecoderResidualError("tensor map is not the pinned Kimi K3.1 Pro revision")
    return KimiDecoderFinalResidualWeights(
        output_res_norm=_mapped_weight(runtime, catalog, "language_model.model.output_attn_res_norm.weight", shape=[hidden_size], role="normalization"),
        output_res_projection=_mapped_weight(runtime, catalog, "language_model.model.output_attn_res_proj.weight", shape=[1, hidden_size], role="residual_projection"),
        model_norm=_mapped_weight(runtime, catalog, "language_model.model.norm.weight", shape=[hidden_size], role="normalization"),
    )


@dataclass
class KimiDecoderBlockResidualRuntime:
    hidden_size: int = 7168
    block_size: int = 12
    layer_count: int = 93
    eps: float = 1e-5

    def __post_init__(self) -> None:
        for label, value in (("hidden_size", self.hidden_size), ("block_size", self.block_size), ("layer_count", self.layer_count)):
            if type(value) is not int or value < 1:
                raise KimiDecoderResidualError(f"{label} must be a positive integer")
        if not math.isfinite(self.eps) or self.eps <= 0:
            raise KimiDecoderResidualError("epsilon must be positive and finite")

    def forward(
        self,
        pending_mlp_delta: Rows | None,
        *,
        layer_index: int,
        state: KimiDecoderResidualState,
        weights: KimiDecoderLayerResidualWeights,
        attention: Projection,
        mlp_or_moe: Projection,
    ) -> dict[str, Any]:
        if type(layer_index) is not int or not 0 <= layer_index < self.layer_count:
            raise KimiDecoderResidualError("layer_index is outside the configured decoder")
        if not isinstance(state, KimiDecoderResidualState):
            raise KimiDecoderResidualError("state must be KimiDecoderResidualState")
        if state.next_layer_index != layer_index:
            raise KimiDecoderResidualError(
                f"decoder order violation: expected layer {state.next_layer_index}, got {layer_index}"
            )
        if layer_index == 0 and pending_mlp_delta is not None:
            raise KimiDecoderResidualError("layer 0 must start with no pending MLP delta")
        if layer_index > 0 and pending_mlp_delta is None:
            raise KimiDecoderResidualError("later layers require the previous layer MLP delta")
        if not callable(attention) or not callable(mlp_or_moe):
            raise KimiDecoderResidualError("attention and mlp_or_moe must be callable")

        prefix = _finite_rows(state.prefix_sum, self.hidden_size, "persistent prefix sum")
        token_count = len(prefix)
        prev_valid_blocks = (layer_index + self.block_size - 1) // self.block_size
        boundary = layer_index % self.block_size == 0
        write_index = layer_index // self.block_size if boundary else -1

        normalized_attention, prefix_after_pre, anchors = attn_residual_mix(
            prefix, pending_mlp_delta, state.block_residual,
            num_blocks=prev_valid_blocks, block_write_index=write_index,
            norm_weight=weights.attention_res_norm,
            projection_weight=weights.attention_res_projection,
            output_norm_weight=weights.input_norm,
            score_eps=self.eps, output_norm_eps=self.eps,
        )
        attention_delta = _finite_rows(
            attention(normalized_attention), self.hidden_size, "attention delta"
        )
        if len(attention_delta) != token_count:
            raise KimiDecoderResidualError("attention output token count mismatch")

        if boundary:
            # Kimi starts a new residual block with this layer's attention output.
            post_prefix, post_delta = attention_delta, None
            mlp_num_blocks = prev_valid_blocks + 1
            next_prefix_sum = attention_delta
        else:
            # Non-boundary layers keep the block prefix fixed. Their attention
            # output is a one-call delta for MLP AttnRes, not a mutation of the
            # persistent prefix. The current layer's MLP output is returned as
            # the pending delta for the next layer's pre-attention AttnRes.
            post_prefix, post_delta = prefix, attention_delta
            mlp_num_blocks = prev_valid_blocks
            next_prefix_sum = prefix

        normalized_mlp, _prefix_after_post, anchors = attn_residual_mix(
            post_prefix, post_delta, anchors,
            num_blocks=mlp_num_blocks, block_write_index=-1,
            norm_weight=weights.mlp_res_norm,
            projection_weight=weights.mlp_res_projection,
            output_norm_weight=weights.post_attention_norm,
            score_eps=self.eps, output_norm_eps=self.eps,
        )
        mlp_delta = _finite_rows(
            mlp_or_moe(normalized_mlp), self.hidden_size, "MLP/MoE delta"
        )
        if len(mlp_delta) != token_count:
            raise KimiDecoderResidualError("MLP/MoE output token count mismatch")

        state.prefix_sum = [row[:] for row in next_prefix_sum]
        state.block_residual = anchors
        state.next_layer_index = layer_index + 1
        return {
            "status": "PASS_KIMI_DECODER_ATTNRES_LAYER",
            "layer_index": layer_index,
            "token_count": token_count,
            "block_boundary": boundary,
            "block_residual_anchor_count": len(anchors),
            "prefix_sum": [row[:] for row in state.prefix_sum],
            "pending_mlp_delta": mlp_delta,
            "state": state,
            "safety": {
                "attn_res_prefix_delta_semantics": True,
                "block_anchor_written_before_attention": True,
                "boundary_prefix_reset_to_attention_delta": boundary,
                "mlp_output_kept_as_pending_delta": True,
                "attention_backend_injected": True,
                "mlp_or_moe_backend_injected": True,
                "real_attention_or_moe_weights_executed_here": False,
                "complete_decoder_layer_claimed": False,
                "full_transformer_generation": False,
            },
        }

    def finalize(
        self,
        pending_mlp_delta: Rows,
        *,
        state: KimiDecoderResidualState,
        weights: KimiDecoderFinalResidualWeights,
    ) -> dict[str, Any]:
        if state.next_layer_index != self.layer_count:
            raise KimiDecoderResidualError(
                f"cannot finalize before all layers: next layer is {state.next_layer_index}"
            )
        expected_blocks = (self.layer_count + self.block_size - 1) // self.block_size
        if len(state.block_residual) != expected_blocks:
            raise KimiDecoderResidualError(
                f"expected {expected_blocks} block anchors, found {len(state.block_residual)}"
            )
        mixed, updated_prefix, _ = attn_residual_mix(
            state.prefix_sum, pending_mlp_delta, state.block_residual,
            num_blocks=expected_blocks, block_write_index=-1,
            norm_weight=weights.output_res_norm,
            projection_weight=weights.output_res_projection,
            output_norm_weight=weights.model_norm,
            score_eps=self.eps, output_norm_eps=self.eps,
        )
        return {
            "status": "PASS_KIMI_DECODER_FINAL_ATTNRES",
            "layer_count": self.layer_count,
            "block_anchor_count": expected_blocks,
            "output": mixed,
            "updated_prefix_sum": updated_prefix,
            "safety": {
                "model_output_attn_res_projection_applied": True,
                "final_model_norm_applied": True,
                "full_decoder_generation_claimed": False,
            },
        }
