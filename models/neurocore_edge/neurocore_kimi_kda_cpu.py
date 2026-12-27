"""Reference CPU operators for Kimi KDA (delta-rule) linear attention.

This module is a tested math/reference implementation, not a complete Kimi
layer. It deliberately accepts already projected q/k/v and gates. Checkpoint
projection loading, learned short-convolution weight execution, layer norms,
residual paths and full model token generation are separate integration work.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence


class KDAError(ValueError):
    """Invalid KDA tensor geometry or numerical input."""


def _finite_vector(values: Sequence[float], name: str, expected: int | None = None) -> list[float]:
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
        raise KDAError(f"{name} must be a numeric sequence")
    if expected is not None and len(values) != expected:
        raise KDAError(f"{name} width {len(values)} != expected {expected}")
    result = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise KDAError(f"{name} must contain finite numeric values")
        result.append(float(value))
    return result


def causal_depthwise_conv1d(
    sequence: Sequence[Sequence[float]],
    weights: Sequence[Sequence[float]],
    *,
    bias: Sequence[float] | None = None,
    state: Sequence[Sequence[float]] | None = None,
    activation: str = "silu",
) -> tuple[list[list[float]], list[list[float]]]:
    """Causal per-channel convolution over [time, channels] with explicit history.

    weights layout is [channels, kernel]; state is [channels, kernel-1].
    The newest sample is multiplied by weights[channel][-1]. This explicit
    layout makes streaming and offline reference results easy to compare.
    """
    if not sequence:
        raise KDAError("sequence must contain at least one timestep")
    channels = len(sequence[0])
    if channels < 1 or any(len(row) != channels for row in sequence):
        raise KDAError("sequence must have a stable nonzero channel width")
    if len(weights) != channels or not weights or not weights[0]:
        raise KDAError("convolution weights must be [channels, kernel]")
    kernel = len(weights[0])
    if any(len(row) != kernel for row in weights):
        raise KDAError("convolution weights must have a stable kernel width")
    x = [_finite_vector(row, "sequence row", channels) for row in sequence]
    w = [_finite_vector(row, "weight row", kernel) for row in weights]
    b = [0.0] * channels if bias is None else _finite_vector(bias, "bias", channels)
    history = ([[0.0] * (kernel - 1) for _ in range(channels)] if state is None
               else [_finite_vector(row, "conv state", kernel - 1) for row in state])
    if len(history) != channels:
        raise KDAError("conv state channel count mismatch")
    output = []
    for timestep in x:
        row_out = []
        for channel in range(channels):
            window = history[channel] + [timestep[channel]]
            value = math.fsum(a * c for a, c in zip(w[channel], window)) + b[channel]
            if activation == "silu":
                value = value / (1.0 + math.exp(-max(-80.0, min(80.0, value))))
            elif activation == "identity":
                pass
            else:
                raise KDAError(f"unsupported convolution activation: {activation}")
            row_out.append(value)
            history[channel] = window[1:]
        output.append(row_out)
    return output, history


@dataclass
class KDAState:
    """Per-head recurrent matrix state, stored as [head, key_dim, value_dim]."""
    values: list[list[list[float]]]

    @classmethod
    def zeros(cls, heads: int, key_dim: int, value_dim: int) -> "KDAState":
        if min(heads, key_dim, value_dim) < 1:
            raise KDAError("state dimensions must be positive")
        return cls([[[0.0] * value_dim for _ in range(key_dim)] for _ in range(heads)])

    def validate(self, heads: int, key_dim: int, value_dim: int) -> None:
        if len(self.values) != heads:
            raise KDAError("KDA state head count mismatch")
        for matrix in self.values:
            if len(matrix) != key_dim or any(len(row) != value_dim for row in matrix):
                raise KDAError("KDA state matrix shape mismatch")
            for row in matrix:
                _finite_vector(row, "KDA state row", value_dim)


def kda_delta_rule_step(
    query: Sequence[Sequence[float]],
    key: Sequence[Sequence[float]],
    value: Sequence[Sequence[float]],
    beta: Sequence[float],
    log_decay: Sequence[Sequence[float]],
    state: KDAState,
    *,
    scale: float | None = None,
) -> tuple[list[list[float]], KDAState]:
    """One token KDA delta-rule step for heads with shared key/value dimensions.

    Per head, with state S laid out [key_dim, value_dim]:
      S[i,:] <- exp(log_decay[i]) * S[i,:]  (per-key-dimension decay)
      residual <- v - k^T S
      S <- S + beta * k outer residual
      output <- (q * scale)^T S

    The gate width is key_dim, not value_dim. Inputs q/k are L2-normalized
    upstream; log_decay is already transformed by the checkpoint decay path.
    """
    heads = len(query)
    if heads < 1 or len(key) != heads or len(value) != heads or len(beta) != heads or len(log_decay) != heads:
        raise KDAError("query/key/value/gate head counts must match and be nonzero")
    key_dim, value_dim = len(query[0]), len(value[0])
    if key_dim < 1 or value_dim < 1:
        raise KDAError("query/key/value dimensions must be positive")
    q = [_finite_vector(row, "query head", key_dim) for row in query]
    k = [_finite_vector(row, "key head", key_dim) for row in key]
    v = [_finite_vector(row, "value head", value_dim) for row in value]
    b = _finite_vector(beta, "beta", heads)
    decay = [_finite_vector(row, "log_decay head", key_dim) for row in log_decay]
    state.validate(heads, key_dim, value_dim)
    q_scale = 1.0 / math.sqrt(key_dim) if scale is None else float(scale)
    if not math.isfinite(q_scale):
        raise KDAError("query scale must be finite")
    outputs = []
    next_state = []
    for h in range(heads):
        if not 0.0 <= b[h] <= 1.0:
            raise KDAError("beta gate must be in [0,1]")
        matrix = state.values[h]
        decayed = [
            [matrix[i][j] * math.exp(max(-80.0, min(0.0, decay[h][i])))
             for j in range(value_dim)]
            for i in range(key_dim)
        ]
        prediction = [
            math.fsum(k[h][i] * decayed[i][j] for i in range(key_dim))
            for j in range(value_dim)
        ]
        residual = [v[h][j] - prediction[j] for j in range(value_dim)]
        updated = [
            [decayed[i][j] + b[h] * k[h][i] * residual[j]
             for j in range(value_dim)]
            for i in range(key_dim)
        ]
        out = [
            math.fsum(q[h][i] * q_scale * updated[i][j] for i in range(key_dim))
            for j in range(value_dim)
        ]
        if any(not math.isfinite(x) for x in out):
            raise KDAError("KDA output contains non-finite values")
        outputs.append(out)
        next_state.append(updated)
    return outputs, KDAState(next_state)


def kda_delta_rule_sequence(
    query: Sequence[Sequence[Sequence[float]]],
    key: Sequence[Sequence[Sequence[float]]],
    value: Sequence[Sequence[Sequence[float]]],
    beta: Sequence[Sequence[float]],
    log_decay: Sequence[Sequence[Sequence[float]]],
    state: KDAState,
    *,
    scale: float | None = None,
) -> tuple[list[list[list[float]]], KDAState]:
    """Run causal KDA over time; input layout is [time, head, dimension]."""
    if not query or len(query) != len(key) or len(query) != len(value):
        raise KDAError("q/k/v sequences must have equal nonzero timestep counts")
    if len(beta) != len(query) or len(log_decay) != len(query):
        raise KDAError("beta and decay sequences must match q/k/v time length")
    outputs = []
    current = state
    for t in range(len(query)):
        out, current = kda_delta_rule_step(
            query[t], key[t], value[t], beta[t], log_decay[t], current, scale=scale
        )
        outputs.append(out)
    return outputs, current
