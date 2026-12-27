"""Mapped CPU execution path for Kimi KDA linear attention.

This adapter binds the exact KDA projection keys from a pinned Kimi tensor map
and composes the local sparse-payload runtime with the reference CPU recurrence.
It executes one unbatched token sequence. It does not implement decoder-layer
residuals, MoE, DSA layers, embedding lookup, or autoregressive generation.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

try:
    from neurocore_kimi_kda_cpu import (
        KDAError, KDAState, causal_depthwise_conv1d, kda_delta_rule_sequence,
    )
except ImportError:
    from .neurocore_kimi_kda_cpu import (
        KDAError, KDAState, causal_depthwise_conv1d, kda_delta_rule_sequence,
    )


class KimiKDAError(ValueError):
    """Invalid Kimi KDA map, projection geometry, or runtime tensor."""


@dataclass(frozen=True)
class KimiKDATensorKeys:
    q_proj: str
    k_proj: str
    v_proj: str
    q_conv: str
    k_conv: str
    v_conv: str
    f_a_proj: str
    f_b_proj: str
    b_proj: str
    A_log: str
    dt_bias: str
    g_proj: str
    o_norm: str
    o_proj: str


@dataclass
class KimiKDAState:
    """Recurrent attention state plus the three short-convolution histories."""
    recurrent: KDAState
    q_conv: list[list[float]]
    k_conv: list[list[float]]
    v_conv: list[list[float]]


class KimiKDAProjectionRuntime:
    """Run one mapped Kimi KDA layer through local native CPU tensor operators."""

    def __init__(
        self,
        tensor_runtime: Any,
        keys: KimiKDATensorKeys,
        *,
        layer_index: int,
        hidden_size: int = 7168,
        num_heads: int = 96,
        head_dim: int = 128,
        conv_kernel_size: int = 4,
        gate_lower_bound: float = -5.0,
        rms_norm_eps: float = 1e-5,
        qk_norm_eps: float = 1e-6,
    ) -> None:
        for label, value in (
            ("layer_index", layer_index), ("hidden_size", hidden_size),
            ("num_heads", num_heads), ("head_dim", head_dim),
            ("conv_kernel_size", conv_kernel_size),
        ):
            if type(value) is not int or value < (0 if label == "layer_index" else 1):
                raise KimiKDAError(f"{label} has an invalid integer value")
        if not math.isfinite(gate_lower_bound) or not -5.0 <= gate_lower_bound < 0.0:
            raise KimiKDAError("Kimi safe gate lower bound must be in [-5,0)")
        if not math.isfinite(rms_norm_eps) or rms_norm_eps <= 0:
            raise KimiKDAError("rms_norm_eps must be positive and finite")
        if not math.isfinite(qk_norm_eps) or qk_norm_eps <= 0:
            raise KimiKDAError("qk_norm_eps must be positive and finite")
        self.tensor_runtime = tensor_runtime
        self.keys = keys
        self.layer_index = layer_index
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.projection_size = num_heads * head_dim
        self.conv_kernel_size = conv_kernel_size
        self.gate_lower_bound = float(gate_lower_bound)
        self.rms_norm_eps = float(rms_norm_eps)
        self.qk_norm_eps = float(qk_norm_eps)
        self._validate_runtime_shapes()

    def _validate_runtime_shapes(self) -> None:
        expected = (
            (self.keys.q_proj, [self.projection_size, self.hidden_size]),
            (self.keys.k_proj, [self.projection_size, self.hidden_size]),
            (self.keys.v_proj, [self.projection_size, self.hidden_size]),
            (self.keys.q_conv, [self.projection_size, 1, self.conv_kernel_size]),
            (self.keys.k_conv, [self.projection_size, 1, self.conv_kernel_size]),
            (self.keys.v_conv, [self.projection_size, 1, self.conv_kernel_size]),
            (self.keys.f_a_proj, [self.head_dim, self.hidden_size]),
            (self.keys.f_b_proj, [self.projection_size, self.head_dim]),
            (self.keys.b_proj, [self.num_heads, self.hidden_size]),
            (self.keys.A_log, [self.head_dim]),
            (self.keys.dt_bias, [self.projection_size]),
            (self.keys.g_proj, [self.projection_size, self.hidden_size]),
            (self.keys.o_norm, [self.head_dim]),
            (self.keys.o_proj, [self.hidden_size, self.projection_size]),
        )
        for key, wanted in expected:
            try:
                actual = self.tensor_runtime.native_tensor_shape(key)
            except Exception as exc:
                raise KimiKDAError(f"{key}: cannot read mapped tensor shape") from exc
            if actual != wanted:
                raise KimiKDAError(f"{key}: mapped shape {actual} != expected {wanted}")

    @classmethod
    def from_tensor_catalog(
        cls,
        tensor_runtime: Any,
        catalog: Mapping[str, Any],
        *,
        layer_index: int,
        hidden_size: int = 7168,
        num_heads: int = 96,
        head_dim: int = 128,
        conv_kernel_size: int = 4,
        gate_lower_bound: float = -5.0,
        rms_norm_eps: float = 1e-5,
    ) -> "KimiKDAProjectionRuntime":
        if not isinstance(catalog, Mapping) or not isinstance(catalog.get("tensors"), Mapping):
            raise KimiKDAError("catalog must contain tensor records")
        if type(layer_index) is not int or layer_index < 0:
            raise KimiKDAError("layer_index must be a nonnegative integer")
        projection_size = num_heads * head_dim
        root = f"language_model.model.layers.{layer_index}.self_attn"
        keys = KimiKDATensorKeys(
            q_proj=f"{root}.q_proj.weight",
            k_proj=f"{root}.k_proj.weight",
            v_proj=f"{root}.v_proj.weight",
            q_conv=f"{root}.q_conv1d.weight",
            k_conv=f"{root}.k_conv1d.weight",
            v_conv=f"{root}.v_conv1d.weight",
            f_a_proj=f"{root}.f_a_proj.weight",
            f_b_proj=f"{root}.f_b_proj.weight",
            b_proj=f"{root}.b_proj.weight",
            A_log=f"{root}.A_log",
            dt_bias=f"{root}.dt_bias",
            g_proj=f"{root}.g_proj.weight",
            o_norm=f"{root}.o_norm.weight",
            o_proj=f"{root}.o_proj.weight",
        )
        expected = (
            (keys.q_proj, "BF16", [projection_size, hidden_size]),
            (keys.k_proj, "BF16", [projection_size, hidden_size]),
            (keys.v_proj, "BF16", [projection_size, hidden_size]),
            (keys.q_conv, "F32", [projection_size, 1, conv_kernel_size]),
            (keys.k_conv, "F32", [projection_size, 1, conv_kernel_size]),
            (keys.v_conv, "F32", [projection_size, 1, conv_kernel_size]),
            (keys.f_a_proj, "BF16", [head_dim, hidden_size]),
            (keys.f_b_proj, "BF16", [projection_size, head_dim]),
            (keys.b_proj, "BF16", [num_heads, hidden_size]),
            (keys.A_log, "F32", [head_dim]),
            (keys.dt_bias, "F32", [projection_size]),
            (keys.g_proj, "BF16", [projection_size, hidden_size]),
            (keys.o_norm, "F32", [head_dim]),
            (keys.o_proj, "BF16", [hidden_size, projection_size]),
        )
        records = catalog["tensors"]
        for key, dtype, shape in expected:
            row = records.get(key)
            if not isinstance(row, Mapping):
                raise KimiKDAError(f"required Kimi KDA tensor missing: {key}")
            if (row.get("name") != key or row.get("layer") != layer_index
                    or row.get("role") != "attention"
                    or row.get("storage_kind") != "native"
                    or row.get("dtype") != dtype or row.get("shape") != shape):
                raise KimiKDAError(f"{key}: catalog role/dtype/shape metadata mismatch")
        return cls(
            tensor_runtime, keys, layer_index=layer_index, hidden_size=hidden_size,
            num_heads=num_heads, head_dim=head_dim,
            conv_kernel_size=conv_kernel_size,
            gate_lower_bound=gate_lower_bound, rms_norm_eps=rms_norm_eps,
        )

    @staticmethod
    def _sigmoid(value: float) -> float:
        if not math.isfinite(value):
            raise KimiKDAError("gate projection contains non-finite values")
        value = max(-80.0, min(80.0, value))
        return 1.0 / (1.0 + math.exp(-value))

    def _matrix(self, key: str, sequence: Sequence[Sequence[float]]) -> list[list[float]]:
        output = self.tensor_runtime.native_matmul(key, sequence)
        if (not isinstance(output, list) or len(output) != len(sequence)
                or any(not isinstance(row, list) or len(row) != self.tensor_runtime.native_tensor_shape(key)[0]
                       for row in output)):
            raise KimiKDAError(f"{key}: native batched projection returned an invalid shape")
        if any(not math.isfinite(float(value)) for row in output for value in row):
            raise KimiKDAError(f"{key}: native batched projection returned non-finite values")
        return [[float(value) for value in row] for row in output]

    def _vector(self, key: str, width: int) -> list[float]:
        values = self.tensor_runtime.native_tensor_values(key)
        if len(values) != width or any(not math.isfinite(float(x)) for x in values):
            raise KimiKDAError(f"{key}: native parameter vector has invalid width/values")
        return [float(x) for x in values]

    @staticmethod
    def _conv_weights(values: Sequence[float], channels: int, kernel: int) -> list[list[float]]:
        if len(values) != channels * kernel:
            raise KimiKDAError("depthwise convolution weight payload size mismatch")
        return [[float(values[c * kernel + i]) for i in range(kernel)]
                for c in range(channels)]

    def initial_state(self) -> KimiKDAState:
        history = self.conv_kernel_size - 1
        return KimiKDAState(
            recurrent=KDAState.zeros(self.num_heads, self.head_dim, self.head_dim),
            q_conv=[[0.0] * history for _ in range(self.projection_size)],
            k_conv=[[0.0] * history for _ in range(self.projection_size)],
            v_conv=[[0.0] * history for _ in range(self.projection_size)],
        )

    def forward(
        self,
        hidden_states: Sequence[Sequence[float]],
        state: KimiKDAState | None = None,
    ) -> dict[str, Any]:
        """Run mapped KDA on one sequence and return output plus reusable state."""
        if not isinstance(hidden_states, Sequence) or isinstance(hidden_states, (str, bytes)) or not hidden_states:
            raise KimiKDAError("hidden_states must be a non-empty [time, hidden] sequence")
        inputs: list[list[float]] = []
        for row in hidden_states:
            if not isinstance(row, Sequence) or isinstance(row, (str, bytes)) or len(row) != self.hidden_size:
                raise KimiKDAError(f"each hidden state must have width {self.hidden_size}")
            values = []
            for item in row:
                if isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(float(item)):
                    raise KimiKDAError("hidden states must contain finite numbers")
                values.append(float(item))
            inputs.append(values)
        current = self.initial_state() if state is None else state
        if not isinstance(current, KimiKDAState):
            raise KimiKDAError("state must be a KimiKDAState instance")
        # Validate recurrent and convolution cache shapes before using them.
        current.recurrent.validate(self.num_heads, self.head_dim, self.head_dim)
        for name, cache in (("q", current.q_conv), ("k", current.k_conv), ("v", current.v_conv)):
            if len(cache) != self.projection_size or any(len(row) != self.conv_kernel_size - 1 for row in cache):
                raise KimiKDAError(f"{name} convolution cache shape mismatch")

        q_proj = self._matrix(self.keys.q_proj, inputs)
        k_proj = self._matrix(self.keys.k_proj, inputs)
        v_proj = self._matrix(self.keys.v_proj, inputs)
        q_weights = self._conv_weights(
            self._vector(self.keys.q_conv, self.projection_size * self.conv_kernel_size),
            self.projection_size, self.conv_kernel_size,
        )
        k_weights = self._conv_weights(
            self._vector(self.keys.k_conv, self.projection_size * self.conv_kernel_size),
            self.projection_size, self.conv_kernel_size,
        )
        v_weights = self._conv_weights(
            self._vector(self.keys.v_conv, self.projection_size * self.conv_kernel_size),
            self.projection_size, self.conv_kernel_size,
        )
        q_conv, q_cache = causal_depthwise_conv1d(q_proj, q_weights, state=current.q_conv, activation="silu")
        k_conv, k_cache = causal_depthwise_conv1d(k_proj, k_weights, state=current.k_conv, activation="silu")
        v_conv, v_cache = causal_depthwise_conv1d(v_proj, v_weights, state=current.v_conv, activation="silu")

        fa = self._matrix(self.keys.f_a_proj, inputs)
        decay_raw = self._matrix(self.keys.f_b_proj, fa)
        beta_raw = self._matrix(self.keys.b_proj, inputs)
        output_gate_raw = self._matrix(self.keys.g_proj, inputs)
        a_log = self._vector(self.keys.A_log, self.head_dim)
        dt_bias = self._vector(self.keys.dt_bias, self.projection_size)
        norm_weight = self._vector(self.keys.o_norm, self.head_dim)

        q_heads, k_heads, v_heads = [], [], []
        beta_heads, decay_heads = [], []
        for t in range(len(inputs)):
            q_row = q_conv[t]
            k_row = k_conv[t]
            v_row = v_conv[t]
            q_tokens, k_tokens, v_tokens = [], [], []
            beta_tokens, decay_tokens = [], []
            for head in range(self.num_heads):
                begin = head * self.head_dim
                q_vec = q_row[begin:begin + self.head_dim]
                k_vec = k_row[begin:begin + self.head_dim]
                q_norm = math.sqrt(math.fsum(x * x for x in q_vec) + self.qk_norm_eps)
                k_norm = math.sqrt(math.fsum(x * x for x in k_vec) + self.qk_norm_eps)
                q_tokens.append([x / q_norm for x in q_vec])
                k_tokens.append([x / k_norm for x in k_vec])
                v_tokens.append(v_row[begin:begin + self.head_dim])
                beta_tokens.append(self._sigmoid(beta_raw[t][head]))
                gates = []
                for dim in range(self.head_dim):
                    index = begin + dim
                    exponent = math.exp(max(-80.0, min(80.0, a_log[dim])))
                    gates.append(
                        self.gate_lower_bound
                        * self._sigmoid(exponent * (decay_raw[t][index] + dt_bias[index]))
                    )
                decay_tokens.append(gates)
            q_heads.append(q_tokens)
            k_heads.append(k_tokens)
            v_heads.append(v_tokens)
            beta_heads.append(beta_tokens)
            decay_heads.append(decay_tokens)

        recurrence_output, recurrent_state = kda_delta_rule_sequence(
            q_heads, k_heads, v_heads, beta_heads, decay_heads,
            current.recurrent, scale=self.head_dim ** -0.5,
        )

        gated_rows = []
        for t, head_rows in enumerate(recurrence_output):
            merged = []
            for head in range(self.num_heads):
                begin = head * self.head_dim
                gate_values = output_gate_raw[t][begin:begin + self.head_dim]
                values = head_rows[head]
                rms = math.sqrt(
                    math.fsum(value * value for value in values) / self.head_dim
                    + self.rms_norm_eps
                )
                merged.extend(
                    (values[i] / rms) * norm_weight[i] * self._sigmoid(gate_values[i])
                    for i in range(self.head_dim)
                )
            gated_rows.append(merged)
        output = self._matrix(self.keys.o_proj, gated_rows)
        new_state = KimiKDAState(
            recurrent=recurrent_state, q_conv=q_cache, k_conv=k_cache, v_conv=v_cache,
        )
        return {
            "status": "PASS_KIMI_KDA_MAPPED_CPU_FORWARD",
            "layer_index": self.layer_index,
            "output": output,
            "state": new_state,
            "safety": {
                "all_projection_weights_from_local_tensor_runtime": True,
                "qkv_causal_depthwise_conv_included": True,
                "qk_l2_normalization_included": True,
                "decay_A_log_dt_bias_gate_included": True,
                "beta_sigmoid_included": True,
                "recurrent_delta_rule_included": True,
                "output_gated_rmsnorm_included": True,
                "output_projection_included": True,
                "network_calls_by_runtime": 0,
                "decoded_weights_written_to_disk": 0,
                "full_decoder_layer": False,
                "full_transformer_generation": False,
            },
        }
