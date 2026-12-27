"""Per-KDA-layer recurrent state registry for streamed CPU inference.

This deliberately does not chain KDA outputs across model layers: intervening
DSA/attention, normalization, residual and MoE blocks must be executed by the
outer decoder. The registry preserves an independent recurrent/convolution
cache for each KDA layer when that layer is called with its true hidden states.
"""
from __future__ import annotations

from typing import Any, Sequence

try:
    from neurocore_kimi_kda_runtime import KimiKDAError, KimiKDAState
except ImportError:
    from .neurocore_kimi_kda_runtime import KimiKDAError, KimiKDAState


class KimiKDAStateRegistry:
    """Manage independent recurrent states keyed by the exact KDA layer index."""

    def __init__(self) -> None:
        self._states: dict[int, KimiKDAState] = {}

    def forward_chunk(
        self,
        layer_runtime: Any,
        hidden_states: Sequence[Sequence[float]],
    ) -> dict[str, Any]:
        layer_index = getattr(layer_runtime, "layer_index", None)
        if type(layer_index) is not int or layer_index < 0:
            raise KimiKDAError("layer_runtime must expose a nonnegative integer layer_index")
        forward = getattr(layer_runtime, "forward", None)
        if not callable(forward):
            raise KimiKDAError("layer_runtime must expose a callable forward method")
        prior_state = self._states.get(layer_index)
        result = forward(hidden_states, state=prior_state)
        if not isinstance(result, dict) or result.get("status") != "PASS_KIMI_KDA_MAPPED_CPU_FORWARD":
            raise KimiKDAError(f"layer {layer_index}: KDA forward returned an invalid result")
        state = result.get("state")
        if not isinstance(state, KimiKDAState):
            raise KimiKDAError(f"layer {layer_index}: KDA forward returned an invalid recurrent state")
        self._states[layer_index] = state
        return result

    def has_state(self, layer_index: int) -> bool:
        return type(layer_index) is int and layer_index in self._states

    def state_for(self, layer_index: int) -> KimiKDAState | None:
        if type(layer_index) is not int:
            raise KimiKDAError("layer_index must be an integer")
        return self._states.get(layer_index)

    def reset(self, layer_index: int | None = None) -> None:
        if layer_index is None:
            self._states.clear()
            return
        if type(layer_index) is not int or layer_index < 0:
            raise KimiKDAError("layer_index must be a nonnegative integer or None")
        self._states.pop(layer_index, None)

    def layer_indices(self) -> tuple[int, ...]:
        return tuple(sorted(self._states))
