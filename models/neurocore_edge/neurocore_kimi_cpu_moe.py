#!/usr/bin/env python3
"""CPU reference executor for explicitly routed MXFP4 expert MLPs.

This module composes LocalOnlyKimiRuntime's streamed MXFP4 matvec operator.
The caller supplies router logits (produced by an upstream router); this
module deterministically selects top-k experts, evaluates their gated MLPs,
and combines outputs by normalized selected-route weights. It does not
compute transformer attention, produce router logits, or perform full text
generation.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Any, Mapping, Protocol, Sequence


class TensorRuntime(Protocol):
    def tensor_shape(self, packed_name: str) -> list[int]: ...
    def matvec(self, packed_name: str, vector: Sequence[float]) -> list[float]: ...


class MoERuntimeError(ValueError):
    """Invalid router output, expert tensor mapping, or projection geometry."""


@dataclass(frozen=True)
class ExpertTensorKeys:
    gate: str
    up: str
    down: str

    def validate(self) -> None:
        for label, value in (("gate", self.gate), ("up", self.up), ("down", self.down)):
            if not isinstance(value, str) or not value:
                raise MoERuntimeError(f"{label} key must be a non-empty tensor key")


def topk_softmax(router_logits: Sequence[float], top_k: int) -> tuple[list[int], list[float]]:
    """Stable top-k selection; ties resolve by smaller expert ID."""
    if not isinstance(router_logits, Sequence) or isinstance(router_logits, (str, bytes)) or not router_logits:
        raise MoERuntimeError("router_logits must be a non-empty numeric sequence")
    if type(top_k) is not int or not 1 <= top_k <= len(router_logits):
        raise MoERuntimeError("top_k must be in 1..number of experts")
    logits: list[float] = []
    for item in router_logits:
        if isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(float(item)):
            raise MoERuntimeError("router logits must all be finite numbers")
        logits.append(float(item))
    expert_ids = sorted(range(len(logits)), key=lambda i: (-logits[i], i))[:top_k]
    max_logit = max(logits[i] for i in expert_ids)
    exps = [math.exp(logits[i] - max_logit) for i in expert_ids]
    denom = math.fsum(exps)
    if not math.isfinite(denom) or denom <= 0:
        raise MoERuntimeError("selected router softmax normalization failed")
    weights = [value / denom for value in exps]
    # Normalize once more against accumulated floating-point rounding.
    total = math.fsum(weights)
    weights = [value / total for value in weights]
    return expert_ids, weights


def _silu(value: float) -> float:
    if not math.isfinite(value):
        raise MoERuntimeError("non-finite value encountered in expert activation")
    if value >= 0:
        sigmoid = 1.0 / (1.0 + math.exp(-value))
    else:
        exp_value = math.exp(value)
        sigmoid = exp_value / (1.0 + exp_value)
    result = value * sigmoid
    if not math.isfinite(result):
        raise MoERuntimeError("SiLU activation overflowed")
    return result


class KimiCpuMoERuntime:
    """Compose gate/up/down expert projections over a local-only tensor runtime."""

    def __init__(
        self,
        tensor_runtime: TensorRuntime,
        expert_tensors: Mapping[int, ExpertTensorKeys | Mapping[str, str]],
        *,
        top_k: int = 16,
        projection_layout: str = "gate_up_down",
    ) -> None:
        if not isinstance(expert_tensors, Mapping) or not expert_tensors:
            raise MoERuntimeError("expert_tensors must be a non-empty expert-id mapping")
        normalized: dict[int, ExpertTensorKeys] = {}
        for expert_id, mapping in expert_tensors.items():
            if type(expert_id) is not int or expert_id < 0:
                raise MoERuntimeError("expert IDs must be nonnegative integers")
            if isinstance(mapping, ExpertTensorKeys):
                keys = mapping
            elif isinstance(mapping, Mapping):
                try:
                    keys = ExpertTensorKeys(
                        gate=mapping["gate"], up=mapping["up"], down=mapping["down"]
                    )
                except KeyError as exc:
                    raise MoERuntimeError(f"expert {expert_id}: missing {exc.args[0]} tensor key") from exc
            else:
                raise MoERuntimeError(f"expert {expert_id}: invalid tensor-key mapping")
            keys.validate()
            normalized[expert_id] = keys
        if type(top_k) is not int or not 1 <= top_k <= len(normalized):
            raise MoERuntimeError("top_k must be in 1..number of configured experts")
        if projection_layout not in {"gate_up_down", "w1_w3_w2"}:
            raise MoERuntimeError("projection_layout must be gate_up_down or w1_w3_w2")
        self.tensor_runtime = tensor_runtime
        self.expert_tensors = normalized
        self.top_k = top_k
        self.projection_layout = projection_layout

    @classmethod
    def from_tensor_catalog(
        cls,
        tensor_runtime: TensorRuntime,
        catalog: Mapping[str, Any],
        *,
        layer_index: int,
        expert_ids: Sequence[int],
        top_k: int = 16,
    ) -> "KimiCpuMoERuntime":
        """Build real map key bindings for Kimi W1/W3/W2 MXFP4 expert tensors."""
        if not isinstance(catalog, Mapping) or not isinstance(catalog.get("tensors"), Mapping):
            raise MoERuntimeError("catalog must contain a tensor record mapping")
        if type(layer_index) is not int or layer_index < 0:
            raise MoERuntimeError("layer_index must be a nonnegative integer")
        if not expert_ids or any(type(e) is not int or e < 0 for e in expert_ids):
            raise MoERuntimeError("expert_ids must contain nonnegative integers")
        all_records = catalog["tensors"]
        bindings = {}
        for expert_id in sorted(set(expert_ids)):
            found = {}
            for key, record in all_records.items():
                if not isinstance(record, Mapping):
                    continue
                if record.get("layer") != layer_index or record.get("expert") != expert_id:
                    continue
                if record.get("role") != "routed_expert":
                    continue
                if record.get("storage_kind") != "mxfp4_packed":
                    continue
                if key.endswith(".w1.weight_packed"):
                    found["gate"] = key
                elif key.endswith(".w3.weight_packed"):
                    found["up"] = key
                elif key.endswith(".w2.weight_packed"):
                    found["down"] = key
            if set(found) != {"gate", "up", "down"}:
                raise MoERuntimeError(
                    f"layer {layer_index} expert {expert_id}: expected W1/W3/W2 packed trio; found {sorted(found)}"
                )
            bindings[expert_id] = ExpertTensorKeys(**found)
        return cls(tensor_runtime, bindings, top_k=top_k, projection_layout="w1_w3_w2")

    def _shape(self, key: str, label: str) -> tuple[int, int]:
        shape = self.tensor_runtime.tensor_shape(key)
        if (not isinstance(shape, list) or len(shape) != 2
                or any(type(x) is not int or x <= 0 for x in shape)):
            raise MoERuntimeError(f"{label}: expected a rank-2 [out_features, in_features] tensor")
        return shape[0], shape[1]

    def expert_forward(self, expert_id: int, hidden_states: Sequence[float]) -> list[float]:
        """Run SiLU(gate(x)) * up(x), then down projection for one expert."""
        keys = self.expert_tensors.get(expert_id)
        if keys is None:
            raise MoERuntimeError(f"expert {expert_id} is not configured")
        gate_out, gate_in = self._shape(keys.gate, "gate projection")
        up_out, up_in = self._shape(keys.up, "up projection")
        down_out, down_in = self._shape(keys.down, "down projection")
        if gate_in != up_in:
            raise MoERuntimeError("gate/up input dimensions differ")
        if gate_out != up_out:
            raise MoERuntimeError("gate/up intermediate dimensions differ")
        if down_in != gate_out:
            raise MoERuntimeError("down input dimension does not match gated intermediate")
        if len(hidden_states) != gate_in:
            raise MoERuntimeError(
                f"hidden-state length {len(hidden_states)} != expert input dimension {gate_in}"
            )
        gate = self.tensor_runtime.matvec(keys.gate, hidden_states)
        up = self.tensor_runtime.matvec(keys.up, hidden_states)
        if len(gate) != gate_out or len(up) != up_out:
            raise MoERuntimeError("gate/up runtime output length differs from mapped tensor shape")
        intermediate = [_silu(float(g)) * float(u) for g, u in zip(gate, up)]
        output = self.tensor_runtime.matvec(keys.down, intermediate)
        if len(output) != down_out or any(not math.isfinite(float(x)) for x in output):
            raise MoERuntimeError("down projection returned invalid output")
        return [float(x) for x in output]

    def forward(
        self,
        hidden_states: Sequence[float],
        router_logits: Sequence[float],
    ) -> dict[str, Any]:
        """Select top-k experts and combine their MLP outputs."""
        if len(router_logits) <= max(self.expert_tensors):
            raise MoERuntimeError("router logits do not cover configured expert IDs")
        selected_ids, selected_weights = topk_softmax(router_logits, self.top_k)
        missing = [expert_id for expert_id in selected_ids if expert_id not in self.expert_tensors]
        if missing:
            raise MoERuntimeError(f"selected experts have no tensor mapping: {missing}")
        outputs = [
            self.expert_forward(expert_id, hidden_states)
            for expert_id in selected_ids
        ]
        output_widths = {len(item) for item in outputs}
        if len(output_widths) != 1:
            raise MoERuntimeError("selected experts return inconsistent output dimensions")
        combined = [
            math.fsum(weight * output[index]
                      for weight, output in zip(selected_weights, outputs))
            for index in range(next(iter(output_widths)))
        ]
        route_manifest = {
            "top_k": self.top_k,
            "expert_ids": selected_ids,
            "weights": selected_weights,
        }
        route_digest = hashlib.sha256(
            json.dumps(route_manifest, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        return {
            "status": "PASS_CPU_ROUTED_EXPERT_MLP",
            "output": combined,
            "routing": route_manifest,
            "routing_sha256": route_digest,
            "safety": {
                "router_logits_supplied_by_caller": True,
                "router_logits_computed_by_this_module": False,
                "decoded_weights_written_to_disk": False,
                "network_calls_by_this_module": 0,
                "full_transformer_generation": False,
            },
        }
