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


def _situ_mul(gate: float, up: float, beta: float = 4.0,
              linear_beta: float | None = 25.0) -> float:
    """Kimi SituAndMul: beta*tanh(gate/beta)*sigmoid(gate) times up transform."""
    if not all(math.isfinite(x) for x in (gate, up, beta)):
        raise MoERuntimeError("non-finite value encountered in SiTU activation")
    if beta <= 0 or (linear_beta is not None and
                     (not math.isfinite(linear_beta) or linear_beta <= 0)):
        raise MoERuntimeError("SiTU beta values must be positive and finite")
    gate_act = beta * math.tanh(gate / beta)
    if gate >= 0:
        sigmoid = 1.0 / (1.0 + math.exp(-gate))
    else:
        exp_value = math.exp(gate)
        sigmoid = exp_value / (1.0 + exp_value)
    up_act = up if linear_beta is None else linear_beta * math.tanh(up / linear_beta)
    result = gate_act * sigmoid * up_act
    if not math.isfinite(result):
        raise MoERuntimeError("SiTU activation produced a non-finite value")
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

    def expert_forward(
        self, expert_id: int, hidden_states: Sequence[float], *,
        activation: str = "silu", situ_beta: float = 4.0,
        situ_linear_beta: float | None = 25.0,
    ) -> list[float]:
        """Run one expert MLP using legacy SiLU or Kimi's SiTU-GLU activation."""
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
        if activation == "silu":
            intermediate = [_silu(float(g)) * float(u) for g, u in zip(gate, up)]
        elif activation == "situ":
            intermediate = [
                _situ_mul(float(g), float(u), situ_beta, situ_linear_beta)
                for g, u in zip(gate, up)
            ]
        else:
            raise MoERuntimeError("activation must be 'silu' or 'situ'")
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


@dataclass(frozen=True)
class KimiLocalLayerKeys:
    router_weight: str
    correction_bias: str
    latent_down: str
    latent_up: str
    routed_norm: str | None = None
    shared_gate: str | None = None
    shared_up: str | None = None
    shared_down: str | None = None


def _route_kimi_local_tensors(
    tensor_runtime: Any,
    keys: KimiLocalLayerKeys,
    hidden_states: Sequence[float],
    *,
    num_experts: int,
    hidden_size: int,
    top_k: int,
    renormalize: bool,
    routed_scaling_factor: float,
) -> dict[str, Any]:
    if len(hidden_states) != hidden_size:
        raise MoERuntimeError(
            f"hidden-state length {len(hidden_states)} != Kimi hidden size {hidden_size}"
        )
    if type(top_k) is not int or not 1 <= top_k <= num_experts:
        raise MoERuntimeError("top_k must be within the Kimi expert count")
    if not math.isfinite(float(routed_scaling_factor)):
        raise MoERuntimeError("routed_scaling_factor must be finite")
    logits = tensor_runtime.native_matvec(keys.router_weight, hidden_states)
    correction = tensor_runtime.native_vector(keys.correction_bias)
    if len(logits) != num_experts or len(correction) != num_experts:
        raise MoERuntimeError("router logits/correction-bias width does not match expert count")
    scores = []
    for value in logits:
        if not math.isfinite(float(value)):
            raise MoERuntimeError("router logits must be finite")
        value = max(-80.0, min(80.0, float(value)))
        scores.append(1.0 / (1.0 + math.exp(-value)))
    choice_scores = [score + float(bias) for score, bias in zip(scores, correction)]
    if any(not math.isfinite(value) for value in choice_scores):
        raise MoERuntimeError("router choice scores contain non-finite values")
    selected_ids = sorted(
        range(num_experts), key=lambda expert_id: (-choice_scores[expert_id], expert_id)
    )[:top_k]
    selected_weights = [scores[expert_id] for expert_id in selected_ids]
    if renormalize and top_k > 1:
        denominator = math.fsum(selected_weights) + 1e-20
        selected_weights = [weight / denominator for weight in selected_weights]
    selected_weights = [
        weight * routed_scaling_factor for weight in selected_weights
    ]
    return {
        "expert_ids": selected_ids,
        "weights": selected_weights,
        "raw_sigmoid_scores": [scores[expert_id] for expert_id in selected_ids],
        "choice_scores": [choice_scores[expert_id] for expert_id in selected_ids],
        "router_logits_sha256": hashlib.sha256(
            json.dumps([float(x) for x in logits], separators=(",", ":")).encode()
        ).hexdigest(),
    }


class KimiLocalMoEBlock:
    """Kimi-K3.1 local CPU MoE block with native router and latent projections.

    Implements the mapped routed path:
      router BF16 matvec -> sigmoid scores + F32 correction-bias Top-K
      -> 7168-to-3584 latent projection -> selected MXFP4 W1/W3/W2 experts
      -> selected-score renormalization -> 3584-to-7168 projection.

    Includes the routed path, SiTU activation, post-route RMSNorm and the
    native shared-expert MLP. Attention and decoder residuals remain external.
    """

    def __init__(
        self,
        tensor_runtime: Any,
        expert_runtime: KimiCpuMoERuntime,
        keys: KimiLocalLayerKeys,
        *,
        layer_index: int,
        num_experts: int = 896,
        top_k: int = 16,
        hidden_size: int = 7168,
        routed_hidden_size: int = 3584,
        moe_intermediate_size: int = 3072,
        renormalize: bool = True,
        routed_scaling_factor: float = 1.0,
        latent_moe_use_norm: bool = True,
        rms_norm_eps: float = 1e-5,
        situ_beta: float = 4.0,
        situ_linear_beta: float | None = 25.0,
        shared_expert_intermediate_size: int = 6144,
        allow_partial_experts: bool = False,
    ) -> None:
        if type(layer_index) is not int or layer_index < 0:
            raise MoERuntimeError("layer_index must be a nonnegative integer")
        for label, value in (
            ("num_experts", num_experts), ("top_k", top_k),
            ("hidden_size", hidden_size), ("routed_hidden_size", routed_hidden_size),
            ("moe_intermediate_size", moe_intermediate_size),
        ):
            if type(value) is not int or value <= 0:
                raise MoERuntimeError(f"{label} must be a positive integer")
        if top_k > num_experts:
            raise MoERuntimeError("top_k cannot exceed num_experts")
        if not isinstance(routed_scaling_factor, (int, float)) or not math.isfinite(float(routed_scaling_factor)):
            raise MoERuntimeError("routed_scaling_factor must be finite")
        if not isinstance(renormalize, bool) or not isinstance(latent_moe_use_norm, bool):
            raise MoERuntimeError("renormalize and latent_moe_use_norm must be booleans")
        if not math.isfinite(float(rms_norm_eps)) or rms_norm_eps <= 0:
            raise MoERuntimeError("rms_norm_eps must be positive and finite")
        if type(shared_expert_intermediate_size) is not int or shared_expert_intermediate_size <= 0:
            raise MoERuntimeError("shared_expert_intermediate_size must be positive")
        if not all((keys.router_weight, keys.correction_bias, keys.latent_down, keys.latent_up)):
            raise MoERuntimeError("all Kimi local layer tensor keys are required")
        if latent_moe_use_norm and not keys.routed_norm:
            raise MoERuntimeError("latent_moe_use_norm=true requires routed_norm tensor key")
        shared_keys = (keys.shared_gate, keys.shared_up, keys.shared_down)
        if any(shared_keys) and not all(shared_keys):
            raise MoERuntimeError("shared expert gate/up/down keys must be supplied together")
        if not isinstance(allow_partial_experts, bool):
            raise MoERuntimeError("allow_partial_experts must be a boolean")
        configured_expert_ids = set(expert_runtime.expert_tensors)
        if allow_partial_experts:
            if len(configured_expert_ids) < top_k or any(
                expert_id >= num_experts for expert_id in configured_expert_ids
            ):
                raise MoERuntimeError(
                    "partial expert map must contain at least top_k valid expert IDs"
                )
        elif len(configured_expert_ids) != num_experts or configured_expert_ids != set(range(num_experts)):
            raise MoERuntimeError(
                f"expected all expert IDs 0..{num_experts - 1}; "
                f"found {len(configured_expert_ids)} mapped experts"
            )
        self.tensor_runtime = tensor_runtime
        self.expert_runtime = expert_runtime
        self.keys = keys
        self.layer_index = layer_index
        self.num_experts = num_experts
        self.top_k = top_k
        self.hidden_size = hidden_size
        self.routed_hidden_size = routed_hidden_size
        self.moe_intermediate_size = moe_intermediate_size
        self.renormalize = renormalize
        self.routed_scaling_factor = float(routed_scaling_factor)
        self.latent_moe_use_norm = latent_moe_use_norm
        self.rms_norm_eps = float(rms_norm_eps)
        self.situ_beta = float(situ_beta)
        self.situ_linear_beta = None if situ_linear_beta is None else float(situ_linear_beta)
        self.shared_expert_intermediate_size = shared_expert_intermediate_size
        self.allow_partial_experts = allow_partial_experts

        router_shape = tensor_runtime.native_tensor_shape(keys.router_weight)
        bias_shape = tensor_runtime.native_tensor_shape(keys.correction_bias)
        down_shape = tensor_runtime.native_tensor_shape(keys.latent_down)
        up_shape = tensor_runtime.native_tensor_shape(keys.latent_up)
        expected = {
            "router": (router_shape, [num_experts, hidden_size]),
            "correction bias": (bias_shape, [num_experts]),
            "latent down": (down_shape, [routed_hidden_size, hidden_size]),
            "latent up": (up_shape, [hidden_size, routed_hidden_size]),
        }
        for label, (actual, wanted) in expected.items():
            if actual != wanted:
                raise MoERuntimeError(f"{label} tensor shape {actual} != expected {wanted}")
        if latent_moe_use_norm:
            norm_shape = tensor_runtime.native_tensor_shape(keys.routed_norm)
            if norm_shape != [routed_hidden_size]:
                raise MoERuntimeError(
                    f"routed RMSNorm shape {norm_shape} != expected {[routed_hidden_size]}"
                )
        if all((keys.shared_gate, keys.shared_up, keys.shared_down)):
            shared_expected = (
                (keys.shared_gate, [shared_expert_intermediate_size, hidden_size]),
                (keys.shared_up, [shared_expert_intermediate_size, hidden_size]),
                (keys.shared_down, [hidden_size, shared_expert_intermediate_size]),
            )
            for key, wanted in shared_expected:
                actual = tensor_runtime.native_tensor_shape(key)
                if actual != wanted:
                    raise MoERuntimeError(
                        f"shared expert tensor {key} shape {actual} != expected {wanted}"
                    )

        # Confirm every mapped expert has Kimi's W1/W3/W2 latent geometry.
        for expert_id, expert_keys in expert_runtime.expert_tensors.items():
            w1 = tensor_runtime.tensor_shape(expert_keys.gate)
            w3 = tensor_runtime.tensor_shape(expert_keys.up)
            w2 = tensor_runtime.tensor_shape(expert_keys.down)
            if (w1 != [moe_intermediate_size, routed_hidden_size]
                    or w3 != [moe_intermediate_size, routed_hidden_size]
                    or w2 != [routed_hidden_size, moe_intermediate_size]):
                raise MoERuntimeError(
                    f"expert {expert_id}: W1/W3/W2 shapes do not match Kimi latent MLP geometry"
                )

    @classmethod
    def from_tensor_catalog(
        cls,
        tensor_runtime: Any,
        catalog: Mapping[str, Any],
        *,
        layer_index: int,
        top_k: int = 16,
        num_experts: int = 896,
        hidden_size: int = 7168,
        routed_hidden_size: int = 3584,
        moe_intermediate_size: int = 3072,
        renormalize: bool = True,
        routed_scaling_factor: float = 1.0,
        latent_moe_use_norm: bool = True,
        rms_norm_eps: float = 1e-5,
        situ_beta: float = 4.0,
        situ_linear_beta: float | None = 25.0,
        shared_expert_intermediate_size: int = 6144,
        expert_ids: Sequence[int] | None = None,
        allow_partial_experts: bool = False,
    ) -> "KimiLocalMoEBlock":
        """Bind all experts, or an explicit on-demand selected-expert subset."""
        if not isinstance(catalog, Mapping) or not isinstance(catalog.get("tensors"), Mapping):
            raise MoERuntimeError("catalog must contain a tensor record mapping")
        if type(layer_index) is not int or layer_index < 0:
            raise MoERuntimeError("layer_index must be a nonnegative integer")
        root = f"language_model.model.layers.{layer_index}.block_sparse_moe"
        keys = KimiLocalLayerKeys(
            router_weight=f"{root}.gate.weight",
            correction_bias=f"{root}.gate.e_score_correction_bias",
            latent_down=f"{root}.routed_expert_down_proj.weight",
            latent_up=f"{root}.routed_expert_up_proj.weight",
            routed_norm=f"{root}.routed_expert_norm.weight",
            shared_gate=f"{root}.shared_experts.gate_proj.weight",
            shared_up=f"{root}.shared_experts.up_proj.weight",
            shared_down=f"{root}.shared_experts.down_proj.weight",
        )
        records = catalog["tensors"]
        expected_native = (
            (keys.router_weight, "router", "BF16", [num_experts, hidden_size]),
            (keys.correction_bias, "router", "F32", [num_experts]),
            (keys.latent_down, "routed_latent", "BF16", [routed_hidden_size, hidden_size]),
            (keys.latent_up, "routed_latent", "BF16", [hidden_size, routed_hidden_size]),
            (keys.routed_norm, "routed_latent", "BF16", [routed_hidden_size]),
            (keys.shared_gate, "shared_expert", "BF16", [shared_expert_intermediate_size, hidden_size]),
            (keys.shared_up, "shared_expert", "BF16", [shared_expert_intermediate_size, hidden_size]),
            (keys.shared_down, "shared_expert", "BF16", [hidden_size, shared_expert_intermediate_size]),
        )
        for key, role, dtype, shape in expected_native:
            record = records.get(key)
            if not isinstance(record, Mapping):
                raise MoERuntimeError(f"required Kimi tensor missing from catalog: {key}")
            if (record.get("name") != key or record.get("layer") != layer_index
                    or record.get("role") != role or record.get("storage_kind") != "native"
                    or record.get("dtype") != dtype or record.get("shape") != shape):
                raise MoERuntimeError(f"{key}: catalog role/dtype/shape metadata mismatch")

        available_expert_ids = sorted({
            record.get("expert")
            for record in records.values()
            if isinstance(record, Mapping)
            and record.get("layer") == layer_index
            and record.get("role") == "routed_expert"
            and record.get("storage_kind") == "mxfp4_packed"
            and isinstance(record.get("expert"), int)
            and not isinstance(record.get("expert"), bool)
            and 0 <= record.get("expert") < num_experts
        })
        if type(allow_partial_experts) is not bool:
            raise MoERuntimeError("allow_partial_experts must be a boolean")
        if expert_ids is None:
            selected_expert_ids = available_expert_ids
        else:
            if (not isinstance(expert_ids, Sequence)
                    or isinstance(expert_ids, (str, bytes))
                    or any(type(value) is not int for value in expert_ids)):
                raise MoERuntimeError("expert_ids must be a sequence of integer IDs")
            selected_expert_ids = sorted(set(expert_ids))
            if len(selected_expert_ids) != len(expert_ids):
                raise MoERuntimeError("expert_ids must not contain duplicates")
        if (not selected_expert_ids
                or any(value < 0 or value >= num_experts for value in selected_expert_ids)):
            raise MoERuntimeError("expert_ids must contain valid Kimi expert IDs")
        if allow_partial_experts:
            if len(selected_expert_ids) < top_k:
                raise MoERuntimeError("partial expert map must contain at least top_k experts")
            if not set(selected_expert_ids).issubset(available_expert_ids):
                raise MoERuntimeError("requested partial expert IDs are absent from the tensor catalog")
        elif selected_expert_ids != list(range(num_experts)):
            raise MoERuntimeError(
                f"layer {layer_index}: expected all expert IDs 0..{num_experts - 1}; "
                f"found {len(selected_expert_ids)} mapped experts"
            )
        expert_runtime = KimiCpuMoERuntime.from_tensor_catalog(
            tensor_runtime, catalog, layer_index=layer_index,
            expert_ids=selected_expert_ids, top_k=top_k,
        )
        return cls(
            tensor_runtime, expert_runtime, keys, layer_index=layer_index,
            num_experts=num_experts, top_k=top_k, hidden_size=hidden_size,
            routed_hidden_size=routed_hidden_size,
            moe_intermediate_size=moe_intermediate_size,
            renormalize=renormalize,
            routed_scaling_factor=routed_scaling_factor,
            latent_moe_use_norm=latent_moe_use_norm,
            rms_norm_eps=rms_norm_eps, situ_beta=situ_beta,
            situ_linear_beta=situ_linear_beta,
            shared_expert_intermediate_size=shared_expert_intermediate_size,
            allow_partial_experts=allow_partial_experts,
        )

    @classmethod
    def route_from_tensor_catalog(
        cls,
        tensor_runtime: Any,
        catalog: Mapping[str, Any],
        hidden_states: Sequence[float],
        *,
        layer_index: int,
        top_k: int = 16,
        num_experts: int = 896,
        hidden_size: int = 7168,
        renormalize: bool = True,
        routed_scaling_factor: float = 1.0,
    ) -> dict[str, Any]:
        """Compute a real checkpoint route before selected expert payloads are fetched."""
        if not isinstance(catalog, Mapping) or not isinstance(catalog.get("tensors"), Mapping):
            raise MoERuntimeError("catalog must contain a tensor record mapping")
        if type(layer_index) is not int or layer_index < 0:
            raise MoERuntimeError("layer_index must be a nonnegative integer")
        root = f"language_model.model.layers.{layer_index}.block_sparse_moe"
        keys = KimiLocalLayerKeys(
            router_weight=f"{root}.gate.weight",
            correction_bias=f"{root}.gate.e_score_correction_bias",
            latent_down=f"{root}.routed_expert_down_proj.weight",
            latent_up=f"{root}.routed_expert_up_proj.weight",
        )
        records = catalog["tensors"]
        expected = (
            (keys.router_weight, "BF16", [num_experts, hidden_size]),
            (keys.correction_bias, "F32", [num_experts]),
        )
        for key, dtype, shape in expected:
            row = records.get(key)
            if (not isinstance(row, Mapping) or row.get("name") != key
                    or row.get("layer") != layer_index or row.get("role") != "router"
                    or row.get("storage_kind") != "native"
                    or row.get("dtype") != dtype or row.get("shape") != shape):
                raise MoERuntimeError(f"{key}: router catalog metadata mismatch")
        return _route_kimi_local_tensors(
            tensor_runtime, keys, hidden_states,
            num_experts=num_experts, hidden_size=hidden_size, top_k=top_k,
            renormalize=renormalize,
            routed_scaling_factor=routed_scaling_factor,
        )

    @staticmethod
    def _sigmoid(value: float) -> float:
        if not math.isfinite(value):
            raise MoERuntimeError("router logits must be finite")
        value = max(-80.0, min(80.0, value))
        return 1.0 / (1.0 + math.exp(-value))

    def route(self, hidden_states: Sequence[float]) -> dict[str, Any]:
        """Compute Kimi sigmoid router scores and correction-biased Top-K."""
        return _route_kimi_local_tensors(
            self.tensor_runtime, self.keys, hidden_states,
            num_experts=self.num_experts, hidden_size=self.hidden_size,
            top_k=self.top_k, renormalize=self.renormalize,
            routed_scaling_factor=self.routed_scaling_factor,
        )

    def forward(self, hidden_states: Sequence[float]) -> dict[str, Any]:
        """Execute one token through local router, selected experts and latent up-projection."""
        routing = self.route(hidden_states)
        missing_experts = [
            expert_id for expert_id in routing["expert_ids"]
            if expert_id not in self.expert_runtime.expert_tensors
        ]
        if missing_experts:
            raise MoERuntimeError(
                f"router selected experts absent from the partial on-demand map: {missing_experts}"
            )
        latent = self.tensor_runtime.native_matvec(self.keys.latent_down, hidden_states)
        if len(latent) != self.routed_hidden_size:
            raise MoERuntimeError("latent down projection returned an unexpected width")
        expert_outputs = [
            self.expert_runtime.expert_forward(
                expert_id, latent, activation="situ",
                situ_beta=self.situ_beta,
                situ_linear_beta=self.situ_linear_beta,
            )
            for expert_id in routing["expert_ids"]
        ]
        if any(len(output) != self.routed_hidden_size for output in expert_outputs):
            raise MoERuntimeError("selected expert output does not match latent width")
        mixed_latent = [
            math.fsum(weight * output[index]
                      for weight, output in zip(routing["weights"], expert_outputs))
            for index in range(self.routed_hidden_size)
        ]
        if self.latent_moe_use_norm:
            norm_weight = self.tensor_runtime.native_vector(self.keys.routed_norm)
            if len(norm_weight) != self.routed_hidden_size:
                raise MoERuntimeError("routed RMSNorm weight width is invalid")
            variance = math.fsum(value * value for value in mixed_latent) / self.routed_hidden_size
            inv_rms = 1.0 / math.sqrt(variance + self.rms_norm_eps)
            mixed_latent = [
                value * inv_rms * float(weight)
                for value, weight in zip(mixed_latent, norm_weight)
            ]
        output = self.tensor_runtime.native_matvec(self.keys.latent_up, mixed_latent)
        if len(output) != self.hidden_size or any(not math.isfinite(float(x)) for x in output):
            raise MoERuntimeError("latent up projection returned invalid output")

        shared_included = False
        if self.keys.shared_gate:
            shared_gate = self.tensor_runtime.native_matvec(self.keys.shared_gate, hidden_states)
            shared_up = self.tensor_runtime.native_matvec(self.keys.shared_up, hidden_states)
            shared_intermediate = [
                _situ_mul(float(g), float(u), self.situ_beta, self.situ_linear_beta)
                for g, u in zip(shared_gate, shared_up)
            ]
            shared_output = self.tensor_runtime.native_matvec(
                self.keys.shared_down, shared_intermediate
            )
            if len(shared_output) != self.hidden_size:
                raise MoERuntimeError("shared expert output has an invalid width")
            output = [
                float(routed) + float(shared)
                for routed, shared in zip(output, shared_output)
            ]
            shared_included = True

        route_manifest = {
            key: routing[key] for key in (
                "expert_ids", "weights", "raw_sigmoid_scores", "choice_scores"
            )
        }
        return {
            "status": "PASS_KIMI_LOCAL_ROUTER_LATENT_MOE_CPU",
            "layer_index": self.layer_index,
            "output": [float(value) for value in output],
            "routing": route_manifest,
            "router_logits_sha256": routing["router_logits_sha256"],
            "safety": {
                "router_logits_computed_from_local_mapped_weights": True,
                "router_correction_bias_applied_for_selection": True,
                "expert_weights_read_on_demand": True,
                "network_calls": 0,
                "decoded_weights_written_to_disk": False,
                "shared_experts_included": shared_included,
                "routed_expert_rmsnorm_included": self.latent_moe_use_norm,
                "expert_activation": "SiTU",
                "attention_included": False,
                "full_transformer_generation": False,
            },
        }
