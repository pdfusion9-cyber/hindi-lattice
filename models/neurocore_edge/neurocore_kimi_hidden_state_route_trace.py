#!/usr/bin/env python3
"""Verified route-trace records from real Kimi per-layer hidden states and router weights.

The native Kimi route is top-16 by sigmoid(logit) + correction bias. The
NeuroCore top-2 view is explicitly a truncation of that native top-16 decision;
its two mixing weights are renormalized from the unbiased sigmoid scores.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from typing import Any

MODEL_ID = "moonshotai/Kimi-K3.1-Pro"
REVISION = "c51ef0766d2cef8b78c972f97710245f9866c939"
NUM_LAYERS = 93
MOE_LAYER_IDS = tuple(range(1, NUM_LAYERS))
NUM_EXPERTS = 896
HIDDEN_SIZE = 7168
NATIVE_TOP_K = 16
NEUROCORE_TOP_K = 2
REAL_EMBEDDING_SEQUENCE_SOURCE = "pinned_kimi_bf16_tokenizer_embedding_sequence_json"
REAL_GREEDY_NEXT_TOKEN_EMBEDDING_SOURCE = "pinned_kimi_greedy_next_token_embedding_json"
ROUTING_ORIGIN = "real_checkpoint_gate_weight_matmul_on_current_layer_hidden_state"


def _finite_numeric_vector(values: Sequence[float], width: int, label: str) -> list[float]:
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
        raise ValueError(f"{label} must be a numeric sequence")
    if len(values) != width:
        raise ValueError(f"{label} must contain exactly {width} values")
    result: list[float] = []
    for index, item in enumerate(values):
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ValueError(f"{label}[{index}] must be numeric")
        value = float(item)
        if not math.isfinite(value):
            raise ValueError(f"{label}[{index}] must be finite")
        result.append(value)
    return result


def _vector_sha256(values: Sequence[float]) -> str:
    encoded = json.dumps(
        [float(value) for value in values],
        ensure_ascii=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()


def _sigmoid(value: float) -> float:
    bounded = max(-80.0, min(80.0, value))
    return 1.0 / (1.0 + math.exp(-bounded))


def build_kimi_hidden_state_route_record(
    layer_index: int,
    hidden_state: Sequence[float],
    gate_logits: Sequence[float],
    correction_bias: Sequence[float],
) -> dict[str, Any]:
    """Compute native Kimi top-16 and a separately marked NeuroCore top-2 view."""
    if type(layer_index) is not int or layer_index not in MOE_LAYER_IDS:
        raise ValueError("layer_index must be a routed Kimi layer in [1, 92]")
    hidden = _finite_numeric_vector(hidden_state, HIDDEN_SIZE, "hidden_state")
    logits = _finite_numeric_vector(gate_logits, NUM_EXPERTS, "gate_logits")
    correction = _finite_numeric_vector(correction_bias, NUM_EXPERTS, "correction_bias")

    sigmoid_scores = [_sigmoid(value) for value in logits]
    choice_scores = [
        score + bias for score, bias in zip(sigmoid_scores, correction)
    ]
    if any(not math.isfinite(value) for value in choice_scores):
        raise ValueError("Kimi router choice scores must be finite")

    selected = sorted(
        range(NUM_EXPERTS),
        key=lambda expert_id: (-choice_scores[expert_id], expert_id),
    )[:NATIVE_TOP_K]
    native_denominator = math.fsum(sigmoid_scores[index] for index in selected)
    if not math.isfinite(native_denominator) or native_denominator <= 0:
        raise ValueError("native Kimi top-16 route weights have an invalid denominator")
    native_weights = [
        sigmoid_scores[index] / native_denominator for index in selected
    ]

    focus_ids = selected[:NEUROCORE_TOP_K]
    focus_denominator = math.fsum(sigmoid_scores[index] for index in focus_ids)
    if not math.isfinite(focus_denominator) or focus_denominator <= 0:
        raise ValueError("NeuroCore top-2 route weights have an invalid denominator")
    focus_weights = [
        sigmoid_scores[index] / focus_denominator for index in focus_ids
    ]

    return {
        "layer_index": layer_index,
        "hidden_state_sha256": _vector_sha256(hidden),
        "gate_logits_sha256": _vector_sha256(logits),
        "correction_bias_sha256": _vector_sha256(correction),
        "native_top_k": NATIVE_TOP_K,
        "native_selected_expert_ids": selected,
        "native_selected_raw_sigmoid_scores": [
            sigmoid_scores[index] for index in selected
        ],
        "native_selected_choice_scores": [choice_scores[index] for index in selected],
        "native_top16_route_weights": native_weights,
        "neurocore_top_k": NEUROCORE_TOP_K,
        "neurocore_top2_expert_ids": focus_ids,
        "neurocore_top2_raw_sigmoid_scores": [
            sigmoid_scores[index] for index in focus_ids
        ],
        "neurocore_top2_route_weights": focus_weights,
        "top2_policy": "first_two_of_native_top16_by_sigmoid_plus_correction_bias",
        "top2_is_truncated_native_top16": True,
        "raw_gate_logits_exported": False,
    }


def build_kimi_hidden_state_route_trace_payload(
    route_events: Sequence[Mapping[str, Any]],
    token_ids: Sequence[int],
    *,
    input_vector_source: str,
) -> dict[str, Any]:
    """Validate full 92-layer coverage for each real tokenizer-embedded token."""
    if input_vector_source not in (
        REAL_EMBEDDING_SEQUENCE_SOURCE,
        REAL_GREEDY_NEXT_TOKEN_EMBEDDING_SOURCE,
    ):
        raise ValueError(
            "route trace export requires the verified pinned Kimi tokenizer BF16 "
            "embedding sequence or verified greedy next-token embedding; "
            "synthetic or unverified vectors are rejected"
        )
    if not isinstance(token_ids, Sequence) or isinstance(token_ids, (str, bytes)) or not token_ids:
        raise ValueError("token_ids must be a non-empty ordered token-ID sequence")
    if (input_vector_source == REAL_GREEDY_NEXT_TOKEN_EMBEDDING_SOURCE
            and len(token_ids) != 1):
        raise ValueError("greedy next-token embedding trace must contain exactly one token")
    normalized_ids: list[int] = []
    for index, token_id in enumerate(token_ids):
        if type(token_id) is not int or not 0 <= token_id < 163840:
            raise ValueError(f"token_ids[{index}] is outside the pinned Kimi vocabulary")
        normalized_ids.append(token_id)

    expected = set(MOE_LAYER_IDS)
    observed: dict[int, set[int]] = {index: set() for index in range(len(normalized_ids))}
    normalized_events: list[dict[str, Any]] = []
    for event in route_events:
        if not isinstance(event, Mapping):
            raise ValueError("each route event must be an object")
        token_index = event.get("token_index")
        token_id = event.get("token_id")
        layer_index = event.get("layer_index")
        if type(token_index) is not int or not 0 <= token_index < len(normalized_ids):
            raise ValueError("route event token_index is outside the input sequence")
        if type(token_id) is not int or token_id != normalized_ids[token_index]:
            raise ValueError("route event token_id does not match the input sequence")
        if type(layer_index) is not int or layer_index not in expected:
            raise ValueError("route event layer_index must identify a MoE layer in [1, 92]")
        if layer_index in observed[token_index]:
            raise ValueError(
                f"duplicate route event for token {token_index}, layer {layer_index}"
            )
        observed[token_index].add(layer_index)

        native_ids = event.get("native_selected_expert_ids")
        top2_ids = event.get("neurocore_top2_expert_ids")
        native_weights = event.get("native_top16_route_weights")
        top2_weights = event.get("neurocore_top2_route_weights")
        if (not isinstance(native_ids, list) or len(native_ids) != NATIVE_TOP_K
                or any(type(value) is not int or not 0 <= value < NUM_EXPERTS for value in native_ids)
                or len(set(native_ids)) != NATIVE_TOP_K):
            raise ValueError("route event must contain 16 unique native expert IDs")
        if top2_ids != native_ids[:NEUROCORE_TOP_K]:
            raise ValueError("NeuroCore top-2 IDs must be the first two native Kimi experts")
        for key, values, size in (
            ("native_top16_route_weights", native_weights, NATIVE_TOP_K),
            ("neurocore_top2_route_weights", top2_weights, NEUROCORE_TOP_K),
        ):
            if (not isinstance(values, list) or len(values) != size
                    or any(isinstance(value, bool) or not isinstance(value, (int, float))
                           or not math.isfinite(float(value)) or float(value) < 0
                           for value in values)
                    or not math.isclose(math.fsum(float(value) for value in values), 1.0,
                                        rel_tol=1e-7, abs_tol=1e-7)):
                raise ValueError(f"{key} must be finite, nonnegative and sum to one")
        for key in ("hidden_state_sha256", "gate_logits_sha256", "correction_bias_sha256"):
            digest = event.get(key)
            if (not isinstance(digest, str) or len(digest) != 64
                    or any(char not in "0123456789abcdef" for char in digest)):
                raise ValueError(f"route event {key} must be a lowercase SHA-256 digest")

        normalized_events.append(dict(event))

    for token_index, layers in observed.items():
        if layers != expected:
            missing = sorted(expected - layers)
            raise ValueError(
                f"token {token_index}: expected all 92 MoE layers; missing {missing[:8]}"
            )

    normalized_events.sort(
        key=lambda event: (event["token_index"], event["layer_index"])
    )
    token_ids_sha = hashlib.sha256(
        json.dumps(normalized_ids, separators=(",", ":")).encode("ascii")
    ).hexdigest()
    return {
        "status": "PASS_REAL_KIMI_HIDDEN_STATE_ROUTING_TRACE",
        "model_id": MODEL_ID,
        "revision": REVISION,
        "routing_origin": ROUTING_ORIGIN,
        "input_vector_source": input_vector_source,
        "input_token_count": len(normalized_ids),
        "input_token_ids_sha256": token_ids_sha,
        "input_token_ids": normalized_ids,
        "moe_layer_ids": list(MOE_LAYER_IDS),
        "moe_layer_count": len(MOE_LAYER_IDS),
        "route_event_count": len(normalized_events),
        "expected_route_event_count": len(normalized_ids) * len(MOE_LAYER_IDS),
        "all_92_moe_layers_present_for_each_token": True,
        "native_kimi_top_k": NATIVE_TOP_K,
        "neurocore_top_k": NEUROCORE_TOP_K,
        "top2_is_truncated_native_top16": True,
        "raw_prompt_or_raw_gate_logits_retained": False,
        "route_events": normalized_events,
        "scope_note": (
            "Each event records router decisions computed from the current token's "
            "actual decoder hidden state and the pinned checkpoint's mapped router "
            "weight and correction-bias tensors. The native Kimi route executes "
            "top-16. The NeuroCore top-2 view is a compute-saving truncation and is "
            "not numerically equivalent to native top-16 inference. This trace covers "
            "only the supplied tokenizer-backed token sequence, not an entire prompt "
            "unless every prompt token was supplied."
        ),
    }
