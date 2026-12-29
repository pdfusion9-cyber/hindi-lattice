#!/usr/bin/env python3
"""Prompt-conditioned MoE expert selection from per-layer model gate logits.

This module deliberately does not guess experts from raw prompt keywords.
A real forward pass must provide the hidden-state-derived gate logits.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from typing import Any

NUM_LAYERS = 93
# Kimi atlas: layer 0 is dense; routed MoE layers are 1..92.
MOE_LAYER_IDS = tuple(range(1, NUM_LAYERS))
NUM_MOE_LAYERS = len(MOE_LAYER_IDS)
NUM_EXPERTS = 896
MAX_TOP_K = 16


def prompt_fingerprint(prompt: str) -> str:
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string")
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def route_layer_from_gate_logits(
    layer_index: int,
    gate_logits: Sequence[float],
    top_k: int,
) -> dict[str, Any]:
    """Select stable top-k expert IDs from one layer's actual gate-score vector."""
    if type(layer_index) is not int or layer_index not in MOE_LAYER_IDS:
        raise ValueError(
            f"layer_index must identify a Kimi MoE layer in {MOE_LAYER_IDS[0]}..{MOE_LAYER_IDS[-1]}; "
            "layer 0 is dense and has no routed experts"
        )
    if type(top_k) is not int or not 1 <= top_k <= MAX_TOP_K:
        raise ValueError(f"top_k must be an integer in [1, {MAX_TOP_K}]")
    if not isinstance(gate_logits, Sequence) or isinstance(gate_logits, (str, bytes)):
        raise ValueError("gate_logits must be a sequence with one score per expert")
    if len(gate_logits) != NUM_EXPERTS:
        raise ValueError(f"each layer requires exactly {NUM_EXPERTS} expert gate logits")

    scores: list[float] = []
    for expert_id, score in enumerate(gate_logits):
        if isinstance(score, bool) or not isinstance(score, (int, float)):
            raise ValueError(f"gate logit for expert {expert_id} must be numeric")
        value = float(score)
        if not math.isfinite(value):
            raise ValueError(f"gate logit for expert {expert_id} must be finite")
        scores.append(value)

    # Expert ID is the deterministic tie-breaker; scores are not silently normalized.
    ranked = sorted(range(NUM_EXPERTS), key=lambda expert_id: (-scores[expert_id], expert_id))
    chosen = ranked[:top_k]
    score_bytes = json.dumps(
        scores, ensure_ascii=True, separators=(",", ":"), allow_nan=False
    ).encode("ascii")
    return {
        "layer_index": layer_index,
        "active_expert_ids": chosen,
        "top_k": top_k,
        "selected_gate_scores": [scores[expert_id] for expert_id in chosen],
        "gate_logits_sha256": hashlib.sha256(score_bytes).hexdigest(),
        "selection_rule": "descending_gate_logit_then_ascending_expert_id",
    }


def build_layer_requests_from_gate_logits(
    gate_logits_by_layer: Mapping[int | str, Sequence[float]],
    top_k: int,
) -> list[dict[str, Any]]:
    """Build a sorted route trace for the layers whose gate logits are available."""
    if not isinstance(gate_logits_by_layer, Mapping) or not gate_logits_by_layer:
        raise ValueError("gate_logits_by_layer must be a non-empty layer-to-logits mapping")

    normalized: dict[int, Sequence[float]] = {}
    for key, scores in gate_logits_by_layer.items():
        try:
            layer = int(key)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid layer key: {key!r}") from exc
        if str(layer) != str(key).strip() and type(key) is not int:
            raise ValueError(f"layer key must be a canonical integer: {key!r}")
        if layer in normalized:
            raise ValueError(f"duplicate layer key after normalization: {layer}")
        normalized[layer] = scores

    return [
        route_layer_from_gate_logits(layer, normalized[layer], top_k)
        for layer in sorted(normalized)
    ]


def build_prompt_conditioned_route(
    prompt: str,
    gate_logits_by_layer: Mapping[int | str, Sequence[float]],
    top_k: int,
) -> dict[str, Any]:
    """Bind a prompt fingerprint to gate decisions supplied by a model-forward caller."""
    trace = build_layer_requests_from_gate_logits(gate_logits_by_layer, top_k)
    return {
        "prompt_sha256": prompt_fingerprint(prompt),
        "raw_prompt_retained": False,
        "routing_source": "caller_supplied_hidden_state_derived_gate_logits",
        "gate_logits_computed_inside_this_router": False,
        "layer_count_routed": len(trace),
        "top_k_per_layer": top_k,
        "route_trace": trace,
    }
