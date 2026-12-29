#!/usr/bin/env python3
"""Incremental token-step orchestration over Kimi's 93-layer KDA/DSA decoder.

The caller supplies a layer-context provider backed by verified checkpoint
weights. This module owns depth-order execution, per-layer attention state
handoff, AttnRes token-local state, and atomic token commit. It does not fetch
weights, tokenize text, perform embedding lookup, project LM-head logits,
sample next tokens, or claim complete text generation.
"""
from __future__ import annotations

import math
from typing import Any, Callable, Mapping, Sequence

try:
    from neurocore_kimi_decoder_block_residual import (
        KimiDecoderBlockResidualRuntime,
        KimiDecoderResidualState,
        KimiDecoderFinalResidualWeights,
        KimiDecoderLayerResidualWeights,
    )
    from neurocore_kimi_incremental_state import (
        KDA_LAYER_INDICES,
        DSA_LAYER_INDICES,
        KimiIncrementalStateBank,
        KimiIncrementalStateError,
        LAYER_COUNT,
        VOCAB_SIZE,
    )
except ImportError:
    from .neurocore_kimi_decoder_block_residual import (
        KimiDecoderBlockResidualRuntime,
        KimiDecoderResidualState,
        KimiDecoderFinalResidualWeights,
        KimiDecoderLayerResidualWeights,
    )
    from .neurocore_kimi_incremental_state import (
        KDA_LAYER_INDICES,
        DSA_LAYER_INDICES,
        KimiIncrementalStateBank,
        KimiIncrementalStateError,
        LAYER_COUNT,
        VOCAB_SIZE,
    )


class KimiIncrementalDecoderError(RuntimeError):
    """A token could not complete the ordered pinned decoder pass."""


LayerContextProvider = Callable[[int], Mapping[str, Any]]


def _finite_vector(values: Sequence[float], width: int, label: str) -> list[float]:
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)) or len(values) != width:
        raise KimiIncrementalDecoderError(f"{label} must contain exactly {width} values")
    output = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise KimiIncrementalDecoderError(f"{label} must contain finite numeric values")
        output.append(float(value))
    return output


class KimiIncrementalDecoder:
    """Run one token through all 93 layers, retaining only attention state.

    layer_context_provider(i) returns:
      - residual_weights: KimiDecoderLayerResidualWeights
      - attention_runtime: Kimi KDA projection or DSA/MLA runtime
      - mlp_or_moe: callable mapping [1, hidden] rows to a same-shaped delta

    final_weights is the pinned model-level AttnRes/norm tensor bundle.
    Provider-managed layer payloads may be loaded and evicted around each call.
    """

    def __init__(
        self,
        layer_context_provider: LayerContextProvider,
        final_weights: KimiDecoderFinalResidualWeights,
        *,
        hidden_size: int = 7168,
        layer_count: int = LAYER_COUNT,
        block_size: int = 12,
        state_bank: KimiIncrementalStateBank | None = None,
    ) -> None:
        if not callable(layer_context_provider):
            raise KimiIncrementalDecoderError("layer_context_provider must be callable")
        if layer_count != LAYER_COUNT:
            raise KimiIncrementalDecoderError("pinned Kimi K3.1 decoder must contain exactly 93 layers")
        if hidden_size < 1:
            raise KimiIncrementalDecoderError("hidden_size must be positive")
        if not isinstance(final_weights, KimiDecoderFinalResidualWeights):
            raise KimiIncrementalDecoderError("final_weights must be KimiDecoderFinalResidualWeights")
        self.layer_context_provider = layer_context_provider
        self.final_weights = final_weights
        self.hidden_size = int(hidden_size)
        self.decoder = KimiDecoderBlockResidualRuntime(
            hidden_size=self.hidden_size, block_size=block_size, layer_count=layer_count,
        )
        self.state_bank = state_bank or KimiIncrementalStateBank()

    def resume_step(
        self,
        token_id: int,
        embedding_vector: Sequence[float],
        *,
        start_layer: int,
        stop_layer: int,
        state: KimiDecoderResidualState,
        pending_mlp_delta: Sequence[Sequence[float]] | None,
        finalize: bool = False,
    ) -> dict[str, Any]:
        """Execute a bounded inclusive layer interval inside an active token transaction.

        The caller restores a checkpoint with an active pending token, supplies
        the exact AttnRes token-local state, and saves another checkpoint after
        each chunk. The chunk runner never fetches or modifies model weights.
        """
        if type(token_id) is not int or not 0 <= token_id < VOCAB_SIZE:
            raise KimiIncrementalDecoderError("token_id is outside the pinned Kimi vocabulary")
        embedding = _finite_vector(embedding_vector, self.hidden_size, "embedding_vector")
        if type(start_layer) is not int or type(stop_layer) is not int:
            raise KimiIncrementalDecoderError("layer interval endpoints must be integers")
        if not 0 <= start_layer <= stop_layer < LAYER_COUNT:
            raise KimiIncrementalDecoderError("layer interval must be within 0..92")
        if not isinstance(state, KimiDecoderResidualState):
            raise KimiIncrementalDecoderError("state must be KimiDecoderResidualState")
        pending = getattr(self.state_bank, "_pending", None)
        if pending is None or pending.token_id != token_id or pending.position != self.state_bank.next_position:
            raise KimiIncrementalDecoderError("restored state must have this active token and next position")
        if state.next_layer_index != start_layer:
            raise KimiIncrementalDecoderError("AttnRes state next_layer_index must match start_layer")
        if start_layer == 0 and pending_mlp_delta is not None:
            raise KimiIncrementalDecoderError("layer 0 must begin without a pending MLP delta")
        if start_layer > 0 and pending_mlp_delta is None:
            raise KimiIncrementalDecoderError("resumed layers require a checkpointed pending MLP delta")

        mlp_delta = pending_mlp_delta
        executed = []
        try:
            for layer_index in range(start_layer, stop_layer + 1):
                context = self.layer_context_provider(layer_index)
                if not isinstance(context, Mapping):
                    raise KimiIncrementalDecoderError(f"layer {layer_index}: provider must return a mapping")
                residual_weights = context.get("residual_weights")
                attention_runtime = context.get("attention_runtime")
                mlp_or_moe = context.get("mlp_or_moe")
                if not isinstance(residual_weights, KimiDecoderLayerResidualWeights):
                    raise KimiIncrementalDecoderError(f"layer {layer_index}: residual weights are missing")
                if not callable(mlp_or_moe) or attention_runtime is None:
                    raise KimiIncrementalDecoderError(f"layer {layer_index}: attention/MLP runtime missing")

                def attention(hidden_rows: list[list[float]]) -> list[list[float]]:
                    if layer_index in KDA_LAYER_INDICES:
                        previous = self.state_bank.kda_state(layer_index)
                        result = attention_runtime.forward(hidden_rows, state=previous)
                        if result.get("status") != "PASS_KIMI_KDA_MAPPED_CPU_FORWARD":
                            raise KimiIncrementalDecoderError(f"layer {layer_index}: KDA forward status is not PASS")
                        self.state_bank.put_kda_state(layer_index, result.get("state"))
                    elif layer_index in DSA_LAYER_INDICES:
                        previous = self.state_bank.dsa_state(layer_index)
                        result = attention_runtime.forward_chunk(
                            hidden_rows, state=previous, positions=[pending.position],
                            input_is_normalized=True,
                        )
                        if result.get("status") != "PASS_KIMI_DSA_STREAM_CHUNK":
                            raise KimiIncrementalDecoderError(f"layer {layer_index}: DSA stream status is not PASS")
                        self.state_bank.put_dsa_state(layer_index, result.get("state"))
                    else:
                        raise KimiIncrementalDecoderError(f"layer {layer_index}: no pinned attention family")
                    output = result.get("output")
                    if (not isinstance(output, list) or len(output) != 1
                            or len(output[0]) != self.hidden_size):
                        raise KimiIncrementalDecoderError(f"layer {layer_index}: attention output shape mismatch")
                    return output

                result = self.decoder.forward(
                    mlp_delta, layer_index=layer_index, state=state,
                    weights=residual_weights, attention=attention, mlp_or_moe=mlp_or_moe,
                )
                mlp_delta = result["pending_mlp_delta"]
                executed.append(layer_index)
            output_vector = None
            coverage = self.state_bank.coverage()
            if finalize:
                if stop_layer != LAYER_COUNT - 1:
                    raise KimiIncrementalDecoderError("finalize requires the final decoder layer")
                finalized = self.decoder.finalize(mlp_delta, state=state, weights=self.final_weights)
                output = finalized.get("output")
                if not isinstance(output, list) or len(output) != 1 or len(output[0]) != self.hidden_size:
                    raise KimiIncrementalDecoderError("final decoder output shape mismatch")
                output_vector = _finite_vector(output[0], self.hidden_size, "final decoder vector")
                self.state_bank.commit_token()
                coverage = self.state_bank.coverage()
            return {
                "status": "PASS_KIMI_INCREMENTAL_LAYER_CHUNK",
                "token_id": token_id, "position": pending.position,
                "start_layer": start_layer, "stop_layer": stop_layer,
                "executed_layer_indices": executed, "executed_layer_count": len(executed),
                "next_layer_index": state.next_layer_index,
                "pending_mlp_delta": mlp_delta, "decoder_residual_state": state,
                "attention_state_coverage": coverage,
                "decoder_vector": output_vector,
                "token_committed": finalize,
            }
        except Exception as exc:
            if isinstance(exc, KimiIncrementalDecoderError):
                raise
            raise KimiIncrementalDecoderError(
                f"token {token_id} layer chunk {start_layer}..{stop_layer} failed: {exc}"
            ) from exc

    def step(self, token_id: int, embedding_vector: Sequence[float]) -> dict[str, Any]:
        """Complete one decoder token step or roll back all attention-state changes."""
        if type(token_id) is not int or not 0 <= token_id < VOCAB_SIZE:
            raise KimiIncrementalDecoderError("token_id is outside the pinned Kimi vocabulary")
        embedding = _finite_vector(embedding_vector, self.hidden_size, "embedding_vector")
        position = self.state_bank.begin_token(token_id)
        state = KimiDecoderResidualState.from_embeddings([embedding], self.hidden_size)
        pending_mlp_delta = None
        layer_trace: list[int] = []
        try:
            for layer_index in range(LAYER_COUNT):
                context = self.layer_context_provider(layer_index)
                if not isinstance(context, Mapping):
                    raise KimiIncrementalDecoderError(f"layer {layer_index}: provider must return a mapping")
                residual_weights = context.get("residual_weights")
                attention_runtime = context.get("attention_runtime")
                mlp_or_moe = context.get("mlp_or_moe")
                if not isinstance(residual_weights, KimiDecoderLayerResidualWeights):
                    raise KimiIncrementalDecoderError(f"layer {layer_index}: residual weights are missing")
                if not callable(mlp_or_moe):
                    raise KimiIncrementalDecoderError(f"layer {layer_index}: MLP/MoE callback is missing")
                if attention_runtime is None:
                    raise KimiIncrementalDecoderError(f"layer {layer_index}: attention runtime is missing")

                def attention(hidden_rows: list[list[float]]) -> list[list[float]]:
                    if layer_index in KDA_LAYER_INDICES:
                        previous = self.state_bank.kda_state(layer_index)
                        result = attention_runtime.forward(hidden_rows, state=previous)
                        if result.get("status") != "PASS_KIMI_KDA_MAPPED_CPU_FORWARD":
                            raise KimiIncrementalDecoderError(f"layer {layer_index}: KDA forward status is not PASS")
                        new_state = result.get("state")
                        output = result.get("output")
                        self.state_bank.put_kda_state(layer_index, new_state)
                    elif layer_index in DSA_LAYER_INDICES:
                        previous = self.state_bank.dsa_state(layer_index)
                        result = attention_runtime.forward_chunk(
                            hidden_rows, state=previous, positions=[position],
                            input_is_normalized=True,
                        )
                        if result.get("status") != "PASS_KIMI_DSA_STREAM_CHUNK":
                            raise KimiIncrementalDecoderError(f"layer {layer_index}: DSA stream status is not PASS")
                        new_state = result.get("state")
                        output = result.get("output")
                        self.state_bank.put_dsa_state(layer_index, new_state)
                    else:
                        raise KimiIncrementalDecoderError(f"layer {layer_index}: no pinned attention family")
                    if (not isinstance(output, list) or len(output) != 1
                            or len(output[0]) != self.hidden_size):
                        raise KimiIncrementalDecoderError(
                            f"layer {layer_index}: attention output must be [1,{self.hidden_size}]"
                        )
                    return output

                result = self.decoder.forward(
                    pending_mlp_delta,
                    layer_index=layer_index,
                    state=state,
                    weights=residual_weights,
                    attention=attention,
                    mlp_or_moe=mlp_or_moe,
                )
                pending_mlp_delta = result["pending_mlp_delta"]
                layer_trace.append(layer_index)

            finalized = self.decoder.finalize(
                pending_mlp_delta, state=state, weights=self.final_weights,
            )
            output = finalized.get("output")
            if (not isinstance(output, list) or len(output) != 1
                    or len(output[0]) != self.hidden_size):
                raise KimiIncrementalDecoderError("final decoder output shape mismatch")
            vector = _finite_vector(output[0], self.hidden_size, "final decoder vector")
            committed_position = self.state_bank.commit_token()
            return {
                "status": "PASS_KIMI_INCREMENTAL_93_LAYER_TOKEN_STEP",
                "model_id": self.state_bank.model_id,
                "revision": self.state_bank.revision,
                "token_id": token_id,
                "position": position,
                "next_position": committed_position,
                "executed_layer_indices": layer_trace,
                "executed_layer_count": len(layer_trace),
                "attention_state_coverage": self.state_bank.coverage(),
                "decoder_vector": vector,
                "decoder_dimensions": [self.hidden_size],
                "attnres_block_count": len(state.block_residual),
                "full_vocabulary_logits_executed": False,
                "next_token_sampled": False,
                "autoregressive_generation": False,
                "full_prompt_context": False,
            }
        except Exception as exc:
            if self.state_bank.has_pending_token:
                self.state_bank.abort_token()
            if isinstance(exc, KimiIncrementalDecoderError):
                raise
            raise KimiIncrementalDecoderError(
                f"token {token_id} at position {position} did not complete all 93 layers: {exc}"
            ) from exc
