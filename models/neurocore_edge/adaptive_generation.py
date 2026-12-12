"""Adaptive generation entry point for the NeuroCore no-Experts runtime.

Works with either the BF16 Dhīr-backed runtime or a loaded packed-W158
checkpoint because both expose the same direct generate_base interface.
It changes generation limits only; it never edits model weights.
"""
from __future__ import annotations

import time
from typing import Any

import torch

try:
    from transformers import StoppingCriteria
except ImportError:  # Lightweight unit-test environments need not install Transformers.
    class StoppingCriteria:
        pass

from quality_guard import inspect_answer

from adaptive_token_budget import (
    DEFAULT_CONTEXT_LIMIT,
    DEFAULT_CONTEXT_RESERVE,
    choose_adaptive_budget,
)


def _backbone_and_context_limit(model: Any) -> tuple[Any, int]:
    backbone = getattr(model, "backbone", model)
    config = getattr(backbone, "config", None)
    raw_limit = getattr(config, "max_position_embeddings", None)
    if raw_limit is None:
        raw_limit = getattr(model, "facts", {}).get(
            "max_position_embeddings", DEFAULT_CONTEXT_LIMIT
        )
    return backbone, int(raw_limit)


class _StopOnRepetition(StoppingCriteria):
    """Stop a single-sequence generation as soon as it echoes the prompt or repeats a line."""

    def __init__(self, prompt: str, tokenizer: Any, prompt_tokens: int):
        self.prompt = prompt
        self.tokenizer = tokenizer
        self.prompt_tokens = int(prompt_tokens)
        self.triggered = False
        self.reason: str | None = None
        self.generated_tokens = 0

    def __call__(self, input_ids, scores=None, **kwargs) -> bool:
        if len(input_ids.shape) != 2 or int(input_ids.shape[0]) != 1:
            return False
        self.generated_tokens = max(0, int(input_ids.shape[-1]) - self.prompt_tokens)
        if self.generated_tokens < 4:
            return False
        generated_ids = input_ids[0, self.prompt_tokens:]
        answer = self.tokenizer.decode(
            generated_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        diagnostics = inspect_answer(
            self.prompt,
            answer,
            generated_tokens=self.generated_tokens,
            max_new_tokens=max(self.generated_tokens + 1, 1),
            elapsed_seconds=0.0,
        )
        warnings = set(diagnostics["warnings"])
        if "prompt_echo_detected" in warnings:
            self.triggered = True
            self.reason = "prompt_echo_detected"
        elif "repeated_output_lines_detected" in warnings:
            self.triggered = True
            self.reason = "repeated_output_lines_detected"
        return self.triggered


def _encode_prompt(tokenizer: Any, prompt: str, task: str, language_tag: str) -> dict:
    encoded = _encode_prompt(tokenizer, prompt, task, language_tag)
    inputs = encoded.get("encoding")
    if not isinstance(inputs, dict) or "input_ids" not in inputs:
        raise ValueError("tokenizer metadata must include encoding.input_ids")
    input_ids = inputs["input_ids"]
    if len(input_ids.shape) != 2 or int(input_ids.shape[0]) != 1:
        raise ValueError("adaptive generation currently requires a single prompt (batch size 1)")
    prompt_tokens = int(input_ids.shape[-1])

    backbone, model_context_limit = _backbone_and_context_limit(model)
    selected_context_limit = model_context_limit if context_limit is None else int(context_limit)
    if selected_context_limit > model_context_limit:
        raise ValueError(
            f"requested context_limit {selected_context_limit} exceeds model limit {model_context_limit}"
        )
    if selected_context_limit < 1:
        raise ValueError("context_limit must be positive")

    budget = choose_adaptive_budget(
        prompt,
        task=task,
        prompt_tokens=prompt_tokens,
        context_limit=selected_context_limit,
        context_reserve=context_reserve,
    )

    generate_fn = getattr(model, "generate_base", None)
    generation_path = "generate_base"
    if not callable(generate_fn):
        generate_fn = getattr(model, "generate", None)
        generation_path = "generate"
    if not callable(generate_fn):
        raise TypeError("model must expose generate_base or generate")

    def run_attempt(active_prompt: str, active_encoded: dict, active_budget: int,
                    *, retry: bool, attempt_time: float | None) -> dict:
        active_inputs = active_encoded["encoding"]
        active_prompt_tokens = int(active_inputs["input_ids"].shape[-1])
        stopper = _StopOnRepetition(active_prompt, tokenizer, active_prompt_tokens)
        generation_kwargs = {
            **active_inputs,
            "max_new_tokens": active_budget,
            "do_sample": bool(do_sample),
            "stopping_criteria": [stopper],
        }
        if attempt_time is not None:
            generation_kwargs["max_time"] = float(attempt_time)
        if retry:
            # Conservative decoding controls; this is a single bounded retry, not a loop.
            generation_kwargs["repetition_penalty"] = 1.12
            generation_kwargs["no_repeat_ngram_size"] = 4

        started = time.perf_counter()
        with torch.inference_mode():
            output = generate_fn(**generation_kwargs)
        elapsed = max(time.perf_counter() - started, 1e-9)
        generated_ids, generated_count, answer = _decode_generation(
            output, active_prompt_tokens, tokenizer
        )
        quality = inspect_answer(
            active_prompt,
            answer,
            generated_tokens=generated_count,
            max_new_tokens=active_budget,
            elapsed_seconds=elapsed,
            max_time_seconds=attempt_time,
        )
        return {
        "status": (
            "ADAPTIVE_INFERENCE_COMPLETED"
            if not retry_performed or not final_quality["warnings"]
            else "ADAPTIVE_INFERENCE_NEEDS_REVIEW"
        ),
        "runtime": "neurocore_noexperts",
        "generation_path": generation_path,
        "task": task,
        "language_tag": language_tag,
        "prompt_tokens": prompt_tokens,
        "max_new_tokens": selected["max_new_tokens"],
        "generated_tokens": selected["generated_tokens"],
        "elapsed_seconds": round(selected["elapsed_seconds"], 4),
        "total_elapsed_seconds": round(elapsed_total, 4),
        "tokens_per_second": round(
            selected["generated_tokens"] / max(selected["elapsed_seconds"], 1e-9), 3
        ),
        "answer": selected["answer"],
        "quality_guard": final_quality,
        "adaptive_budget": budget.to_dict(),
        "model_context_limit": model_context_limit,
        "context_safe": (
            prompt_tokens + budget.effective_tokens + context_reserve
            <= selected_context_limit
        ),
        "chat_template_applied": bool(encoded.get("chat_template_applied", False)),
        "repetition_control": {
            "enabled": True,
            "early_stop": True,
            "retry_performed": retry_performed,
            "retry_trigger": retry_trigger,
            "max_retries": 1,
            "selected_attempt": selected_attempt,
            "attempts": [
                {
                    "attempt": i + 1,
                    "generated_tokens": item["generated_tokens"],
                    "elapsed_seconds": round(item["elapsed_seconds"], 4),
                    "stop_triggered": item["stop_triggered"],
                    "stop_reason": item["stop_reason"],
                    "stop_after_tokens": item["stop_after_tokens"],
                    "quality_guard": item["quality_guard"],
                }
                for i, item in enumerate(attempts)
            ],
        },
        "training_performed": False,
        "weights_modified": False,
        "device": str(next(backbone.parameters()).device) if any(True for _ in backbone.parameters()) else "unknown",
    }
