"""Adaptive generation entry point for the NeuroCore no-Experts runtime.

Works with either the BF16 Dhīr-backed runtime or a loaded packed-W158
checkpoint because both expose the same direct generate_base interface.
It changes generation limits only; it never edits model weights.
"""
from __future__ import annotations

import time
from typing import Any

import torch

from quality_guard import inspect_answer
from human_constitution import (
    CHARTER_ID,
    CHARTER_VERSION,
    build_constitutional_review,
    build_constitutional_system_prompt,
)

from adaptive_token_budget import (
    DEFAULT_CONTEXT_LIMIT,
    DEFAULT_CONTEXT_RESERVE,
    choose_adaptive_budget,
)


def _safe_device(backbone: Any) -> str:
    """Return a model device without requiring a torch.nn.Module test double."""
    parameters = getattr(backbone, "parameters", None)
    if not callable(parameters):
        return "unknown"
    try:
        return str(next(parameters()).device)
    except (StopIteration, TypeError, AttributeError):
        return "unknown"


def _backbone_and_context_limit(model: Any) -> tuple[Any, int]:
    backbone = getattr(model, "backbone", model)
    config = getattr(backbone, "config", None)
    raw_limit = getattr(config, "max_position_embeddings", None)
    if raw_limit is None:
        raw_limit = getattr(model, "facts", {}).get(
            "max_position_embeddings", DEFAULT_CONTEXT_LIMIT
        )
    return backbone, int(raw_limit)


def generate_adaptive(
    model: Any,
    tokenizer: Any,
    prompt: str,
    *,
    task: str = "general",
    language_tag: str = "hi",
    context_limit: int | None = None,
    context_reserve: int = DEFAULT_CONTEXT_RESERVE,
    do_sample: bool = False,
    max_time_seconds: float | None = None,
    max_new_tokens_cap: int | None = None,
    use_human_constitution: bool = True,
) -> dict[str, Any]:
    """Generate through NeuroCore using a safe, task-sensitive output ceiling.

    The underlying model may be BF16 or packed W158. For the no-Experts
    runtime this deliberately calls generate_base when available, keeping
    inference on the direct pretrained backbone without router/adapters.
    """
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string")
    if not isinstance(task, str) or not task.strip():
        raise ValueError("task must be a non-empty string")
    if max_time_seconds is not None and not 1.0 <= float(max_time_seconds) <= 300.0:
        raise ValueError("max_time_seconds must be between 1 and 300")
    if max_new_tokens_cap is not None and not 1 <= int(max_new_tokens_cap) <= 4096:
        raise ValueError("max_new_tokens_cap must be between 1 and 4096")

    constitutional_prompt = (
        build_constitutional_system_prompt(language_tag)
        if use_human_constitution else None
    )

    def encode_request(text: str) -> dict[str, Any]:
        encode_chat = getattr(tokenizer, "encode_chat_with_metadata", None)
        if callable(encode_chat):
            try:
                result = encode_chat(
                    text,
                    role="user",
                    task=task,
                    language_tag=language_tag,
                    system_prompt=constitutional_prompt,
                    return_tensors="pt",
                )
                result.setdefault(
                    "system_prompt_transport",
                    "native_system_role" if constitutional_prompt else "none",
                )
                return result
            except TypeError as exc:
                # Backward-compatible wrapper: explicitly prefix the system
                # guidance rather than silently dropping the charter.
                if "system_prompt" not in str(exc):
                    raise
        encode = getattr(tokenizer, "encode_with_metadata", None)
        if not callable(encode):
            raise TypeError("tokenizer must expose encode_chat_with_metadata or encode_with_metadata")
        fallback_text = (
            constitutional_prompt + "\n\nUSER REQUEST:\n" + text
            if constitutional_prompt else text
        )
        result = encode(
            fallback_text,
            role="user",
            task=task,
            language_tag=language_tag,
            return_tensors="pt",
        )
        result["chat_template_applied"] = False
        result["system_prompt_transport"] = (
            "prefixed_user_text_fallback" if constitutional_prompt else "none"
        )
        return result

    encoded = encode_request(prompt)

    inputs = encoded.get("encoding")
    # Hugging Face BatchEncoding implements Mapping, not necessarily dict.
    from collections.abc import Mapping
    if not isinstance(inputs, Mapping) or "input_ids" not in inputs:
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
    effective_tokens = (
        min(budget.effective_tokens, int(max_new_tokens_cap))
        if max_new_tokens_cap is not None else budget.effective_tokens
    )
    if prompt_tokens + effective_tokens + context_reserve > selected_context_limit:
        raise ValueError("insufficient context headroom for capped generation")

    generate_fn = getattr(model, "generate_base", None)
    generation_path = "generate_base"
    if not callable(generate_fn):
        generate_fn = getattr(model, "generate", None)
        generation_path = "generate"
    if not callable(generate_fn):
        raise TypeError("model must expose generate_base or generate")

    generation_kwargs = {
        **inputs,
        "max_new_tokens": effective_tokens,
        "do_sample": bool(do_sample),
    }
    if max_time_seconds is not None:
        generation_kwargs["max_time"] = float(max_time_seconds)

    started = time.perf_counter()
    with torch.inference_mode():
        output = generate_fn(**generation_kwargs)
    elapsed = max(time.perf_counter() - started, 1e-9)

    sequences = getattr(output, "sequences", output)
    if isinstance(sequences, dict):
        sequences = sequences.get("sequences")
    if sequences is None or len(sequences.shape) != 2 or int(sequences.shape[0]) != 1:
        raise TypeError("model generation must return a rank-2 single-sequence tensor")

    generated_ids = sequences[0, prompt_tokens:]
    generated_count = int(generated_ids.numel())
    answer = tokenizer.decode(
        generated_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )
    quality = inspect_answer(
        prompt,
        answer,
        generated_tokens=generated_count,
        max_new_tokens=effective_tokens,
        elapsed_seconds=elapsed,
        max_time_seconds=max_time_seconds,
    )
    return {
        "status": "ADAPTIVE_INFERENCE_COMPLETED",
        "runtime": "neurocore_noexperts",
        "generation_path": generation_path,
        "task": task,
        "language_tag": language_tag,
        "prompt_tokens": prompt_tokens,
        "max_new_tokens": budget.effective_tokens,
        "generated_tokens": generated_count,
        "elapsed_seconds": round(elapsed, 4),
        "tokens_per_second": round(generated_count / elapsed, 3),
        "answer": answer,
        "quality_guard": quality,
        "adaptive_budget": budget.to_dict(),
        "model_context_limit": model_context_limit,
        "context_safe": (
            prompt_tokens + effective_tokens + context_reserve
            <= selected_context_limit
        ),
        "chat_template_applied": bool(encoded.get("chat_template_applied", False)),
        "human_constitution": {
            "enabled": bool(use_human_constitution),
            "charter_id": CHARTER_ID if use_human_constitution else None,
            "charter_version": CHARTER_VERSION if use_human_constitution else None,
            "system_prompt_transport": encoded.get("system_prompt_transport", "none"),
            "review": build_constitutional_review(
                prompt, answer, language_tag=language_tag
            ) if use_human_constitution else None,
        },
        "training_performed": False,
        "weights_modified": False,
        "device": _safe_device(backbone),
    }
