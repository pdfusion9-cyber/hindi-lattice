"""One-call end-to-end inference runner for the native Dhīr-NeuroCore model.

This composes the existing NeuroCore tokenizer metadata, task-to-expert mapping,
fixed-expert adapters, native Top-2 path and autoregressive generation.
It performs inference only; it does not train or calibrate experts/router.
"""
from __future__ import annotations

import time
from typing import Any

from adaptive_token_budget import choose_adaptive_budget
from quality_guard import inspect_answer
from test_time_compute import run_test_time_compute


VALID_MODES = {"task_expert", "top2", "base_dhir"}


def run_neurocore_inference(
    model: Any,
    tokenizer: Any,
    prompt: str,
    *,
    task: str,
    language_tag: str,
    mode: str = "task_expert",
    max_new_tokens: int = 32,
    do_sample: bool = False,
    adaptive_token_budget: bool = False,
    context_limit: int = 16384,
    context_reserve: int = 128,
    max_time_seconds: float | None = None,
    test_time_compute: bool = False,
    reasoning_effort: str = "auto",
    max_total_time_seconds: float = 120.0,
) -> dict[str, Any]:
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string")
    if mode not in VALID_MODES:
        raise ValueError(f"mode must be one of {sorted(VALID_MODES)}")
    if not 1 <= int(max_new_tokens) <= 4096:
        raise ValueError("max_new_tokens must be between 1 and 4096")
    if max_time_seconds is not None and not 1.0 <= float(max_time_seconds) <= 300.0:
        raise ValueError("max_time_seconds must be between 1 and 300")

    encode_chat = getattr(tokenizer, "encode_chat_with_metadata", None)
    if callable(encode_chat):
        encoded = encode_chat(
            prompt,
            role="user",
            task=task,
            language_tag=language_tag,
            return_tensors="pt",
        )
    else:
        # Compatibility path for lightweight test doubles and older tokenizers.
        encoded = tokenizer.encode_with_metadata(
            prompt,
            role="user",
            task=task,
            language_tag=language_tag,
            return_tensors="pt",
        )
        encoded["chat_template_applied"] = False
    inputs = encoded["encoding"]
    control = encoded["control_metadata"]
    text_meta = encoded["text_metadata"]
    suggested_expert = control.get("suggested_expert_id")
    prompt_length = int(inputs["input_ids"].shape[-1])
    budget_metadata = None
    effective_max_new_tokens = int(max_new_tokens)
    if adaptive_token_budget:
        budget = choose_adaptive_budget(
            prompt,
            task=task,
            prompt_tokens=prompt_length,
            context_limit=context_limit,
            context_reserve=context_reserve,
        )
        effective_max_new_tokens = budget.effective_tokens
        budget_metadata = budget.to_dict()

    generation_limits = {} if max_time_seconds is None else {"max_time": float(max_time_seconds)}

    if mode == "task_expert":
        if suggested_expert is None:
            raise ValueError("task has no registered fixed-expert mapping")
        generate_fn = lambda: model.generate(
            **inputs,
            max_new_tokens=effective_max_new_tokens,
            do_sample=do_sample,
            expert_id=int(suggested_expert),
            **generation_limits,
        )
        selected_expert = int(suggested_expert)
    elif mode == "top2":
        generate_fn = lambda: model.generate(
            **inputs,
            max_new_tokens=effective_max_new_tokens,
            do_sample=do_sample,
            **generation_limits,
        )
        selected_expert = None
    else:
        generate_base = getattr(model, "generate_base", None)
        if not callable(generate_base):
            raise ValueError("base_dhir mode requires model.generate_base to bypass adapter hooks")
        generate_fn = lambda: generate_base(
            **inputs,
            max_new_tokens=effective_max_new_tokens,
            do_sample=do_sample,
            **generation_limits,
        )
        selected_expert = None

    if test_time_compute and mode == "base_dhir":
        compute = run_test_time_compute(
            model,
            tokenizer,
            prompt,
            task=task,
            language_tag=language_tag,
            effort=reasoning_effort,
            max_new_tokens=effective_max_new_tokens,
            max_total_time_seconds=max_total_time_seconds,
            context_limit=context_limit,
            context_reserve=context_reserve,
        )
        answer = compute.get("answer") or ""
        return {
            "status": compute["status"],
            "mode": mode,
            "task": task,
            "language_tag": language_tag,
            "tokenizer": encoded.get("tokenizer_name"),
            "tokenizer_vocab_sha256": encoded.get("tokenizer_vocab_sha256"),
            "token_ids_unchanged": bool(encoded.get("token_ids_unchanged")),
            "chat_template_applied": bool(encoded.get("chat_template_applied", False)),
            "prompt_tokens": prompt_length,
            "max_new_tokens": effective_max_new_tokens,
            "test_time_compute": True,
            "reasoning_effort": reasoning_effort,
            "compute_plan": compute.get("compute_plan"),
            "reasoning_passes": compute.get("reasoning_passes"),
            "pass_reports": compute.get("pass_reports"),
            "total_generated_tokens": compute.get("total_generated_tokens"),
            "elapsed_seconds": compute.get("elapsed_seconds"),
            "answer": answer,
            "quality_guard": inspect_answer(
                prompt, answer,
                generated_tokens=int(compute.get("total_generated_tokens") or 0),
                max_new_tokens=effective_max_new_tokens,
                elapsed_seconds=float(compute.get("elapsed_seconds") or 0.0),
                max_time_seconds=max_total_time_seconds,
            ),
            "verification": "SAME_MODEL_SELF_REVIEW_ONLY",
            "independent_fact_verification": False,
            "training_performed": False,
            "weights_modified": False,
        }

    start = time.perf_counter()
    output = generate_fn()
    elapsed = max(time.perf_counter() - start, 1e-9)
    sequences = getattr(output, "sequences", output)
    if isinstance(sequences, dict):
        sequences = sequences["sequences"]
    if not hasattr(sequences, "shape") or len(sequences.shape) != 2:
        raise TypeError("model.generate must return a rank-2 token tensor or generation output")
    generated_ids = sequences[0, prompt_length:]
    generated_count = int(generated_ids.numel())
    if generated_count < 1:
        raise RuntimeError("model generated no new tokens")

    answer = tokenizer.decode(
        generated_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )
    quality = inspect_answer(
        prompt,
        answer,
        generated_tokens=generated_count,
        max_new_tokens=effective_max_new_tokens,
        elapsed_seconds=elapsed,
        max_time_seconds=max_time_seconds,
    )
    return {
        "status": "INFERENCE_COMPLETED",
        "mode": mode,
        "task": task,
        "language_tag": language_tag,
        "detected_script": text_meta.get("dominant_script"),
        "tokenizer": encoded.get("tokenizer_name"),
        "tokenizer_vocab_sha256": encoded.get("tokenizer_vocab_sha256"),
        "token_ids_unchanged": bool(encoded.get("token_ids_unchanged")),
        "chat_template_applied": bool(encoded.get("chat_template_applied", False)),
        "suggested_expert_id": suggested_expert,
        "suggested_expert_name": control.get("suggested_expert_name"),
        "selected_expert_id": selected_expert,
        "router_status": (
            "UNTRAINED_NOT_QUALITY_VALIDATED" if mode == "top2" else None
        ),
        "prompt_tokens": prompt_length,
        "max_new_tokens": effective_max_new_tokens,
        "max_time_seconds": max_time_seconds,
        "adaptive_token_budget": bool(adaptive_token_budget),
        "adaptive_budget": budget_metadata,
        "generated_tokens": generated_count,
        "elapsed_seconds": round(elapsed, 4),
        "tokens_per_second": round(generated_count / elapsed, 3),
        "answer": answer,
        "quality_guard": quality,
        "training_performed": False,
    }
