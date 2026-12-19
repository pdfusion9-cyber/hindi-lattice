"""Prompt-aware NeuroCore inference with optional verified adapter activation.

The base Dhīr model is always executed. Adapter weights are separately loaded,
hash-pinned, and applied through temporary hooks. No adapter is merged into the
canonical checkpoint. Streaming UI callers may use preview_prompt_activation()
from dynamic_weight_activation for debounced prefix planning.
"""
from __future__ import annotations

from typing import Any

from dynamic_weight_activation import (
    DynamicWeightActivationController,
    preview_prompt_activation,
)
from adaptive_generation import generate_adaptive


def generate_prompt_aware(
    model: Any,
    tokenizer: Any,
    prompt: str,
    *,
    task: str = "general",
    language_tag: str = "hi",
    activation_controller: DynamicWeightActivationController | None = None,
    context_limit: int | None = None,
    context_reserve: int = 128,
    do_sample: bool = False,
    max_time_seconds: float | None = None,
    use_human_constitution: bool = True,
) -> dict[str, Any]:
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string")
    catalog = activation_controller.catalog() if activation_controller else {}
    plan = preview_prompt_activation(
        prompt,
        task=task,
        language_tag=language_tag,
        available_adapters=catalog,
    )
    selected = plan["selected_adapter_ids"]
    base = getattr(model, "backbone", model)
    if activation_controller is not None and activation_controller.backbone is not base:
        raise ValueError("activation controller is attached to a different model backbone")

    if activation_controller is None:
        result = generate_adaptive(
            model,
            tokenizer,
            prompt,
            task=task,
            language_tag=language_tag,
            context_limit=context_limit,
            context_reserve=context_reserve,
            do_sample=do_sample,
            max_time_seconds=max_time_seconds,
            use_human_constitution=use_human_constitution,
        )
    else:
        with activation_controller.activation_scope(selected):
            result = generate_adaptive(
                model,
                tokenizer,
                prompt,
                task=task,
                language_tag=language_tag,
                context_limit=context_limit,
                context_reserve=context_reserve,
                do_sample=do_sample,
                max_time_seconds=max_time_seconds,
                use_human_constitution=use_human_constitution,
            )

    result["prompt_activation"] = {
        **plan,
        "preview_only": False,
        "runtime_adapter_activation": selected,
        "active_adapter_ids_after_generation": (
            activation_controller.active_adapter_ids()
            if activation_controller is not None else []
        ),
        "base_dense_backbone_always_active": True,
        "base_checkpoint_modified": False,
        "adapter_weights_merged": False,
    }
    return result
