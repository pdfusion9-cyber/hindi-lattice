"""Deterministic adaptive generation-token budgeting for NeuroCore.

This module allocates an OUTPUT token ceiling; it does not force the model
to emit that many tokens and does not alter pretrained weights.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import re
from typing import Any

BUDGET_LEVELS = (1024, 1536, 2048, 3072, 4096)
DEFAULT_CONTEXT_LIMIT = 16384
DEFAULT_CONTEXT_RESERVE = 128

_REASONING_TASK_MARKERS = (
    "reason", "math", "logic", "planning", "self_correction",
    "multi_step", "analysis", "coding", "proof",
)
_HIGH_COMPLEXITY_MARKERS = (
    "कदम", "चरण", "तर्क", "गणना", "सिद्ध", "योजना", "तुलना",
    "विश्लेषण", "कारण", "विकल्प", "जोखिम", "उदाहरण",
    "step-by-step", "compare", "analyze", "analyse", "derive",
    "calculate", "prove", "plan", "evaluate", "trade-off",
)


@dataclass(frozen=True)
class AdaptiveBudget:
    requested_tokens: int
    effective_tokens: int
    budget_level: str
    complexity_score: int
    prompt_tokens: int
    context_limit: int
    context_reserve: int
    context_headroom: int
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _complexity(prompt: str, task: str) -> tuple[int, list[str]]:
    text = prompt.casefold()
    task_text = task.casefold()
    score = 0
    reasons: list[str] = []

    if any(marker in task_text for marker in _REASONING_TASK_MARKERS):
        score += 2
        reasons.append("reasoning_task")

    markers = [m for m in _HIGH_COMPLEXITY_MARKERS if m in text]
    if markers:
        score += min(3, len(markers))
        reasons.append("complexity_language:" + ",".join(markers[:5]))

    numbered = len(re.findall(r"(?m)^\s*(?:\d+[.)]|[-*])\s+", prompt))
    if numbered >= 3:
        score += 1
        reasons.append("multi_item_structure")

    arithmetic_ops = len(re.findall(r"(?<!\w)[+*/=]|(?<!\w)-(?!\w)", prompt))
    if arithmetic_ops >= 2:
        score += 1
        reasons.append("multi_operation_expression")

    sentence_count = len([x for x in re.split(r"[.!?।]+", prompt) if x.strip()])
    if sentence_count >= 4:
        score += 1
        reasons.append("multi_sentence_prompt")

    word_count = len(prompt.split())
    if word_count >= 120:
        score += 2
        reasons.append("long_prompt")
    elif word_count >= 60:
        score += 1
        reasons.append("medium_long_prompt")

    return score, reasons


def choose_adaptive_budget(
    prompt: str,
    *,
    task: str = "general",
    prompt_tokens: int,
    context_limit: int = DEFAULT_CONTEXT_LIMIT,
    context_reserve: int = DEFAULT_CONTEXT_RESERVE,
) -> AdaptiveBudget:
    """Choose a 1,024–4,096 output ceiling within the context window.

    A long prompt reduces available context headroom, but never silently
    returns less than the minimum tier: it fails closed if 1,024 tokens
    cannot fit safely.
    """
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string")
    if not isinstance(task, str) or not task.strip():
        raise ValueError("task must be a non-empty string")
    if int(prompt_tokens) < 1:
        raise ValueError("prompt_tokens must be at least 1")
    if int(context_limit) < 1 or int(context_reserve) < 0:
        raise ValueError("invalid context limit or reserve")

    score, reasons = _complexity(prompt, task)
    if score <= 0:
        requested = 1024
    elif score <= 2:
        requested = 1536
    elif score <= 4:
        requested = 2048
    elif score <= 6:
        requested = 3072
    else:
        requested = 4096

    headroom = int(context_limit) - int(prompt_tokens) - int(context_reserve)
    if headroom < BUDGET_LEVELS[0]:
        raise ValueError(
            "insufficient context headroom for the 1,024-token minimum: "
            f"available={headroom}"
        )

    effective = min(requested, headroom)
    # Preserve the advertised discrete tiers; if headroom falls between tiers,
    # choose the largest tier that safely fits.
    fitting = [level for level in BUDGET_LEVELS if level <= effective]
    effective = max(fitting)

    return AdaptiveBudget(
        requested_tokens=requested,
        effective_tokens=effective,
        budget_level=f"{effective}_max_new_tokens",
        complexity_score=score,
        prompt_tokens=int(prompt_tokens),
        context_limit=int(context_limit),
        context_reserve=int(context_reserve),
        context_headroom=headroom,
        reasons=tuple(reasons or ["simple_prompt"]),
    )
