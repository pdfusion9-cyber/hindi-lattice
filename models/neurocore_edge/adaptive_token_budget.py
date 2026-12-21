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
_MATH_COMPLEXITY_MARKERS = (
    "each", "every", "per", "twice", "double", "half", "left over",
    "remaining", "altogether", "combined", "difference", "average",
    "percentage", "percent", "ratio", "rate", "profit", "interest",
    "speed", "distance", "area", "volume", "equally", "shared",
    "before", "after", "then", "finally", "more than", "less than",
    "प्रत्येक", "हर", "कुल", "शेष", "बचा हुआ", "अंतर", "औसत",
    "प्रतिशत", "अनुपात", "दर", "गति", "दूरी", "क्षेत्रफल", "आयतन",
    "साझा", "बराबर", "पहले", "बाद", "फिर",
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
        # A reasoning task label is only a light prior. It must not make the
        # 1,024-token tier unreachable for a genuinely simple prompt.
        score += 1
        reasons.append("reasoning_task")

    reasoning_markers = [m for m in _HIGH_COMPLEXITY_MARKERS if m in text]
    if reasoning_markers:
        score += min(3, len(reasoning_markers))
        reasons.append("reasoning_language:" + ",".join(reasoning_markers[:5]))

    math_markers = [m for m in _MATH_COMPLEXITY_MARKERS if m in text]
    if math_markers:
        score += min(3, len(math_markers))
        reasons.append("math_structure:" + ",".join(math_markers[:6]))

    numeric_mentions = re.findall(
        r"(?<!\w)(?:[$£€₹]\s*)?\d+(?:,\d{3})*(?:\.\d+)?%?",
        prompt,
    )
    if len(numeric_mentions) >= 9:
        score += 3
        reasons.append("many_numeric_quantities")
    elif len(numeric_mentions) >= 6:
        score += 2
        reasons.append("several_numeric_quantities")
    elif len(numeric_mentions) >= 3:
        score += 1
        reasons.append("multiple_numeric_quantities")

    numbered = len(re.findall(r"(?m)^\s*(?:\d+[.)]|[-*])\s+", prompt))
    if numbered >= 3:
        score += 1
        reasons.append("multi_item_structure")

    arithmetic_ops = len(re.findall(r"(?<!\w)[+*/=]|(?<!\w)-(?!\w)", prompt))
    if arithmetic_ops >= 3:
        score += 2
        reasons.append("multiple_arithmetic_operators")
    elif arithmetic_ops >= 2:
        score += 1
        reasons.append("arithmetic_expression")

    conditions = len(re.findall(
        r"\b(?:if|when|before|after|while|until|unless|otherwise|then)\b",
        text,
    ))
    if conditions >= 2:
        score += 1
        reasons.append("multiple_conditions")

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

    Prompt language, quantitative complexity, conditional structure and
    encoded prompt length contribute to the deterministic budget. A long
    prompt reduces available context headroom. The selector fails closed if
    the 1,024-token minimum cannot fit safely; it never silently truncates.
    """
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string")
    if not isinstance(task, str) or not task.strip():
        raise ValueError("task must be a non-empty string")
    if isinstance(prompt_tokens, bool) or int(prompt_tokens) < 1:
        raise ValueError("prompt_tokens must be at least 1")
    if int(context_limit) < 1 or int(context_reserve) < 0:
        raise ValueError("invalid context limit or reserve")

    score, reasons = _complexity(prompt, task)
    if score <= 1:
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
