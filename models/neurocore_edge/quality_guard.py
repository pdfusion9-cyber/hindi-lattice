"""Conservative output-quality guardrails for NeuroCore inference.

These checks flag observable generation problems; they are not a semantic
truth detector and never rewrite or silently retry the model's answer.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Any


def normalize_for_guard(text: str) -> str:
    value = unicodedata.normalize("NFKC", text).casefold()
    chars = []
    for char in value:
        category = unicodedata.category(char)
        if category[0] in ("L", "M", "N"):
            chars.append(char)
        elif category == "Cf":
            # Ignore invisible Unicode format controls (including ZWJ/ZWNJ)
            # so Indic conjuncts normalize identically with or without them.
            continue
        else:
            chars.append(" ")
    return " ".join("".join(chars).split())


def _repeated_lines(answer: str) -> list[str]:
    seen: set[str] = set()
    repeated: list[str] = []
    for line in answer.splitlines():
        normalized = normalize_for_guard(line)
        if len(normalized) >= 20:
            if normalized in seen and normalized not in repeated:
                repeated.append(normalized[:100])
            seen.add(normalized)
    return repeated


def inspect_answer(
    prompt: str,
    answer: str,
    *,
    generated_tokens: int,
    max_new_tokens: int,
    elapsed_seconds: float,
    max_time_seconds: float | None = None,
) -> dict[str, Any]:
    """Return explainable quality flags, not a correctness score."""
    if generated_tokens < 0 or max_new_tokens < 1:
        raise ValueError("invalid token counts")
    if elapsed_seconds < 0:
        raise ValueError("elapsed_seconds cannot be negative")

    warnings: list[str] = []
    details: dict[str, Any] = {}

    normalized_prompt = normalize_for_guard(prompt)
    normalized_answer = normalize_for_guard(answer)
    prompt_echo = bool(
        len(normalized_prompt) >= 18 and normalized_prompt in normalized_answer
    )
    if prompt_echo:
        warnings.append("prompt_echo_detected")
    details["prompt_echo_detected"] = prompt_echo

    repeated_lines = _repeated_lines(answer)
    if repeated_lines:
        warnings.append("repeated_output_lines_detected")
    details["repeated_output_lines"] = repeated_lines

    empty_answer = not answer.strip()
    if empty_answer:
        warnings.append("empty_answer")
    details["empty_answer"] = empty_answer

    token_limit_reached = generated_tokens >= max_new_tokens
    if token_limit_reached:
        warnings.append("output_token_limit_reached")
    details["output_token_limit_reached"] = token_limit_reached

    likely_time_limit = bool(
        max_time_seconds is not None
        and elapsed_seconds >= float(max_time_seconds) * 0.95
        and not token_limit_reached
    )
    if likely_time_limit:
        warnings.append("likely_wall_clock_limit")
    details["likely_wall_clock_limit"] = likely_time_limit

    unclosed_code_fence = answer.count("```") % 2 == 1
    if unclosed_code_fence:
        warnings.append("unclosed_code_fence")
    details["unclosed_code_fence"] = unclosed_code_fence

    stripped = answer.rstrip()
    trailing_connector = bool(re.search(
        r"(?:\b(?:and|or|but|because|therefore|which|that|with|to|of)|"
        r"(?:और|लेकिन|क्योंकि|इसलिए|तथा|एवं|कि|से))\s*[,;:—-]*$",
        stripped,
        flags=re.IGNORECASE,
    ))
    if trailing_connector:
        warnings.append("possible_trailing_fragment")
    details["possible_trailing_fragment"] = trailing_connector

    incomplete_flags = {
        "empty_answer",
        "output_token_limit_reached",
        "likely_wall_clock_limit",
        "unclosed_code_fence",
        "possible_trailing_fragment",
    }
    possible_incomplete = any(flag in incomplete_flags for flag in warnings)
    return {
        "status": "NEEDS_REVIEW" if warnings else "NO_OBVIOUS_OUTPUT_ISSUE",
        "possible_incomplete": possible_incomplete,
        "warnings": warnings,
        "details": details,
        "human_review_required_for_factual_accuracy": True,
        "note": (
            "Heuristic diagnostics only. A clean result does not prove factual "
            "correctness, reasoning validity, or instruction compliance."
        ),
    }
