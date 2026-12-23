"""Bounded test-time compute using one frozen NeuroCore/Dhīr model.

This is token-space self-review/refinement, not a trained latent recurrent block.
It reuses one loaded model instance and never changes weights or tokenizer state.
"""
from __future__ import annotations

from dataclasses import dataclass
import re
import time
import unicodedata
from typing import Any, Callable

from adaptive_generation import generate_adaptive


@dataclass(frozen=True)
class ComputePlan:
    effort: str
    passes: int
    complexity_score: int
    reason: str
    draft_tokens: int
    critique_tokens: int
    final_tokens: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "effort": self.effort,
            "passes": self.passes,
            "complexity_score": self.complexity_score,
            "reason": self.reason,
            "draft_tokens": self.draft_tokens,
            "critique_tokens": self.critique_tokens,
            "final_tokens": self.final_tokens,
            "same_model_reused": True,
            "additional_model_loaded": False,
        }


_REASONING_TASKS = (
    "reason", "math", "logic", "science", "coding", "planning", "proof",
    "multi_step", "critical", "analysis",
)
_COMPLEX_MARKERS = (
    "step by step", "multi-step", "compare", "contrast", "derive", "prove",
    "calculate", "evaluate", "analyze", "analyse", "plan", "debug",
    "कदम दर कदम", "चरणबद्ध", "तर्क", "विश्लेषण", "तुलना", "गणना",
    "सिद्ध", "कारण", "योजना", "जाँचें", "सत्यापित", "समझाइए",
)


def _complexity(prompt: str, task: str) -> tuple[int, list[str]]:
    text = unicodedata.normalize("NFKC", prompt).casefold()
    task_text = str(task).casefold()
    score = 0
    reasons: list[str] = []
    if any(marker in task_text for marker in _REASONING_TASKS):
        score += 2
        reasons.append("reasoning_task")
    matches = [marker for marker in _COMPLEX_MARKERS if marker in text]
    if matches:
        score += min(3, len(matches))
        reasons.append("reasoning_language")
    numbers = re.findall(r"(?<!\w)\d+(?:[.,]\d+)?%?", text)
    if len(numbers) >= 3:
        score += 2
        reasons.append("multiple_quantities")
    elif len(numbers) >= 2:
        score += 1
        reasons.append("quantitative_prompt")
    conditions = re.findall(
        r"\b(?:if|when|unless|otherwise|before|after|while|then)\b|"
        r"यदि|जब|तब|अन्यथा|पहले|बाद",
        text,
    )
    if len(conditions) >= 2:
        score += 1
        reasons.append("multiple_conditions")
    clauses = len([part for part in re.split(r"[.!?।;]+", text) if part.strip()])
    if clauses >= 3:
        score += 1
        reasons.append("multiple_clauses")
    if len(prompt.split()) >= 55:
        score += 1
        reasons.append("long_prompt")
    return score, reasons


def select_compute_plan(
    prompt: str,
    *,
    task: str = "general",
    effort: str = "auto",
    max_new_tokens: int = 1024,
) -> ComputePlan:
    if effort not in {"fast", "auto", "deep"}:
        raise ValueError("effort must be fast, auto, or deep")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string")
    if not 1 <= int(max_new_tokens) <= 4096:
        raise ValueError("max_new_tokens must be between 1 and 4096")

    score, reasons = _complexity(prompt, task)
    if effort == "fast":
        passes = 1
        reason = "fast_mode_single_pass"
    elif effort == "deep":
        passes = 3
        reason = "explicit_deep_mode"
    elif score >= 2:
        passes = 2
        reason = "complexity_triggered_self_refinement"
    else:
        passes = 1
        reason = "simple_prompt_single_pass"

    # Per-pass token ceilings cap wasted deliberation. A caller's requested
    # ceiling is respected; later passes receive smaller bounded budgets.
    draft = int(max_new_tokens)
    critique = min(256, max(64, draft // 4))
    final = min(draft, 1024)
    return ComputePlan(
        effort=effort,
        passes=passes,
        complexity_score=score,
        reason=reason + (":" + ",".join(reasons) if reasons else ""),
        draft_tokens=draft,
        critique_tokens=critique,
        final_tokens=final,
    )


def _review_prompt(question: str, draft: str, language_tag: str) -> str:
    if str(language_tag).lower().startswith("hi"):
        return (
            "यह उसी प्रश्न का आपका पहला मसौदा है। मूल प्रश्न को फिर से ध्यान से जाँचें। "
            "गणना, तथ्य, इकाइयाँ, तर्क, छूटी हुई शर्तें और निष्कर्ष जाँचें। "
            "मसौदे को सही मानकर न चलें। जहाँ वास्तविक त्रुटि हो उसे सुधारें; "
            "जहाँ प्रमाण न हो वहाँ निश्चित दावा न करें। केवल बेहतर अंतिम उत्तर दें। "
            "निजी आंतरिक विचार न लिखें।\n\nमूल प्रश्न:\n"
            + question + "\n\nपहला मसौदा:\n" + draft
        )
    return (
        "Review your first draft against the original request. Recheck calculations, "
        "facts, units, logic, omitted conditions and conclusions. Do not assume the "
        "draft is correct. Correct actual errors, preserve supported content, and state "
        "uncertainty where needed. Return only the improved final answer. Do not reveal "
        "private internal reasoning.\n\nOriginal question:\n"
        + question + "\n\nFirst draft:\n" + draft
    )


def _critique_prompt(question: str, draft: str, language_tag: str) -> str:
    if str(language_tag).lower().startswith("hi"):
        return (
            "नीचे दिए उत्तर की संक्षिप्त गुणवत्ता-जाँच करें। केवल ठोस संभावित त्रुटियाँ, "
            "छूटी शर्तें, गलत गणना या अप्रमाणित दावे सूचीबद्ध करें। यदि कोई समस्या नहीं "
            "मिलती तो 'कोई ठोस त्रुटि नहीं मिली' लिखें। निजी आंतरिक विचार न लिखें।\n\n"
            "मूल प्रश्न:\n" + question + "\n\nमसौदा:\n" + draft
        )
    return (
        "Audit this draft. List only concrete possible errors, omitted constraints, "
        "incorrect calculations, or unsupported claims. If none are found, say "
        "'No concrete issue found'. Do not reveal private internal reasoning.\n\n"
        "Original request:\n" + question + "\n\nDraft:\n" + draft
    )


def _revision_prompt(
    question: str, draft: str, critique: str, language_tag: str
) -> str:
    if str(language_tag).lower().startswith("hi"):
        return (
            "अब मूल प्रश्न, पहला मसौदा और जाँच-रिपोर्ट साथ देखकर अंतिम उत्तर तैयार करें। "
            "जाँच-रिपोर्ट को भी अंधाधुंध सही न मानें; केवल उचित सुधार अपनाएँ। "
            "सही सामग्री बनाए रखें, त्रुटियाँ सुधारें और केवल अंतिम उत्तर दें।\n\n"
            "मूल प्रश्न:\n" + question + "\n\nपहला मसौदा:\n" + draft
            + "\n\nजाँच-रिपोर्ट:\n" + critique
        )
    return (
        "Produce the final answer using the original request, draft, and audit report. "
        "Do not blindly accept the audit: apply only justified corrections. Preserve "
        "sound content, correct errors, and return only the final answer.\n\n"
        "Original request:\n" + question + "\n\nDraft:\n" + draft
        + "\n\nAudit report:\n" + critique
    )


def _normalise(text: str) -> str:
    value = unicodedata.normalize("NFKC", str(text or "")).casefold()
    value = re.sub(r"\s+", " ", value).strip()
    return value


def run_test_time_compute(
    model: Any,
    tokenizer: Any,
    prompt: str,
    *,
    task: str = "general",
    language_tag: str = "hi",
    effort: str = "auto",
    max_new_tokens: int = 1024,
    max_total_time_seconds: float = 120.0,
    context_limit: int | None = None,
    context_reserve: int = 128,
    use_human_constitution: bool = True,
    generate_fn: Callable[..., dict[str, Any]] = generate_adaptive,
) -> dict[str, Any]:
    if not 2.0 <= float(max_total_time_seconds) <= 300.0:
        raise ValueError("max_total_time_seconds must be between 2 and 300")

    plan = select_compute_plan(
        prompt, task=task, effort=effort, max_new_tokens=max_new_tokens
    )
    started = time.perf_counter()
    deadline = started + float(max_total_time_seconds)
    pass_reports: list[dict[str, Any]] = []

    def run_pass(pass_prompt: str, token_cap: int, pass_name: str) -> str | None:
        remaining = deadline - time.perf_counter()
        if remaining < 1.0:
            return None
        kwargs: dict[str, Any] = {
            "task": task,
            "language_tag": language_tag,
            "max_time_seconds": max(1.0, remaining),
            "max_new_tokens_cap": token_cap,
            "use_human_constitution": use_human_constitution,
        }
        if context_limit is not None:
            kwargs["context_limit"] = context_limit
        kwargs["context_reserve"] = context_reserve
        result = generate_fn(model, tokenizer, pass_prompt, **kwargs)
        if result.get("status") != "ADAPTIVE_INFERENCE_COMPLETED":
            return None
        answer = str(result.get("answer") or "").strip()
        if not answer:
            return None
        pass_reports.append({
            "pass": pass_name,
            "generated_tokens": int(result.get("generated_tokens") or 0),
            "elapsed_seconds": float(result.get("elapsed_seconds") or 0.0),
            "max_new_tokens": int(result.get("max_new_tokens") or token_cap),
            "quality_guard": result.get("quality_guard"),
            "training_performed": result.get("training_performed", False),
            "weights_modified": result.get("weights_modified", False),
        })
        return answer

    draft = run_pass(prompt, plan.draft_tokens, "draft")
    if draft is None:
        return {
            "status": "TEST_TIME_COMPUTE_NOT_COMPLETED",
            "answer": None,
            "reasoning_passes": 0,
            "compute_plan": plan.to_dict(),
            "stop_reason": "draft_generation_incomplete_or_budget_exhausted",
            "training_performed": False,
            "weights_modified": False,
        }

    final_answer = draft
    stop_reason = "single_pass_plan"
    critique = None

    if plan.passes == 2:
        final_answer = run_pass(
            _review_prompt(prompt, draft, language_tag),
            plan.final_tokens,
            "self_review_and_refine",
        ) or draft
        stop_reason = (
            "stable_answer" if _normalise(final_answer) == _normalise(draft)
            else "refinement_completed"
        )
    elif plan.passes == 3:
        critique = run_pass(
            _critique_prompt(prompt, draft, language_tag),
            plan.critique_tokens,
            "critique",
        )
        if critique is not None:
            revised = run_pass(
                _revision_prompt(prompt, draft, critique, language_tag),
                plan.final_tokens,
                "revision",
            )
            if revised is not None:
                final_answer = revised
                stop_reason = (
                    "stable_answer" if _normalise(final_answer) == _normalise(draft)
                    else "critique_and_revision_completed"
                )
            else:
                stop_reason = "time_or_generation_budget_exhausted_after_critique"
        else:
            stop_reason = "time_or_generation_budget_exhausted_after_draft"

    elapsed = max(time.perf_counter() - started, 1e-9)
    return {
        "status": "TEST_TIME_COMPUTE_COMPLETED",
        "answer": final_answer,
        "draft_answer": draft,
        "critique": critique,
        "compute_plan": plan.to_dict(),
        "reasoning_passes": len(pass_reports),
        "pass_reports": pass_reports,
        "total_generated_tokens": sum(item["generated_tokens"] for item in pass_reports),
        "elapsed_seconds": round(elapsed, 4),
        "stop_reason": stop_reason,
        "same_model_reused": True,
        "additional_model_loaded": False,
        "independent_fact_verification": False,
        "human_review_required": True,
        "training_performed": False,
        "weights_modified": False,
        "tokenizer_vocab_modified": False,
        "note": (
            "Test-time compute uses bounded same-model text-space review/refinement. "
            "It is not a trained latent recurrent block and does not guarantee correctness."
        ),
    }
