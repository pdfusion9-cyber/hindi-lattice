"""Two-pass model self-review for NeuroCore.

The second pass may catch some errors, but it is not independent verification.
This module does not change weights, tokenizer vocabulary, or training state.
"""
from __future__ import annotations

from typing import Any
import re
import unicodedata
from difflib import SequenceMatcher

from adaptive_generation import generate_adaptive


def build_self_check_prompt(question: str, draft: str, language_tag: str = "hi") -> str:
    """Build a concise review-and-rewrite instruction; never request private reasoning."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string")
    if not isinstance(draft, str) or not draft.strip():
        raise ValueError("draft must be a non-empty string")

    if (language_tag or "").lower().startswith("hi"):
        instructions = (
            "आप अपने पहले मसौदे की आलोचनात्मक जाँच कर रहे हैं। मसौदे को सही मानकर न चलें। "
            "मूल प्रश्न को स्वतंत्र रूप से फिर हल करें। गणना, तार्किक निष्कर्ष, परिभाषाएँ, "
            "इकाइयाँ, कालक्रम, कारण-परिणाम और वैज्ञानिक तथ्य जाँचें। ज्ञात तथ्य और अनिश्चित "
            "बात में स्पष्ट अंतर रखें। जहाँ निश्चितता न हो, अनिश्चितता स्वीकार करें। "
            "गलत दावे सुधारें और सही जानकारी बनाए रखें। बिना आधार के संदर्भ या तथ्य न गढ़ें। "
            "केवल संशोधित अंतिम उत्तर दें; निजी आंतरिक विचार या छिपी हुई reasoning न लिखें।"
        )
        return (
            f"{instructions}\n\nमूल प्रश्न:\n{question}\n\nपहला मसौदा:\n{draft}\n\n"
            "अब केवल संशोधित अंतिम उत्तर प्रस्तुत करें।"
        )

    instructions = (
        "You are critically reviewing your own first draft. Do not assume the draft is correct. "
        "Solve the original request independently. Check calculations, logical entailment, "
        "definitions, units, chronology, cause and effect, and scientific claims. Distinguish "
        "established facts from uncertainty; acknowledge uncertainty when warranted. Correct "
        "errors while preserving sound content. Do not invent sources or facts. Return only "
        "the revised final answer; do not reveal private internal reasoning."
    )
    return (
        f"{instructions}\n\nOriginal question:\n{question}\n\nFirst draft:\n{draft}\n\n"
        "Return only the revised final answer."
    )


def normalize_answer_for_comparison(answer: str) -> str:
    """Remove presentation-only wrapper text before comparing two answers."""
    value = unicodedata.normalize("NFKC", answer).casefold().strip()
    value = re.sub(
        r"^(?:संशोधित अंतिम उत्तर|revised final answer)\s*:\s*",
        "",
        value,
        flags=re.IGNORECASE,
    )
    return " ".join(value.split())


def compare_revision(draft_answer: str, final_answer: str) -> dict[str, Any]:
    """Measure textual change only; never treat it as a correctness score."""
    before = normalize_answer_for_comparison(draft_answer)
    after = normalize_answer_for_comparison(final_answer)
    similarity = SequenceMatcher(None, before, after, autojunk=False).ratio()
    changed = before != after
    return {
        "answer_changed": changed,
        "normalized_similarity": round(similarity, 6),
        "self_review_effectiveness": (
            "TEXT_CHANGED_NOT_VALIDATED" if changed else "NO_TEXTUAL_CHANGE"
        ),
        "semantic_improvement": "NOT_ESTABLISHED",
    }


def _metrics(result: dict[str, Any]) -> dict[str, Any]:
    return {
        "status": result.get("status"),
        "generated_tokens": result.get("generated_tokens"),
        "elapsed_seconds": result.get("elapsed_seconds"),
        "tokens_per_second": result.get("tokens_per_second"),
        "quality_guard": result.get("quality_guard"),
        "adaptive_budget": result.get("adaptive_budget"),
        "training_performed": result.get("training_performed"),
        "weights_modified": result.get("weights_modified"),
    }


def generate_with_self_correction(
    model: Any,
    tokenizer: Any,
    prompt: str,
    *,
    task: str = "chat",
    language_tag: str = "hi",
    max_time_seconds: float | None = 120.0,
    use_human_constitution: bool = True,
) -> dict[str, Any]:
    """Generate a draft, then ask the same model to review and rewrite it.

    The final status explicitly identifies this as same-model self-review, not
    external fact-checking, a verifier model, or a guarantee of correctness.
    """
    draft = generate_adaptive(
        model,
        tokenizer,
        prompt,
        task=task,
        language_tag=language_tag,
        max_time_seconds=max_time_seconds,
        use_human_constitution=use_human_constitution,
    )
    if draft.get("status") != "ADAPTIVE_INFERENCE_COMPLETED":
        return {
            "status": "SELF_CORRECTION_NOT_RUN",
            "reason": "draft_generation_incomplete",
            "draft": _metrics(draft),
            "final_answer": None,
            "verification": "NOT_AVAILABLE",
            "training_performed": False,
            "weights_modified": False,
        }
    if draft.get("training_performed") is not False or draft.get("weights_modified") is not False:
        raise RuntimeError("draft pass unexpectedly reports model modification")

    review_prompt = build_self_check_prompt(prompt, draft.get("answer", ""), language_tag)
    review = generate_adaptive(
        model,
        tokenizer,
        review_prompt,
        task=task,
        language_tag=language_tag,
        max_time_seconds=max_time_seconds,
        use_human_constitution=use_human_constitution,
    )
    if review.get("status") != "ADAPTIVE_INFERENCE_COMPLETED":
        return {
            "status": "SELF_CORRECTION_NOT_COMPLETED",
            "reason": "review_generation_incomplete",
            "draft": _metrics(draft),
            "review": _metrics(review),
            "draft_answer": draft.get("answer"),
            "final_answer": None,
            "verification": "NOT_AVAILABLE",
            "training_performed": False,
            "weights_modified": False,
        }
    if review.get("training_performed") is not False or review.get("weights_modified") is not False:
        raise RuntimeError("review pass unexpectedly reports model modification")

    return {
        "status": "SELF_REVIEW_COMPLETED",
        "draft_answer": draft.get("answer"),
        "final_answer": review.get("answer"),
        "draft": _metrics(draft),
        "review": _metrics(review),
        "passes": 2,
        "revision_comparison": compare_revision(
            draft.get("answer", ""), review.get("answer", "")
        ),
        "verification": "SAME_MODEL_SELF_REVIEW_ONLY",
        "independent_fact_verification": False,
        "human_review_required": True,
        "training_performed": False,
        "weights_modified": False,
        "tokenizer_vocab_modified": False,
        "note": (
            "The second pass may catch or introduce errors. It is not an independent "
            "verifier and does not establish factual correctness."
        ),
    }
