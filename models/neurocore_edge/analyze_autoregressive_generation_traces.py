#!/usr/bin/env python3
"""Analyze saved Base/Pilot generation traces; no model loading or training.

The source Run #8 artifact stores at most 3,000 characters per generated text.
The report therefore labels reasoning/self-correction indicators as heuristic
and explicitly flags outputs whose captured text reached that ceiling.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from statistics import mean
from typing import Any

CORRECTION_MARKERS = (
    re.compile(r"\bactually\b", re.I),
    re.compile(r"\bwait\b", re.I),
    re.compile(r"\bcorrection\b", re.I),
    re.compile(r"\bi made a mistake\b", re.I),
    re.compile(r"\bi was wrong\b", re.I),
    re.compile(r"\blet me (?:re-?check|correct|recalculate|re-evaluate)\b", re.I),
    re.compile(r"\bthat was incorrect\b", re.I),
    re.compile(r"\bto correct myself\b", re.I),
    re.compile(r"\bon second thought\b", re.I),
    re.compile(r"\bmy earlier calculation\b", re.I),
)
STEP_LINE = re.compile(r"^\s*(?:step\s+\d+[:.)]?|\d+[.)]|(?:first|second|third|fourth|finally)[,:.]?)\s+", re.I)
MATH_LINE = re.compile(r"(?:\d\s*(?:\+|-|\*|/|÷|=)\s*\d|\b(?:therefore|thus|in total)\b)", re.I)
TRANSITION = re.compile(r"\b(?:first|second|next|then|therefore|thus|hence|finally|in total|so)\b", re.I)


def trace_metrics(text: str, capture_cap: int = 3000) -> dict[str, Any]:
    if not isinstance(text, str):
        raise ValueError("generated_text must be a string")
    lines = [re.sub(r"\s+", " ", line.strip()).casefold()
             for line in text.splitlines() if line.strip()]
    unique_lines = len(set(lines))
    repeated_line_ratio = ((len(lines) - unique_lines) / len(lines)) if lines else 0.0
    correction_hits = sum(len(pattern.findall(text)) for pattern in CORRECTION_MARKERS)
    return {
        "captured_characters": len(text),
        "capture_may_be_truncated": len(text) >= capture_cap,
        "nonempty_lines": len(lines),
        "unique_nonempty_lines": unique_lines,
        "repeated_line_ratio": repeated_line_ratio,
        "numbered_or_labeled_step_lines": sum(bool(STEP_LINE.search(line)) for line in text.splitlines()),
        "math_or_reasoning_lines": sum(bool(MATH_LINE.search(line)) for line in text.splitlines()),
        "reasoning_transition_marker_count": len(TRANSITION.findall(text)),
        "explicit_self_correction_marker_count": correction_hits,
        "has_explicit_self_correction_marker": correction_hits > 0,
    }


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path}: root must be a JSON object")
    return value


def analyze(base: dict[str, Any], pilot: dict[str, Any], capture_cap: int = 3000) -> dict[str, Any]:
    for key in ("validation_sha256", "evaluated_ids", "prompt_sha256_by_id", "budget_by_id"):
        if base.get(key) != pilot.get(key):
            raise ValueError(f"Base/Pilot pairing mismatch: {key}")
    if base.get("model") != "base" or pilot.get("model") != "pilot":
        raise ValueError("input files must be the Base and Pilot reports respectively")
    if base.get("examples_evaluated") != pilot.get("examples_evaluated"):
        raise ValueError("Base/Pilot example counts differ")
    if base.get("optimizer_steps") != 0 or pilot.get("optimizer_steps") != 0:
        raise ValueError("source generation artifact is not inference-only")
    if base.get("optimizer_created") is not False or pilot.get("optimizer_created") is not False:
        raise ValueError("source artifact indicates an optimizer was created")
    if base.get("backward_called") is not False or pilot.get("backward_called") is not False:
        raise ValueError("source artifact indicates backward() was called")

    results: dict[str, Any] = {}
    for strategy in base.get("strategies", {}):
        if strategy not in pilot.get("strategies", {}):
            raise ValueError(f"Pilot is missing strategy {strategy}")
        b, p = base["strategies"][strategy], pilot["strategies"][strategy]
        be, pe = b.get("examples", []), p.get("examples", [])
        if [x.get("id") for x in be] != [x.get("id") for x in pe]:
            raise ValueError(f"paired example order differs for {strategy}")
        if any(x.get("prompt_sha256") != y.get("prompt_sha256") for x, y in zip(be, pe)):
            raise ValueError(f"prompt hashes differ for {strategy}")
        if any(x.get("max_new_tokens") != y.get("max_new_tokens") for x, y in zip(be, pe)):
            raise ValueError(f"generation budgets differ for {strategy}")

        model_summaries = {}
        for name, summary in (("base", b), ("pilot", p)):
            examples = summary["examples"]
            traces = [trace_metrics(item.get("generated_text", ""), capture_cap) for item in examples]
            n = max(1, len(traces))
            model_summaries[name] = {
                "strict_exact_matches": summary["strict_exact_matches"],
                "strict_parseable": summary["strict_parseable"],
                "flexible_exact_matches": summary["flexible_exact_matches"],
                "flexible_parseable": summary["flexible_parseable"],
                "mean_generated_tokens": summary["mean_generated_tokens"],
                "mean_repeated_trigram_ratio": summary["mean_repeated_trigram_ratio"],
                "mean_repeated_fourgram_ratio": summary["mean_repeated_fourgram_ratio"],
                "generation_limit_hits": summary["generation_limit_hits"],
                "eos_terminations": summary["eos_terminations"],
                "explicit_self_correction_marker_prompts": sum(t["has_explicit_self_correction_marker"] for t in traces),
                "explicit_self_correction_marker_hits": sum(t["explicit_self_correction_marker_count"] for t in traces),
                "mean_step_label_lines": mean(t["numbered_or_labeled_step_lines"] for t in traces) if traces else 0.0,
                "mean_math_or_reasoning_lines": mean(t["math_or_reasoning_lines"] for t in traces) if traces else 0.0,
                "mean_reasoning_transition_markers": mean(t["reasoning_transition_marker_count"] for t in traces) if traces else 0.0,
                "mean_repeated_line_ratio": mean(t["repeated_line_ratio"] for t in traces) if traces else 0.0,
                "captured_texts_at_3000_char_limit": sum(t["capture_may_be_truncated"] for t in traces),
                "per_example_trace_metrics": [
                    {"id": e["id"], **t} for e, t in zip(examples, traces)
                ],
            }
        results[strategy] = model_summaries

    return {
        "status": "SAVED_AUTOREGRESSIVE_GENERATION_TRACE_AUDIT_COMPLETED",
        "source_workflow_run_id": 50739765681,
        "source_artifact": "neurocore-base-vs-pilot-decoding-strategies",
        "examples_evaluated": base["examples_evaluated"],
        "same_validation_hash_and_prompts": True,
        "same_prompt_hashes_and_adaptive_budgets": True,
        "optimizer_steps": 0,
        "strategies": results,
        "methodology": {
            "self_correction": "Conservative phrase-marker heuristic only; it does not verify that a correction is logically valid.",
            "reasoning_steps": "Numbered/labeled line and arithmetic/reasoning-line counts are formatting proxies, not a reasoning-quality score.",
            "text_capture_limit_characters": capture_cap,
            "truncation_warning": "The upstream artifact stores generated_text[:3000]. Counts from traces at the cap may undercount later reasoning or correction markers.",
            "accuracy": "Strict and flexible exact-match metrics are carried over from the source benchmark; no new scoring model is applied.",
        },
        "interpretation_warning": "This is a diagnostic of one 16-prompt GSM8K sample, not statistically powered evidence of general reasoning quality.",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--pilot", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--capture-cap", type=int, default=3000)
    args = ap.parse_args()
    report = analyze(load_json(Path(args.base)), load_json(Path(args.pilot)), args.capture_cap)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    compact = {
        "status": report["status"],
        "examples_evaluated": report["examples_evaluated"],
        "strategies": {
            strategy: {
                model: {k: v for k, v in metrics.items() if k != "per_example_trace_metrics"}
                for model, metrics in models.items()
            }
            for strategy, models in report["strategies"].items()
        },
    }
    print(json.dumps(compact, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
