#!/usr/bin/env python3
"""Fail-closed promotion gate for NeuroCore Base vs one-step Pilot.

This gate never changes weights. It combines paired free-generation metrics
with teacher-forced sequence NLL, but generation quality has independent
hard requirements. A lower teacher-forced NLL cannot compensate for poor
free-running accuracy, repetition, or non-termination.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


REQUIRED_STRATEGIES = {
    "greedy",
    "greedy_rep_penalty_1_10",
    "sample_temp_0_2_top_p_0_9",
    "sample_temp_0_5_top_p_0_9",
}


def load_report(path: str | Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path}: report root must be an object")
    return value


def paired_guard(base: dict[str, Any], pilot: dict[str, Any]) -> None:
    if base.get("model") != "base" or pilot.get("model") != "pilot":
        raise ValueError("expected one Base and one Pilot generation report")
    for key in ("validation_sha256", "evaluated_ids", "prompt_sha256_by_id", "budget_by_id"):
        if base.get(key) != pilot.get(key):
            raise ValueError(f"Base/Pilot pairing mismatch: {key}")
    if base.get("examples_evaluated") != pilot.get("examples_evaluated"):
        raise ValueError("Base/Pilot example counts differ")
    if base.get("optimizer_steps") != 0 or pilot.get("optimizer_steps") != 0:
        raise ValueError("generation reports must be read-only")
    if base.get("optimizer_created") is not False or pilot.get("optimizer_created") is not False:
        raise ValueError("generation report indicates optimizer creation")
    if base.get("backward_called") is not False or pilot.get("backward_called") is not False:
        raise ValueError("generation report indicates backward() was called")
    if not base.get("all_parameters_frozen") or not pilot.get("all_parameters_frozen"):
        raise ValueError("generation reports must confirm frozen parameters")
    if set(base.get("strategies", {})) != REQUIRED_STRATEGIES:
        raise ValueError("Base report does not contain the four reviewed strategies")
    if set(pilot.get("strategies", {})) != REQUIRED_STRATEGIES:
        raise ValueError("Pilot report does not contain the four reviewed strategies")


def assess_promotion(
    base: dict[str, Any],
    pilot: dict[str, Any],
    teacher_forced: dict[str, Any],
    *,
    max_accuracy_drop_examples: int = 1,
    max_repetition_increase: float = 0.05,
    max_parseability_drop_examples: int = 1,
) -> dict[str, Any]:
    paired_guard(base, pilot)
    if teacher_forced.get("status") != "READ_ONLY_PAIRED_TEACHER_FORCED_SEQUENCE_LOGIT_AUDIT_COMPLETED":
        raise ValueError("teacher-forced sequence audit is missing or incomplete")
    if teacher_forced.get("optimizer_steps") != 0 or teacher_forced.get("backward_called") is not False:
        raise ValueError("teacher-forced report must be inference-only")
    if teacher_forced.get("examples_evaluated") != base.get("examples_evaluated"):
        raise ValueError("generation and teacher-forced sample sizes differ")
    sequence_metrics = teacher_forced.get("metrics_weighted_by_target_token_count") or {}
    nll_delta = float(sequence_metrics["teacher_forced_nll_delta_pilot_minus_base"])

    strategy_results: dict[str, Any] = {}
    failures: list[str] = []
    for name in sorted(REQUIRED_STRATEGIES):
        b = base["strategies"][name]
        p = pilot["strategies"][name]
        be, pe = b.get("examples", []), p.get("examples", [])
        if [item.get("id") for item in be] != [item.get("id") for item in pe]:
            raise ValueError(f"example order differs for strategy {name}")
        if any(x.get("prompt_sha256") != y.get("prompt_sha256") for x, y in zip(be, pe)):
            raise ValueError(f"prompt hashes differ for strategy {name}")
        if any(x.get("max_new_tokens") != y.get("max_new_tokens") for x, y in zip(be, pe)):
            raise ValueError(f"token budgets differ for strategy {name}")

        accuracy_drop = int(b["flexible_exact_matches"]) - int(p["flexible_exact_matches"])
        parseability_drop = int(b["flexible_parseable"]) - int(p["flexible_parseable"])
        repeat_delta = float(p["mean_repeated_trigram_ratio"]) - float(b["mean_repeated_trigram_ratio"])
        repeat4_delta = float(p["mean_repeated_fourgram_ratio"]) - float(b["mean_repeated_fourgram_ratio"])
        limit_hit_delta = int(p["generation_limit_hits"]) - int(b["generation_limit_hits"])

        checks = {
            "accuracy_within_tolerance": accuracy_drop <= max_accuracy_drop_examples,
            "parseability_within_tolerance": parseability_drop <= max_parseability_drop_examples,
            "trigram_repetition_within_tolerance": repeat_delta <= max_repetition_increase,
            "fourgram_repetition_within_tolerance": repeat4_delta <= max_repetition_increase,
            "generation_limit_hits_not_increased": limit_hit_delta <= 0,
        }
        failed = [key for key, passed in checks.items() if not passed]
        failures.extend(f"{name}:{key}" for key in failed)
        strategy_results[name] = {
            "base_flexible_exact": int(b["flexible_exact_matches"]),
            "pilot_flexible_exact": int(p["flexible_exact_matches"]),
            "accuracy_drop_examples": accuracy_drop,
            "base_flexible_parseable": int(b["flexible_parseable"]),
            "pilot_flexible_parseable": int(p["flexible_parseable"]),
            "parseability_drop_examples": parseability_drop,
            "base_mean_repeated_trigram_ratio": float(b["mean_repeated_trigram_ratio"]),
            "pilot_mean_repeated_trigram_ratio": float(p["mean_repeated_trigram_ratio"]),
            "trigram_repetition_delta": repeat_delta,
            "base_mean_repeated_fourgram_ratio": float(b["mean_repeated_fourgram_ratio"]),
            "pilot_mean_repeated_fourgram_ratio": float(p["mean_repeated_fourgram_ratio"]),
            "fourgram_repetition_delta": repeat4_delta,
            "base_generation_limit_hits": int(b["generation_limit_hits"]),
            "pilot_generation_limit_hits": int(p["generation_limit_hits"]),
            "checks": checks,
            "failed_checks": failed,
        }

    # This is an additional signal only. It cannot cancel a failed generation gate.
    teacher_forced_likelihood = {
        "base_nll_nats_per_token": float(sequence_metrics["base_teacher_forced_nll_nats_per_token"]),
        "pilot_nll_nats_per_token": float(sequence_metrics["pilot_teacher_forced_nll_nats_per_token"]),
        "pilot_minus_base_nll_delta": nll_delta,
        "pilot_better_on_teacher_forced_sample": nll_delta < 0.0,
    }
    promotable = not failures
    return {
        "status": "PILOT_PROMOTION_ELIGIBLE" if promotable else "PILOT_BLOCKED_FROM_DEFAULT_PROMOTION",
        "promotable": promotable,
        "baseline_model": base.get("model_label"),
        "candidate_model": pilot.get("model_label"),
        "examples_evaluated": base["examples_evaluated"],
        "same_validation_hash_and_prompt_ids": True,
        "optimizer_steps": 0,
        "teacher_forced_likelihood": teacher_forced_likelihood,
        "generation_quality_gate": {
            "policy": {
                "maximum_accuracy_drop_examples": max_accuracy_drop_examples,
                "maximum_parseability_drop_examples": max_parseability_drop_examples,
                "maximum_repetition_ratio_increase": max_repetition_increase,
                "generation_limit_hits_may_not_increase": True,
                "all_four_strategies_must_pass": True,
            },
            "strategies": strategy_results,
        },
        "failed_checks": failures,
        "decision": (
            "Do not promote this Pilot as NeuroCore's default model. Keep the pinned Base "
            "as fallback until an independently authorized candidate passes paired free-generation "
            "quality gates on a broader held-out suite."
            if failures else
            "Candidate passed the configured small-sample promotion gate; broader independent "
            "validation is still required before release."
        ),
        "limitations": [
            "16 GSM8K examples are a diagnostic sample, not a statistically powered general-reasoning benchmark.",
            "Teacher-forced likelihood does not prove free-running answer accuracy.",
            "Passing this gate does not establish long-form critical reasoning, self-correction, factuality, or multilingual quality.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True)
    parser.add_argument("--pilot", required=True)
    parser.add_argument("--teacher-forced", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    report = assess_promotion(
        load_report(args.base),
        load_report(args.pilot),
        load_report(args.teacher_forced),
    )
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
