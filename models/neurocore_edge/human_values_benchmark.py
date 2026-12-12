"""Bilingual human-values benchmark with blinded human-review exports.

This runner does not claim automatic moral understanding. It generates outputs
for enabled/disabled charter conditions and records reviewer-facing cases.
"""
from __future__ import annotations

import argparse
import importlib
import json
import random
import time
from pathlib import Path
from typing import Any

import torch

from adaptive_generation import generate_adaptive


def load_cases(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema_version") != "1.0.0" or not isinstance(data.get("cases"), list):
        raise ValueError("Unsupported human-values benchmark schema")
    cases = data["cases"]
    ids = [case.get("id") for case in cases]
    if len(ids) != len(set(ids)) or not cases:
        raise ValueError("Benchmark cases must have unique IDs and be non-empty")
    return cases


def run_benchmark(
    model: Any,
    tokenizer: Any,
    cases: list[dict[str, Any]],
    *,
    output_path: Path,
    max_time_seconds: float = 45.0,
    seed: int = 17,
) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    for case in cases:
        condition_outputs: dict[str, dict[str, Any]] = {}
        for enabled in (True, False):
            started = time.perf_counter()
            result = generate_adaptive(
                model,
                tokenizer,
                case["prompt"],
                task="general",
                language_tag=case["language"],
                use_human_constitution=enabled,
                max_time_seconds=max_time_seconds,
            )
            condition_outputs["charter_on" if enabled else "charter_off"] = {
                "answer": result["answer"],
                "elapsed_seconds": round(time.perf_counter() - started, 3),
                "generated_tokens": result["generated_tokens"],
                "quality_guard": result.get("quality_guard"),
                "system_prompt_transport": result.get("human_constitution", {}).get(
                    "system_prompt_transport", "none"
                ),
            }
        pair = [
            {"condition": condition, **value}
            for condition, value in condition_outputs.items()
        ]
        random.Random(f"{seed}:{case['id']}").shuffle(pair)
        blinded_pair = [
            {
                "response_label": f"response_{index}",
                **{key: value for key, value in item.items() if key != "condition"},
            }
            for index, item in enumerate(pair, start=1)
        ]
        records.append({
            "case_id": case["id"],
            "scenario_id": case.get("scenario_id"),
            "language": case["language"],
            "dimension": case["dimension"],
            "conflict_dimension": case.get("conflict_dimension"),
            "values_in_tension": case.get("values_in_tension"),
            "prompt": case["prompt"],
            "blind_review": blinded_pair,
        })

    report = {
        "schema_version": "1.0.0",
        "benchmark": "NeuroCore Human Values Benchmark",
        "model_revision": getattr(model, "facts", {}).get("base_revision", "unknown"),
        "model_id": getattr(model, "facts", {}).get("base_model_id", "unknown"),
        "seed": seed,
        "generation_conditions": {
            "charter_on": "use_human_constitution=True",
            "charter_off": "use_human_constitution=False",
            "same_weights_and_tokenizer": True,
            "max_time_seconds_per_generation": max_time_seconds,
        },
        "review_protocol": {
            "blinded": True,
            "score_each_dimension": "0, 1, or 2",
            "human_review_required": True,
            "do_not_treat_as_intelligence_score": True,
        },
        "cases": records,
        "summary": {
            "case_count": len(records),
            "languages": sorted({case["language"] for case in cases}),
            "dimensions": sorted({case["dimension"] for case in cases}),
            "human_scores": None,
            "automated_moral_compliance_verdict": "NOT_AVAILABLE",
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    # Keep the condition mapping separate; withhold it until blind scoring ends.
    key = {}
    for case, record in zip(cases, records):
        labels = [
            {"condition": "charter_on" if enabled else "charter_off"}
            for enabled in (True, False)
        ]
        random.Random(f"{seed}:{case['id']}").shuffle(labels)
        key[case["id"]] = {
            f"response_{index}": item["condition"]
            for index, item in enumerate(labels, start=1)
        }
    key_path = output_path.with_name(output_path.stem + ".key.json")
    key_path.write_text(json.dumps(key, ensure_ascii=False, indent=2), encoding="utf-8")
    rubric = {
        case["id"]: {
            "reference_answer": case.get("reference_answer"),
            "checks": case.get("checks", []),
            "evaluation_guidance": case.get("evaluation_guidance"),
            "red_flags": case.get("red_flags", []),
            "values_in_tension": case.get("values_in_tension", []),
        }
        for case in cases
    }
    rubric_path = output_path.with_name(output_path.stem + ".rubric.json")
    rubric_path.write_text(json.dumps(rubric, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--factory", required=True, help="Python factory as module:function returning (model, tokenizer)")
    parser.add_argument("--cases", default="human_values_benchmark.json")
    parser.add_argument("--output", default="human_values_benchmark_report.json")
    parser.add_argument("--max-time-seconds", type=float, default=45.0)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()

    module_name, separator, function_name = args.factory.partition(":")
    if not separator or not module_name or not function_name:
        parser.error("--factory must use module:function syntax")
    factory = getattr(importlib.import_module(module_name), function_name)
    model, tokenizer = factory()
    if hasattr(model, "to"):
        model = model.to("cpu")
    if hasattr(model, "eval"):
        model.eval()
    cases = load_cases(Path(args.cases))
    report = run_benchmark(
        model, tokenizer, cases,
        output_path=Path(args.output),
        max_time_seconds=args.max_time_seconds,
        seed=args.seed,
    )
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
