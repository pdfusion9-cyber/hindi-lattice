#!/usr/bin/env python3
"""Bounded real Dhīr-2B CPU comparison for 1,024/2,048/4,096 output ceilings."""
from __future__ import annotations

import argparse
import json
import re
import statistics
import time
from pathlib import Path

import torch

from dhir2b_neurocore import Dhir2BNeuroCore

MODEL_ID = "zenteiq-ai/Dhir-2B"
REVISION = "7cbe444cd1e45e25197cfa0f683b2cb575858169"
BUDGETS = (1024, 2048, 4096)
CASES = [
    {
        "id": "hi_arithmetic",
        "task": "math_reasoning",
        "prompt": "एक खेत में 20 पेड़ हैं। 5 पेड़ काटे गए और 8 नए लगाए गए। अब कुल कितने पेड़ हैं? गणना करके केवल अंतिम संख्या लिखें।",
        "aliases": ["23"],
    },
    {
        "id": "hi_science_explanation",
        "task": "science_reasoning",
        "prompt": "प्रकाश संश्लेषण की प्रक्रिया को क्रमबद्ध तरीके से समझाइए। इसमें प्रकाश अभिक्रिया, ATP, NADPH, कैल्विन चक्र और ऑक्सीजन की उत्पत्ति की भूमिका बताइए।",
        "aliases": ["प्रकाश", "कैल्विन"],
    },
    {
        "id": "en_logic",
        "task": "logic_reasoning",
        "prompt": "All engineers study mathematics. Ravi is an engineer. What follows about Ravi? Explain the logical steps and state only conclusions supported by these premises.",
        "aliases": ["mathematics"],
    },
]


def normalize(text: str) -> str:
    import unicodedata
    value = unicodedata.normalize("NFKC", text).casefold()
    value = "".join(ch if unicodedata.category(ch)[0] in "LMN" else " " for ch in value)
    return " ".join(value.split())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--max-time-seconds", type=float, default=60.0)
    args = parser.parse_args()
    if not 1 <= args.threads <= 8:
        parser.error("--threads must be between 1 and 8")
    if not 10 <= args.max_time_seconds <= 180:
        parser.error("--max-time-seconds must be between 10 and 180")

    torch.set_num_threads(args.threads)
    torch.manual_seed(17)
    started = time.perf_counter()
    model, tokenizer, loading = Dhir2BNeuroCore.import_pretrained(
        model_id=MODEL_ID, revision=REVISION, dtype=torch.bfloat16
    )
    clean = not any(loading.get(k) for k in (
        "missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"
    ))
    if not clean:
        raise RuntimeError("Dhīr pretrained checkpoint loading audit failed")
    model.eval()
    rows = []

    for case in CASES:
        lang = "hi" if any("\u0900" <= ch <= "\u097f" for ch in case["prompt"]) else "en"
        encoded = tokenizer.encode_with_metadata(
            case["prompt"], role="user", language_tag=lang, return_tensors="pt"
        )
        inputs = encoded["encoding"]
        prompt_tokens = int(inputs["input_ids"].shape[-1])
        for budget in BUDGETS:
            start = time.perf_counter()
            timed_out = False
            try:
                with torch.inference_mode():
                    output = model.generate_base(
                        **inputs,
                        max_new_tokens=budget,
                        do_sample=False,
                        max_time=args.max_time_seconds,
                    )
            except Exception as exc:
                # Time-limit behavior can vary by Transformers version. Fail
                # loudly for anything other than a recognizable timeout.
                if "time" not in str(exc).casefold():
                    raise
                timed_out = True
                output = None
            elapsed = max(time.perf_counter() - start, 1e-9)
            if output is None:
                generated_ids = []
                answer = ""
            else:
                generated_ids = output[0, prompt_tokens:]
                answer = tokenizer.decode(
                    generated_ids, skip_special_tokens=True,
                    clean_up_tokenization_spaces=False,
                )
            normalized = normalize(answer)
            aliases = [normalize(a) for a in case["aliases"]]
            alias_hit = any(a and a in normalized for a in aliases)
            rows.append({
                "case_id": case["id"],
                "task": case["task"],
                "budget_max_new_tokens": budget,
                "prompt_tokens": prompt_tokens,
                "generated_tokens": len(generated_ids),
                "generation_seconds": round(elapsed, 3),
                "tokens_per_second": round(len(generated_ids) / elapsed, 3),
                "wall_clock_limit_seconds": args.max_time_seconds,
                "wall_clock_limit_reached": timed_out or elapsed >= args.max_time_seconds,
                "answer_alias_hit": alias_hit,
                "answer": answer,
                "note": "Alias hit is a shallow diagnostic, not a full quality score.",
            })
            print(json.dumps(rows[-1], ensure_ascii=False), flush=True)

    summaries = []
    for budget in BUDGETS:
        subset = [r for r in rows if r["budget_max_new_tokens"] == budget]
        summaries.append({
            "budget_max_new_tokens": budget,
            "cases": len(subset),
            "mean_generated_tokens": round(statistics.mean(r["generated_tokens"] for r in subset), 2),
            "mean_generation_seconds": round(statistics.mean(r["generation_seconds"] for r in subset), 3),
            "mean_tokens_per_second": round(statistics.mean(r["tokens_per_second"] for r in subset), 3),
            "alias_hits": sum(bool(r["answer_alias_hit"]) for r in subset),
            "wall_clock_limits_reached": sum(bool(r["wall_clock_limit_reached"]) for r in subset),
        })
    report = {
        "status": "REAL_DHIR2B_CPU_ADAPTIVE_BUDGET_PILOT_COMPLETED",
        "base_model_id": MODEL_ID,
        "base_model_revision": REVISION,
        "architecture": "NeuroCore direct Dhīr no-Experts wrapper; original pretrained weights",
        "device": "cpu",
        "gpu_used": False,
        "threads": args.threads,
        "checkpoint_loading_clean": clean,
        "budgets": list(BUDGETS),
        "max_time_seconds_per_generation": args.max_time_seconds,
        "cases": len(CASES),
        "training_performed": False,
        "weights_modified": False,
        "summary": summaries,
        "results": rows,
        "total_elapsed_seconds": round(time.perf_counter() - started, 3),
        "limitations": [
            "Three prompts are a pilot, not a general intelligence benchmark.",
            "Answer alias hits are shallow diagnostics and do not assess full reasoning quality.",
            "A wall-clock limit can stop a generation before the requested token ceiling.",
            "Longer token ceilings do not guarantee better answers.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
