#!/usr/bin/env python3
"""Paired, read-only decoding-strategy benchmark for Dhīr base vs NeuroCore pilot.

No optimizer, backward pass, gradient, or weight update is created. Each
prompt/strategy pair uses the same deterministic CPU RNG seed for both models.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any

import torch

from adaptive_token_budget import choose_adaptive_budget
from analyze_generation_outputs import extract_candidate, norm
from benchmark_generation_base_vs_pilot import (
    DATASET_ID,
    SOURCE_REVISION,
    PREDICTION_RE,
    build_prompt_ids,
    extract_gold,
    load_model,
    sha256_file,
    sha256_ids,
)

STRATEGIES: dict[str, dict[str, Any]] = {
    "greedy": {
        "do_sample": False, "repetition_penalty": 1.0,
        "description": "Deterministic greedy baseline",
    },
    "greedy_rep_penalty_1_10": {
        "do_sample": False, "repetition_penalty": 1.10,
        "description": "Greedy with mild repetition penalty",
    },
    "sample_temp_0_2_top_p_0_9": {
        "do_sample": True, "temperature": 0.2, "top_p": 0.9,
        "repetition_penalty": 1.0,
        "description": "Low-temperature nucleus sampling",
    },
    "sample_temp_0_5_top_p_0_9": {
        "do_sample": True, "temperature": 0.5, "top_p": 0.9,
        "repetition_penalty": 1.0,
        "description": "Moderate-temperature nucleus sampling",
    },
}


def stable_seed(sample_seed: int, example_id: str, strategy: str) -> int:
    payload = f"{sample_seed}|{example_id}|{strategy}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "big") & 0x7FFFFFFF


def repeated_ngram_ratio(token_ids: list[int], n: int = 3) -> float:
    if len(token_ids) < n:
        return 0.0
    grams = [tuple(token_ids[i:i+n]) for i in range(len(token_ids)-n+1)]
    counts = Counter(grams)
    repeated = sum(count - 1 for count in counts.values() if count > 1)
    return repeated / len(grams)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", choices=("base", "pilot"), required=True)
    ap.add_argument("--validation-jsonl", required=True)
    ap.add_argument("--dataset-manifest", required=True)
    ap.add_argument("--checkpoint-dir")
    ap.add_argument("--output", required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--max-sequence-length", type=int, default=512)
    ap.add_argument("--max-examples", type=int, default=16)
    ap.add_argument("--sample-seed", type=int, default=20261221)
    ap.add_argument("--context-limit", type=int, default=16384)
    ap.add_argument("--context-reserve", type=int, default=128)
    args = ap.parse_args()

    if not 1 <= args.threads <= 4:
        raise ValueError("threads must be in [1, 4]")
    if not 32 <= args.max_sequence_length <= 1024:
        raise ValueError("max sequence length must be in [32, 1024]")
    if not 1 <= args.max_examples <= 32:
        raise ValueError("max examples must be in [1, 32]")
    torch.set_num_threads(args.threads)

    validation_path = Path(args.validation_jsonl)
    manifest = json.loads(Path(args.dataset_manifest).read_text(encoding="utf-8"))
    source = manifest.get("source") or {}
    if manifest.get("dataset_id") != DATASET_ID:
        raise PermissionError("dataset ID mismatch")
    if source.get("revision") != SOURCE_REVISION or source.get("license_id") != "MIT":
        raise PermissionError("dataset source revision/license mismatch")
    validation_sha = sha256_file(validation_path)
    if (manifest.get("validation") or {}).get("sha256") != validation_sha:
        raise PermissionError("held-out validation hash mismatch")

    backbone, tokenizer, model_facts = load_model(
        args.which, args.checkpoint_dir, validation_sha
    )
    rows = list(__import__("full_weight_training").load_jsonl(validation_path))
    random.Random(args.sample_seed).shuffle(rows)

    selected = []
    skipped_overlength = []
    for row in rows:
        input_ids = build_prompt_ids(tokenizer, row["prompt"])
        prompt_length = int(input_ids.shape[1])
        if prompt_length > args.max_sequence_length:
            skipped_overlength.append({
                "id": str(row["id"]), "prompt_tokens": prompt_length,
            })
            continue
        gold = extract_gold(row["response"])
        budget = choose_adaptive_budget(
            row["prompt"], task="math_reasoning", prompt_tokens=prompt_length,
            context_limit=args.context_limit, context_reserve=args.context_reserve,
        )
        selected.append((row, input_ids, sha256_ids(input_ids), gold, budget))
        if len(selected) >= args.max_examples:
            break
    if not selected:
        raise RuntimeError("no prompts fit the configured sequence limit")

    all_results: dict[str, Any] = {}
    all_started = time.monotonic()
    with torch.inference_mode():
        for strategy_name, config in STRATEGIES.items():
            started = time.monotonic()
            details = []
            for row, input_ids, prompt_hash, gold, budget in selected:
                attention_mask = torch.ones_like(input_ids)
                seed = stable_seed(args.sample_seed, str(row["id"]), strategy_name)
                generation_args: dict[str, Any] = {
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                    "max_new_tokens": budget.effective_tokens,
                    "num_beams": 1,
                    "use_cache": True,
                    "eos_token_id": model_facts["eos_token_id"],
                    "pad_token_id": model_facts["pad_token_id"],
                    "do_sample": config["do_sample"],
                    "repetition_penalty": config["repetition_penalty"],
                }
                if config["do_sample"]:
                    generation_args["temperature"] = config["temperature"]
                    generation_args["top_p"] = config["top_p"]
                    generation_args["top_k"] = 0

                # Same per-prompt seed is replayed for Base and Pilot.
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(seed)
                    generated = backbone.generate(**generation_args)

                generated_ids = generated[0, input_ids.shape[1]:].detach().cpu().tolist()
                text = tokenizer.decode(
                    generated_ids, skip_special_tokens=True,
                    clean_up_tokenization_spaces=False,
                ).strip()
                strict_match = PREDICTION_RE.search(text)
                strict_answer = strict_match.group(1) if strict_match else None
                flexible = extract_candidate(text)
                candidate = flexible.get("candidate")
                gold_decimal = norm(gold)
                strict_exact = (
                    strict_answer is not None and norm(strict_answer) == gold_decimal
                )
                flexible_exact = (
                    candidate is not None and norm(candidate) == gold_decimal
                )
                hit_limit = len(generated_ids) >= budget.effective_tokens
                ended_eos = bool(
                    generated_ids and generated_ids[-1] == model_facts["eos_token_id"]
                )
                details.append({
                    "id": str(row["id"]),
                    "prompt_sha256": prompt_hash,
                    "prompt_tokens": int(input_ids.shape[1]),
                    "adaptive_budget": budget.to_dict(),
                    "max_new_tokens": budget.effective_tokens,
                    "gold_answer": gold,
                    "strict_answer": strict_answer,
                    "strict_exact": bool(strict_exact),
                    "flexible_answer": candidate,
                    "flexible_method": flexible.get("method"),
                    "flexible_confidence": flexible.get("confidence"),
                    "flexible_exact": bool(flexible_exact),
                    "generated_tokens": len(generated_ids),
                    "hit_generation_token_limit": hit_limit,
                    "ended_with_eos": ended_eos,
                    "termination": "max_new_tokens" if hit_limit else (
                        "eos" if ended_eos else "other"
                    ),
                    "repeated_trigram_ratio": repeated_ngram_ratio(generated_ids, 3),
                    "repeated_fourgram_ratio": repeated_ngram_ratio(generated_ids, 4),
                    "rng_seed": seed,
                    "generated_text": text[:3000],
                })

            n = len(details)
            all_results[strategy_name] = {
                "config": config,
                "examples": details,
                "strict_exact_matches": sum(x["strict_exact"] for x in details),
                "strict_parseable": sum(x["strict_answer"] is not None for x in details),
                "flexible_exact_matches": sum(x["flexible_exact"] for x in details),
                "flexible_parseable": sum(x["flexible_answer"] is not None for x in details),
                "mean_generated_tokens": sum(x["generated_tokens"] for x in details) / n,
                "mean_repeated_trigram_ratio": sum(x["repeated_trigram_ratio"] for x in details) / n,
                "mean_repeated_fourgram_ratio": sum(x["repeated_fourgram_ratio"] for x in details) / n,
                "generation_limit_hits": sum(x["hit_generation_token_limit"] for x in details),
                "eos_terminations": sum(x["ended_with_eos"] for x in details),
                "elapsed_seconds": round(time.monotonic() - started, 3),
            }

    report = {
        "status": "READ_ONLY_PAIRED_DECODING_STRATEGY_EVALUATION_COMPLETED",
        **model_facts,
        "model": args.which,
        "base_model_id": "zenteiq-ai/Dhir-2B",
        "validation_sha256": validation_sha,
        "sample_seed": args.sample_seed,
        "examples_evaluated": len(selected),
        "skipped_overlength": skipped_overlength,
        "evaluated_ids": [str(row[0]["id"]) for row in selected],
        "prompt_sha256_by_id": {str(row[0]["id"]): row[2] for row in selected},
        "budget_by_id": {str(row[0]["id"]): row[4].effective_tokens for row in selected},
        "strategies": all_results,
        "total_elapsed_seconds": round(time.monotonic() - all_started, 3),
        "optimizer_created": False,
        "optimizer_steps": 0,
        "backward_called": False,
        "all_parameters_frozen": True,
        "training_or_quality_improvement_claim": False,
        "seed_policy": "SHA256(sample_seed|example_id|strategy), replayed identically for Base and Pilot",
        "scoring_policy": "Strict GSM8K marker and secondary conservative format-tolerant parser reported separately",
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": report["status"], "model": args.which,
        "examples_evaluated": report["examples_evaluated"],
        "strategies": {
            key: {k: v for k, v in value.items() if k != "examples"}
            for key, value in all_results.items()
        },
        "total_elapsed_seconds": report["total_elapsed_seconds"],
    }, indent=2))


if __name__ == "__main__":
    main()
