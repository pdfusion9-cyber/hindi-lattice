#!/usr/bin/env python3
"""Paired blind Base Dhīr vs trained NeuroCore LoRA benchmark.

The same 24 held-out prompts and deterministic greedy decoding are used for
both conditions. A/B labels are randomized per prompt; the mapping is emitted
to a separate file so reviewers can score blind answers before unblinding.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file

HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE.parent
if str(MODEL_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL_DIR))

from cpu_lora_pilot import attach_lora
from dhir2b_neurocore import Dhir2BNeuroCore, DEFAULT_MODEL_ID

EXPECTED_REVISION = "7cbe444cd1e45e25197cfa0f683b2cb575858169"
EXPECTED_ADAPTER_SHA256 = "a553bbc7a94f4f6963236764030ad61965a07b7a266db821267a9e07ae24b778"
EXPECTED_ADAPTER_KEYS = {
    f"model.layers.{layer}.self_attn.{projection}.lora_{matrix}"
    for layer in (26, 27)
    for projection in ("q_proj", "v_proj")
    for matrix in ("A", "B")
}
MAX_NEW_TOKENS = 384
BLIND_SEED = 241219


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def generate_one(model: Dhir2BNeuroCore, tokenizer: Any, case: dict[str, Any]) -> tuple[str, int, float, dict[str, Any]]:
    encoded = tokenizer.encode_chat_with_metadata(
        case["prompt"],
        role="user",
        task="chat",
        language_tag=case["language_tag"],
        add_generation_prompt=True,
        return_tensors="pt",
    )
    inputs = encoded.get("encoding")
    if inputs is None or "input_ids" not in inputs:
        raise RuntimeError(f"tokenizer did not return input_ids for {case['id']}")
    input_ids = inputs["input_ids"]
    if input_ids.ndim != 2 or input_ids.shape[0] != 1:
        raise RuntimeError("benchmark generation expects a single encoded prompt")
    input_tokens = int(input_ids.shape[-1])

    kwargs = {
        "input_ids": input_ids,
        "max_new_tokens": MAX_NEW_TOKENS,
        "do_sample": False,
        "num_beams": 1,
        "use_cache": True,
    }
    attention_mask = inputs.get("attention_mask")
    if attention_mask is not None:
        kwargs["attention_mask"] = attention_mask
    eos_id = getattr(tokenizer, "eos_token_id", None)
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if eos_id is not None:
        kwargs["eos_token_id"] = int(eos_id)
    if pad_id is not None:
        kwargs["pad_token_id"] = int(pad_id)
    elif eos_id is not None:
        kwargs["pad_token_id"] = int(eos_id)

    started = time.perf_counter()
    with torch.inference_mode():
        output = model.generate_base(**kwargs)
    elapsed = max(time.perf_counter() - started, 1e-9)
    sequences = getattr(output, "sequences", output)
    if isinstance(sequences, dict):
        sequences = sequences.get("sequences")
    if sequences is None or sequences.ndim != 2 or sequences.shape[0] != 1:
        raise RuntimeError("unexpected generation output shape")
    generated = sequences[0, input_tokens:]
    answer = tokenizer.decode(
        generated,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    ).strip()
    diagnostics = {
        "prompt_tokens": input_tokens,
        "generated_tokens": int(generated.numel()),
        "elapsed_seconds": round(elapsed, 4),
        "hit_token_ceiling": int(generated.numel()) >= MAX_NEW_TOKENS,
        "empty_output": not bool(answer),
    }
    try:
        from quality_guard import inspect_answer
        diagnostics["quality_guard"] = inspect_answer(
            case["prompt"],
            answer,
            generated_tokens=int(generated.numel()),
            max_new_tokens=MAX_NEW_TOKENS,
            elapsed_seconds=elapsed,
            max_time_seconds=None,
        )
    except Exception as exc:  # diagnostics must not invalidate actual generation
        diagnostics["quality_guard_error"] = type(exc).__name__
    return answer, int(generated.numel()), elapsed, diagnostics


def adapter_disabled(backbone: torch.nn.Module):
    """Temporarily zero LoRA B matrices, preserving the trained values exactly."""
    saved: dict[str, torch.Tensor] = {}
    for name, parameter in backbone.named_parameters():
        if ".lora_B" in name:
            saved[name] = parameter.detach().clone()
    if not saved or len(saved) != 4:
        raise RuntimeError(f"expected four trained LoRA B matrices; found {len(saved)}")
    try:
        with torch.no_grad():
            for name, parameter in backbone.named_parameters():
                if name in saved:
                    parameter.zero_()
        yield
    finally:
        with torch.no_grad():
            parameters = dict(backbone.named_parameters())
            for name, value in saved.items():
                parameters[name].copy_(value)


# Small context manager without adding a runtime dependency.
from contextlib import contextmanager
adapter_disabled = contextmanager(adapter_disabled)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument(
        "--benchmark",
        type=Path,
        default=HERE / "neurocore_blind_reasoning_24.json",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()

    if not 1 <= args.threads <= 4:
        raise ValueError("threads must be between 1 and 4")
    if not args.adapter.is_file():
        raise FileNotFoundError(args.adapter)
    adapter_sha = sha256_file(args.adapter)
    if adapter_sha != EXPECTED_ADAPTER_SHA256:
        raise RuntimeError(
            f"adapter artifact hash mismatch: {adapter_sha} != {EXPECTED_ADAPTER_SHA256}"
        )

    benchmark = json.loads(args.benchmark.read_text(encoding="utf-8"))
    cases = benchmark.get("cases", [])
    if len(cases) != 24 or len({row["id"] for row in cases}) != 24:
        raise ValueError("benchmark must contain exactly 24 unique cases")
    if benchmark.get("base_revision") != EXPECTED_REVISION:
        raise ValueError("benchmark base revision does not match pinned Dhīr revision")

    torch.set_num_threads(args.threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    torch.manual_seed(20261219)
    randomizer = random.Random(BLIND_SEED)

    model, tokenizer, loading = Dhir2BNeuroCore.import_pretrained(
        model_id=DEFAULT_MODEL_ID,
        revision=EXPECTED_REVISION,
        dtype=torch.bfloat16,
    )
    if model.base_revision != EXPECTED_REVISION:
        raise RuntimeError("loaded model revision differs from benchmark pin")
    if any(loading.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise RuntimeError("base checkpoint loading audit did not pass")
    if model.num_decoder_layers != 28 or model.vocab_size != 131072:
        raise RuntimeError("loaded model shape differs from reviewed Dhīr-2B")

    # Load trained LoRA weights into the final two layers only.
    backbone = model.backbone
    backbone.config.use_cache = True
    targets = attach_lora(backbone, rank=2, last_layers=2)
    current_lora_keys = {
        name for name, parameter in backbone.named_parameters()
        if ".lora_" in name and parameter.requires_grad
    }
    adapter_state = load_file(str(args.adapter), device="cpu")
    if set(adapter_state) != EXPECTED_ADAPTER_KEYS:
        raise RuntimeError("adapter file contains missing or unexpected parameter keys")
    if current_lora_keys != EXPECTED_ADAPTER_KEYS:
        raise RuntimeError("installed LoRA module names do not match the trained adapter")
    incompatible = backbone.load_state_dict(adapter_state, strict=False)
    if incompatible.unexpected_keys:
        raise RuntimeError(f"unexpected adapter keys: {incompatible.unexpected_keys}")
    if set(incompatible.missing_keys) & EXPECTED_ADAPTER_KEYS:
        raise RuntimeError("one or more trained LoRA parameters were not loaded")
    backbone.eval()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    blind_pairs: list[dict[str, Any]] = []
    key_rows: list[dict[str, Any]] = []
    timing: dict[str, list[float]] = {"base": [], "adapter": []}
    output_tokens: dict[str, list[int]] = {"base": [], "adapter": []}
    quality_counts: dict[str, int] = {"base": 0, "adapter": 0}
    started_all = time.perf_counter()

    for index, case in enumerate(cases, start=1):
        # Randomize which condition is generated first to reduce order/thermal bias.
        order = ["base", "adapter"]
        randomizer.shuffle(order)
        generated: dict[str, tuple[str, int, float, dict[str, Any]]] = {}
        for condition in order:
            if condition == "base":
                with adapter_disabled(backbone):
                    result = generate_one(model, tokenizer, case)
            else:
                result = generate_one(model, tokenizer, case)
            generated[condition] = result
            answer, token_count, elapsed, diagnostics = result
            timing[condition].append(elapsed)
            output_tokens[condition].append(token_count)
            if diagnostics.get("empty_output") or diagnostics.get("hit_token_ceiling"):
                quality_counts[condition] += 1

        # A/B is independently randomized for each question.
        a_condition, b_condition = ("base", "adapter")
        if randomizer.random() < 0.5:
            a_condition, b_condition = b_condition, a_condition
        a = generated[a_condition]
        b = generated[b_condition]
        blind_pairs.append({
            "question_id": case["id"],
            "domain": case["domain"],
            "language": case["language_tag"],
            "prompt": case["prompt"],
            "scoring_criteria": case["criteria"],
            "reference_answer_or_key": case["gold"],
            "answer_A": a[0],
            "answer_B": b[0],
        })
        key_rows.append({
            "question_id": case["id"],
            "A": a_condition,
            "B": b_condition,
            "A_generated_tokens": a[1],
            "B_generated_tokens": b[1],
            "A_latency_seconds": round(a[2], 4),
            "B_latency_seconds": round(b[2], 4),
            "A_diagnostics": a[3],
            "B_diagnostics": b[3],
        })
        print(json.dumps({
            "completed_questions": index,
            "total_questions": len(cases),
            "question_id": case["id"],
            "blind_pair_written": True,
        }), flush=True)

    blind_path = args.output_dir / "blind_answers.jsonl"
    with blind_path.open("w", encoding="utf-8") as handle:
        for row in blind_pairs:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    key_path = args.output_dir / "unblind_key.jsonl"
    with key_path.open("w", encoding="utf-8") as handle:
        for row in key_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    scoring_path = args.output_dir / "manual_scoring_template.csv"
    with scoring_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "question_id", "domain", "A_score_0_to_4", "B_score_0_to_4",
                "preferred_answer", "reason",
            ],
        )
        writer.writeheader()
        for case in cases:
            writer.writerow({
                "question_id": case["id"],
                "domain": case["domain"],
                "A_score_0_to_4": "",
                "B_score_0_to_4": "",
                "preferred_answer": "",
                "reason": "",
            })

    report = {
        "status": "BLIND_PAIRED_GENERATION_COMPLETED",
        "benchmark_id": benchmark["benchmark_id"],
        "question_count": len(cases),
        "paired_answers": len(blind_pairs),
        "base_model_id": DEFAULT_MODEL_ID,
        "base_revision": EXPECTED_REVISION,
        "adapter_sha256": adapter_sha,
        "adapter_source_run_id": benchmark["adapter_source_run_id"],
        "adapter_loaded_keys": sorted(current_lora_keys),
        "lora_targets": targets,
        "generation": {
            "decoding": "greedy_do_sample_false_num_beams_1",
            "max_new_tokens": MAX_NEW_TOKENS,
            "threads": args.threads,
            "same_tokenizer_and_prompt_tokens_for_each_pair": True,
            "adapter_disabled_for_base_condition_by_zeroing_only_lora_B": True,
            "per_question_generation_order_randomized": True,
            "A_B_label_randomized_per_question": True,
        },
        "aggregate_diagnostics_not_quality_scores": {
            condition: {
                "mean_latency_seconds": round(statistics.mean(values), 3),
                "median_latency_seconds": round(statistics.median(values), 3),
                "mean_generated_tokens": round(statistics.mean(output_tokens[condition]), 2),
                "empty_or_token_ceiling_count": quality_counts[condition],
            }
            for condition, values in timing.items()
        },
        "wall_time_seconds": round(time.perf_counter() - started_all, 2),
        "answer_quality_scored_automatically": False,
        "reason": "Semantic quality requires blind rubric scoring; generation and latency diagnostics alone are not model-quality scores.",
        "training_performed": False,
        "base_weights_modified": False,
        "canonical_checkpoint_modified": False,
    }
    (args.output_dir / "benchmark_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    # Keep the benchmark criteria with the blind answers; do not place the source key here.
    (args.output_dir / "benchmark_cases.json").write_text(
        json.dumps(benchmark, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
