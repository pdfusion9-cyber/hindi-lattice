#!/usr/bin/env python3
"""Read-only greedy-generation benchmark: pinned Dhīr-2B base vs one-step NeuroCore.

The benchmark uses the exact user-only Dhīr chat-template prefix used by SFT.
It never creates an optimizer, invokes backward(), or updates checkpoint weights.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import time
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

import torch

from adaptive_token_budget import choose_adaptive_budget
from dhir2b_neurocore import Dhir2BNeuroCore
from full_weight_training import (
    ARCHITECTURE_VERSION,
    BASE_REVISION,
    DEFAULT_MODEL_ID,
    load_jsonl,
    load_resume_checkpoint,
)

DATASET_ID = "openai_gsm8k_mit_full_weight_v1"
SOURCE_REVISION = "3101c7d5072418e28b9008a6636bde82a006892c"
GOLD_RE = re.compile(r"####\s*([-+]?\d[\d,]*(?:\.\d+)?)\s*$")
PREDICTION_RE = re.compile(r"####\s*([-+]?\d[\d,]*(?:\.\d+)?)\s*$")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_ids(input_ids: torch.Tensor) -> str:
    payload = json.dumps(input_ids.detach().cpu().tolist(), separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def normalize_number(value: str) -> Decimal:
    try:
        number = Decimal(value.replace(",", "").strip())
    except InvalidOperation as exc:
        raise ValueError("answer is not a valid decimal number") from exc
    if not number.is_finite():
        raise ValueError("answer must be finite")
    return number.normalize()


def extract_gold(response: str) -> str:
    match = GOLD_RE.search(response.strip())
    if not match:
        raise ValueError("held-out target has no terminal #### numeric answer")
    return match.group(1)


def build_prompt_ids(tokenizer: Any, prompt: str) -> torch.Tensor:
    raw = getattr(tokenizer, "_tokenizer", None)
    if raw is None or not getattr(raw, "chat_template", None):
        raise ValueError("pinned Dhīr tokenizer has no preserved chat template")
    encoded = raw.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
    )
    if isinstance(encoded, dict):
        encoded = encoded["input_ids"]
    if not torch.is_tensor(encoded):
        encoded = torch.tensor(encoded, dtype=torch.long)
    if encoded.ndim == 1:
        encoded = encoded.unsqueeze(0)
    if encoded.ndim != 2 or encoded.shape[0] != 1 or encoded.shape[1] < 1:
        raise ValueError("Dhīr chat template did not produce one valid prompt sequence")
    return encoded.to(dtype=torch.long, device="cpu")


def load_model(which: str, checkpoint_dir: str | None, validation_sha: str):
    if which == "base":
        model, tokenizer, loading_info = Dhir2BNeuroCore.import_pretrained(
            model_id=DEFAULT_MODEL_ID,
            revision=BASE_REVISION,
            dtype=torch.bfloat16,
        )
        problems = {
            key: loading_info.get(key, [])
            for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
            if loading_info.get(key)
        }
        if problems:
            raise RuntimeError("base checkpoint loading audit failed: " + json.dumps(problems))
        backbone = model.backbone
        steps_completed = 0
        label = "pinned_unmodified_dhir2b_base"
    else:
        if not checkpoint_dir:
            raise ValueError("--checkpoint-dir is required for pilot generation")
        root = Path(checkpoint_dir)
        manifest = json.loads((root / "training_manifest.json").read_text(encoding="utf-8"))
        expected = {
            key: manifest[key]
            for key in (
                "base_model_id", "base_model_revision", "architecture_version",
                "dataset_id", "train_sha256", "validation_sha256", "tokenizer_vocab_sha256",
            )
        }
        if expected["base_model_id"] != DEFAULT_MODEL_ID:
            raise PermissionError("pilot checkpoint base model ID mismatch")
        if expected["base_model_revision"] != BASE_REVISION:
            raise PermissionError("pilot checkpoint base revision mismatch")
        if expected["architecture_version"] != ARCHITECTURE_VERSION:
            raise PermissionError("pilot checkpoint architecture mismatch")
        if expected["dataset_id"] != DATASET_ID or expected["validation_sha256"] != validation_sha:
            raise PermissionError("pilot checkpoint dataset or held-out hash mismatch")
        backbone, tokenizer, _checkpoint_state, steps_completed = load_resume_checkpoint(
            root, expected_metadata=expected
        )
        if steps_completed != 1:
            raise PermissionError(
                f"expected exactly the authorized one-step pilot checkpoint, got {steps_completed}"
            )
        label = "neurocore_one_step_gsm8k_pilot"

    tokenizer_hash = str(tokenizer.neurocore_manifest["tokenizer_vocab_sha256"])
    if tokenizer_hash != getattr(tokenizer, "neurocore_manifest", {}).get("tokenizer_vocab_sha256"):
        raise RuntimeError("tokenizer fingerprint could not be established")
    for parameter in backbone.parameters():
        parameter.requires_grad_(False)
        parameter.grad = None
    backbone.eval()
    if backbone.training or any(p.requires_grad for p in backbone.parameters()):
        raise RuntimeError("generation benchmark requires a frozen eval-only backbone")

    raw_tokenizer = getattr(tokenizer, "_tokenizer", tokenizer)
    eos_id = getattr(raw_tokenizer, "eos_token_id", None)
    if eos_id is None:
        eos_id = getattr(getattr(backbone, "generation_config", None), "eos_token_id", None)
    if eos_id is None:
        raise ValueError("cannot establish the pinned Dhīr EOS token ID")
    pad_id = getattr(raw_tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = eos_id

    return backbone, tokenizer, {
        "model_label": label,
        "pilot_steps_completed": steps_completed,
        "tokenizer_vocab_sha256": tokenizer_hash,
        "eos_token_id": eos_id,
        "pad_token_id": pad_id,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--which", choices=("base", "pilot"), required=True)
    parser.add_argument("--validation-jsonl", required=True)
    parser.add_argument("--dataset-manifest", required=True)
    parser.add_argument("--checkpoint-dir", default=None)
    parser.add_argument("--output", required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--max-sequence-length", type=int, default=512)
    parser.add_argument("--max-examples", type=int, default=16)
    parser.add_argument("--min-adaptive-tokens", type=int, default=1024)
    parser.add_argument("--max-adaptive-tokens", type=int, default=4096)
    parser.add_argument("--context-limit", type=int, default=16384)
    parser.add_argument("--context-reserve", type=int, default=128)
    parser.add_argument("--sample-seed", type=int, default=20261221)
    args = parser.parse_args()

    if not 1 <= args.threads <= 4:
        raise ValueError("threads must be in [1, 4]")
    if not 32 <= args.max_sequence_length <= 1024:
        raise ValueError("max sequence length must be in [32, 1024]")
    if not 1 <= args.max_examples <= 32:
        raise ValueError("max examples must be in [1, 32]")
    if args.min_adaptive_tokens != 1024 or args.max_adaptive_tokens != 4096:
        raise ValueError("adaptive generation range is fixed at 1,024–4,096 tokens")
    if args.context_limit < 1024 or args.context_reserve < 0:
        raise ValueError("invalid context limit or reserve")
    torch.set_num_threads(args.threads)

    validation_path = Path(args.validation_jsonl)
    dataset_manifest = json.loads(Path(args.dataset_manifest).read_text(encoding="utf-8"))
    if dataset_manifest.get("dataset_id") != DATASET_ID:
        raise PermissionError("benchmark dataset ID mismatch")
    source = dataset_manifest.get("source") or {}
    if source.get("revision") != SOURCE_REVISION or source.get("license_id") != "MIT":
        raise PermissionError("benchmark dataset source revision/license mismatch")
    validation_sha = sha256_file(validation_path)
    if (dataset_manifest.get("validation") or {}).get("sha256") != validation_sha:
        raise PermissionError("held-out dataset hash differs from its pinned manifest")

    backbone, tokenizer, model_facts = load_model(args.which, args.checkpoint_dir, validation_sha)
    rows = list(load_jsonl(validation_path))
    random.Random(args.sample_seed).shuffle(rows)

    selected: list[tuple[dict[str, Any], torch.Tensor, str, str, Any]] = []
    skipped_overlength: list[dict[str, Any]] = []
    eligible_count = 0
    for row in rows:
        prompt_ids = build_prompt_ids(tokenizer, row["prompt"])
        prompt_length = int(prompt_ids.shape[1])
        if prompt_length > args.max_sequence_length:
            skipped_overlength.append({
                "id": str(row["id"]),
                "prompt_tokens": prompt_length,
                "max_sequence_length": args.max_sequence_length,
            })
            continue
        eligible_count += 1
        if len(selected) < args.max_examples:
            gold = extract_gold(row["response"])
            budget = choose_adaptive_budget(
                row["prompt"], task="math_reasoning", prompt_tokens=prompt_length,
                context_limit=args.context_limit, context_reserve=args.context_reserve,
            )
            if not 1024 <= budget.effective_tokens <= 4096:
                raise RuntimeError(f"adaptive token budget out of range: {budget.effective_tokens}")
            selected.append((row, prompt_ids, sha256_ids(prompt_ids), gold, budget))

    if not selected:
        raise RuntimeError("no held-out prompts fit the configured prompt token limit")

    details: list[dict[str, Any]] = []
    started = time.monotonic()
    with torch.inference_mode():
        for row, input_ids, prompt_hash, gold, budget in selected:
            attention_mask = torch.ones_like(input_ids)
            generation = backbone.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=budget.effective_tokens,
                do_sample=False,
                num_beams=1,
                use_cache=True,
                eos_token_id=model_facts["eos_token_id"],
                pad_token_id=model_facts["pad_token_id"],
            )
            generated_ids = generation[0, input_ids.shape[1]:].detach().cpu()
            generated_token_count = int(generated_ids.numel())
            generated_text = tokenizer.decode(
                generated_ids.tolist(),
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            ).strip()
            prediction_match = PREDICTION_RE.search(generated_text)
            predicted = prediction_match.group(1) if prediction_match else None
            parse_failure = None if predicted is not None else "missing_terminal_gsm8k_final_marker"
            exact = False
            if predicted is not None:
                exact = normalize_number(predicted) == normalize_number(gold)
            details.append({
                "id": str(row["id"]),
                "prompt_sha256": prompt_hash,
                "prompt_tokens": int(input_ids.shape[1]),
                "adaptive_budget": budget.to_dict(),
                "max_new_tokens": budget.effective_tokens,
                "gold_answer": gold,
                "predicted_answer": predicted,
                "answer_parsed": predicted is not None,
                "exact_match": exact,
                "parse_failure": parse_failure,
                "generated_tokens": generated_token_count,
                "hit_generation_token_limit": generated_token_count >= budget.effective_tokens,
                "generated_text": generated_text[:3000],
            })

    elapsed = time.monotonic() - started
    count = len(details)
    parsed = sum(item["answer_parsed"] for item in details)
    correct = sum(item["exact_match"] for item in details)
    report = {
        "status": "READ_ONLY_GREEDY_GENERATION_EVALUATION_COMPLETED",
        **model_facts,
        "base_model_id": DEFAULT_MODEL_ID,
        "base_model_revision": BASE_REVISION,
        "architecture_version": ARCHITECTURE_VERSION,
        "dataset_id": DATASET_ID,
        "dataset_source_revision": SOURCE_REVISION,
        "validation_sha256": validation_sha,
        "sample_seed": args.sample_seed,
        "prompt_format": "pinned Dhīr native chat template; user-only prompt; exact SFT prefix",
        "decoding": {
            "strategy": "greedy",
            "do_sample": False,
            "num_beams": 1,
            "adaptive_budget_range": [1024, 4096],
            "adaptive_budget_selector": "adaptive_token_budget.choose_adaptive_budget task=math_reasoning",
            "context_limit": args.context_limit,
            "context_reserve": args.context_reserve,
            "per_example_budgets": {item["id"]: item["max_new_tokens"] for item in details},
            "use_cache": True,
            "prompt_truncation": False,
            "answer_parser": "strict terminal #### numeric marker; no numeric fallback",
        },
        "validation_examples_total": len(rows),
        "validation_examples_evaluated": count,
        "validation_examples_skipped_overlength": len(skipped_overlength),
        "validation_examples_eligible_not_evaluated_due_budget": max(0, eligible_count - count),
        "validation_max_examples_limit": args.max_examples,
        "examples_with_parseable_final_answer": parsed,
        "examples_with_exact_match": correct,
        "strict_exact_match_accuracy": correct / count,
        "answer_parse_rate": parsed / count,
        "examples_hit_generation_token_limit": sum(
            item["hit_generation_token_limit"] for item in details
        ),
        "mean_generated_tokens": sum(item["generated_tokens"] for item in details) / count,
        "elapsed_generation_seconds": round(elapsed, 3),
        "evaluated_ids": [item["id"] for item in details],
        "prompt_sha256_by_id": {item["id"]: item["prompt_sha256"] for item in details},
        "skipped_overlength": skipped_overlength,
        "examples": details,
        "optimizer_created": False,
        "optimizer_steps_this_evaluation": 0,
        "backward_called": False,
        "all_parameters_frozen": True,
        "training_or_quality_improvement_claim": False,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
