#!/usr/bin/env python3
"""Paired first-token logit-distribution audit; loads Base and Pilot sequentially."""
from __future__ import annotations

import argparse
import gc
import json
import math
import random
import statistics
from pathlib import Path
from typing import Any

import torch

from benchmark_generation_base_vs_pilot import (
    DATASET_ID,
    SOURCE_REVISION,
    build_prompt_ids,
    load_model,
    sha256_file,
    sha256_ids,
)
from full_weight_training import load_jsonl


def prepare_examples(tokenizer: Any, validation_path: Path, sample_seed: int,
                     max_examples: int, max_sequence_length: int):
    rows = load_jsonl(validation_path)
    random.Random(sample_seed).shuffle(rows)
    selected = []
    skipped = []
    for row in rows:
        ids = build_prompt_ids(tokenizer, row["prompt"])
        length = int(ids.shape[1])
        if length > max_sequence_length:
            skipped.append({"id": str(row["id"]), "prompt_tokens": length})
            continue
        selected.append({
            "id": str(row["id"]),
            "input_ids": ids,
            "prompt_sha256": sha256_ids(ids),
            "prompt_tokens": length,
        })
        if len(selected) >= max_examples:
            break
    if not selected:
        raise RuntimeError("no prompts fit the configured sequence limit")
    return selected, skipped


def collect_model(which: str, validation_path: Path, validation_sha: str,
                  checkpoint_dir: str | None, sample_seed: int,
                  max_examples: int, max_sequence_length: int, threads: int):
    torch.set_num_threads(threads)
    backbone, tokenizer, facts = load_model(which, checkpoint_dir, validation_sha)
    examples, skipped = prepare_examples(
        tokenizer, validation_path, sample_seed, max_examples, max_sequence_length
    )
    outputs: dict[str, torch.Tensor] = {}
    with torch.inference_mode():
        for item in examples:
            input_ids = item["input_ids"]
            mask = torch.ones_like(input_ids)
            result = backbone(
                input_ids=input_ids,
                attention_mask=mask,
                use_cache=False,
            )
            logits = result.logits[0, -1, :].detach().to(torch.float32)
            if not bool(torch.isfinite(logits).all()):
                raise FloatingPointError(f"non-finite next-token logits for {item['id']}")
            outputs[item["id"]] = torch.log_softmax(logits, dim=-1).cpu().contiguous()
            del result, logits, input_ids, mask
    summary = {
        "model": which,
        "model_label": facts.get("model_label"),
        "pilot_steps_completed": facts.get("pilot_steps_completed"),
        "tokenizer_vocab_sha256": facts.get("tokenizer_vocab_sha256"),
        "examples": [
            {k: v for k, v in item.items() if k != "input_ids"}
            for item in examples
        ],
        "skipped_overlength": skipped,
        "all_parameters_frozen": all(not p.requires_grad for p in backbone.parameters()),
        "optimizer_created": False,
        "optimizer_steps": 0,
        "backward_called": False,
    }
    del backbone, tokenizer
    gc.collect()
    return outputs, summary


def compare_distributions(logp: torch.Tensor, logq: torch.Tensor, top_k: int = 10):
    if logp.shape != logq.shape or logp.ndim != 1:
        raise ValueError("paired log-probability vectors must have identical 1-D shape")
    logm = torch.logaddexp(logp, logq) - math.log(2.0)
    p = logp.exp()
    q = logq.exp()
    kl_pq = torch.sum(p * (logp - logq)).item()
    kl_qp = torch.sum(q * (logq - logp)).item()
    js = 0.5 * (
        torch.sum(p * (logp - logm)).item()
        + torch.sum(q * (logq - logm)).item()
    )
    k = min(top_k, int(logp.numel()))
    top_p = torch.topk(logp, k=k).indices
    top_q = torch.topk(logq, k=k).indices
    overlap = len(set(top_p.tolist()) & set(top_q.tolist())) / k
    base_top1 = int(torch.argmax(logp).item())
    pilot_top1 = int(torch.argmax(logq).item())
    return {
        "vocab_size": int(logp.numel()),
        "base_top1_token_id": base_top1,
        "pilot_top1_token_id": pilot_top1,
        "top1_agreement": base_top1 == pilot_top1,
        "top10_overlap_fraction": overlap,
        "kl_base_to_pilot_nats": max(0.0, float(kl_pq)),
        "kl_pilot_to_base_nats": max(0.0, float(kl_qp)),
        "jensen_shannon_nats": max(0.0, float(js)),
        "base_entropy_nats": float(-(p * logp).sum().item()),
        "pilot_entropy_nats": float(-(q * logq).sum().item()),
        "base_top1_probability": float(p.max().item()),
        "pilot_top1_probability": float(q.max().item()),
    }


def audit_pair(base_outputs: dict[str, torch.Tensor], pilot_outputs: dict[str, torch.Tensor],
               base_summary: dict[str, Any], pilot_summary: dict[str, Any]) -> dict[str, Any]:
    if list(base_outputs) != list(pilot_outputs):
        raise ValueError("Base/Pilot prompt ID order differs")
    if base_summary["tokenizer_vocab_sha256"] != pilot_summary["tokenizer_vocab_sha256"]:
        raise ValueError("Base/Pilot tokenizer fingerprint differs")
    base_meta = {item["id"]: item for item in base_summary["examples"]}
    pilot_meta = {item["id"]: item for item in pilot_summary["examples"]}
    rows = []
    for example_id in base_outputs:
        if base_meta[example_id]["prompt_sha256"] != pilot_meta[example_id]["prompt_sha256"]:
            raise ValueError(f"prompt token hash differs for {example_id}")
        metrics = compare_distributions(base_outputs[example_id], pilot_outputs[example_id])
        rows.append({
            "id": example_id,
            "prompt_sha256": base_meta[example_id]["prompt_sha256"],
            "prompt_tokens": base_meta[example_id]["prompt_tokens"],
            **metrics,
        })
    js_values = [row["jensen_shannon_nats"] for row in rows]
    kl_values = [row["kl_base_to_pilot_nats"] for row in rows]
    top1_agreements = sum(row["top1_agreement"] for row in rows)
    overlaps = [row["top10_overlap_fraction"] for row in rows]
    return {
        "status": "READ_ONLY_PAIRED_FIRST_TOKEN_LOGIT_AUDIT_COMPLETED",
        "evaluation_scope": (
            "Next-token probability distribution after each complete user prompt; "
            "this is a first-response-token diagnostic, not a full generation trajectory."
        ),
        "base_model": base_summary["model_label"],
        "pilot_model": pilot_summary["model_label"],
        "pilot_steps_completed": pilot_summary["pilot_steps_completed"],
        "tokenizer_vocab_sha256": base_summary["tokenizer_vocab_sha256"],
        "same_prompt_ids_and_hashes": True,
        "examples_evaluated": len(rows),
        "top1_token_agreement_count": top1_agreements,
        "top1_token_agreement_fraction": top1_agreements / len(rows),
        "mean_top10_overlap_fraction": statistics.mean(overlaps),
        "mean_jensen_shannon_nats": statistics.mean(js_values),
        "median_jensen_shannon_nats": statistics.median(js_values),
        "maximum_jensen_shannon_nats": max(js_values),
        "mean_kl_base_to_pilot_nats": statistics.mean(kl_values),
        "mean_base_entropy_nats": statistics.mean(r["base_entropy_nats"] for r in rows),
        "mean_pilot_entropy_nats": statistics.mean(r["pilot_entropy_nats"] for r in rows),
        "base": base_summary,
        "pilot": pilot_summary,
        "per_example": rows,
        "interpretation": (
            "Large divergence means the one-step pilot changed next-token preferences; "
            "it does not alone prove causal harm. Interpret together with tensor drift "
            "and the generation benchmark."
        ),
        "optimizer_created": False,
        "optimizer_steps": 0,
        "backward_called": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--validation-jsonl", required=True)
    parser.add_argument("--dataset-manifest", required=True)
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--max-examples", type=int, default=16)
    parser.add_argument("--max-sequence-length", type=int, default=512)
    parser.add_argument("--sample-seed", type=int, default=20261221)
    args = parser.parse_args()
    if not 1 <= args.threads <= 4 or not 1 <= args.max_examples <= 32:
        raise ValueError("threads must be 1..4 and max_examples 1..32")

    validation_path = Path(args.validation_jsonl)
    manifest = json.loads(Path(args.dataset_manifest).read_text(encoding="utf-8"))
    if manifest.get("dataset_id") != DATASET_ID:
        raise PermissionError("dataset ID mismatch")
    source = manifest.get("source") or {}
    if source.get("revision") != SOURCE_REVISION or source.get("license_id") != "MIT":
        raise PermissionError("dataset source revision/license mismatch")
    validation_sha = sha256_file(validation_path)
    if (manifest.get("validation") or {}).get("sha256") != validation_sha:
        raise PermissionError("held-out validation hash mismatch")

    base_outputs, base_summary = collect_model(
        "base", validation_path, validation_sha, None, args.sample_seed,
        args.max_examples, args.max_sequence_length, args.threads,
    )
    pilot_outputs, pilot_summary = collect_model(
        "pilot", validation_path, validation_sha, args.checkpoint_dir, args.sample_seed,
        args.max_examples, args.max_sequence_length, args.threads,
    )
    report = audit_pair(base_outputs, pilot_outputs, base_summary, pilot_summary)
    report["validation_sha256"] = validation_sha
    report["sample_seed"] = args.sample_seed
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    compact = {key: value for key, value in report.items() if key not in ("per_example", "base", "pilot")}
    print(json.dumps(compact, ensure_ascii=False, indent=2))
    for row in report["per_example"]:
        print(
            f"{row['id']}: top1={row['top1_agreement']} "
            f"top10_overlap={row['top10_overlap_fraction']:.2f} "
            f"JS={row['jensen_shannon_nats']:.5f}"
        )


if __name__ == "__main__":
    main()
