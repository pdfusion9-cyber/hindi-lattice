#!/usr/bin/env python3
"""Read-only teacher-forced full-answer token-distribution audit.

Both frozen models see identical pinned chat-template token sequences. No
optimizer, backward pass, generation rollout, truncation, or weight update is
performed. Base logits are staged as FP16 on disk to keep CPU RAM bounded;
metrics are accumulated in FP32 chunks.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import random
import shutil
import statistics
import tempfile
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from benchmark_generation_base_vs_pilot import (
    DATASET_ID,
    SOURCE_REVISION,
    load_model,
    sha256_file,
)
from full_weight_training import (
    SequenceLengthError,
    encode_prompt_response,
    load_jsonl,
)


def tensor_sha256(tensor: torch.Tensor) -> str:
    payload = tensor.detach().cpu().contiguous().numpy().tobytes()
    return hashlib.sha256(payload).hexdigest()


def prepare_examples(tokenizer: Any, rows: list[dict[str, Any]], *,
                     seed: int, max_examples: int, max_sequence_length: int):
    shuffled = list(rows)
    random.Random(seed).shuffle(shuffled)
    selected = []
    skipped = []
    eligible = 0
    for row in shuffled:
        try:
            batch = encode_prompt_response(
                tokenizer, row["prompt"], row["response"],
                max_sequence_length=max_sequence_length,
            )
        except SequenceLengthError as exc:
            skipped.append({
                "id": str(row["id"]),
                "sequence_length": exc.sequence_length,
                "max_sequence_length": exc.max_sequence_length,
            })
            continue
        labels = batch["labels"][0]
        target_positions = torch.nonzero(labels.ne(-100), as_tuple=False).flatten()
        if target_positions.numel() == 0 or int(target_positions[0]) < 1:
            raise ValueError(f"invalid target-token mask for {row['id']}")
        eligible += 1
        if len(selected) < max_examples:
            input_ids = batch["input_ids"].detach().cpu().long().contiguous()
            target_ids = labels.index_select(0, target_positions).detach().cpu().long()
            selected.append({
                "id": str(row["id"]),
                "input_ids": input_ids,
                "target_positions": target_positions.detach().cpu().long(),
                "target_ids": target_ids,
                "sequence_tokens": int(input_ids.shape[1]),
                "target_tokens": int(target_ids.numel()),
                "sequence_sha256": tensor_sha256(input_ids),
                "target_sha256": tensor_sha256(target_ids),
            })
        if len(selected) >= max_examples:
            break
    if not selected:
        raise RuntimeError("no complete prompt/response sequences fit the configured limit")
    return selected, skipped, eligible


def forward_target_logits(backbone: torch.nn.Module, example: dict[str, Any]) -> torch.Tensor:
    ids = example["input_ids"]
    target_positions = example["target_positions"]
    predicted_positions = target_positions - 1
    attention_mask = torch.ones_like(ids)
    with torch.inference_mode():
        output = backbone(
            input_ids=ids,
            attention_mask=attention_mask,
            use_cache=False,
        )
        logits = output.logits[0].index_select(0, predicted_positions)
        if not bool(torch.isfinite(logits).all()):
            raise FloatingPointError(f"non-finite logits for {example['id']}")
        # FP16 disk staging bounds storage; all distribution metrics are
        # calculated after promoting these staged logits back to FP32.
        return logits.detach().to(torch.float16).cpu().contiguous()


def evaluate_base(validation_path: Path, validation_sha: str, sample_seed: int,
                  max_examples: int, max_sequence_length: int, threads: int,
                  spool_dir: Path):
    torch.set_num_threads(threads)
    backbone, tokenizer, facts = load_model("base", None, validation_sha)
    rows = load_jsonl(validation_path)
    examples, skipped, eligible = prepare_examples(
        tokenizer, rows, seed=sample_seed, max_examples=max_examples,
        max_sequence_length=max_sequence_length,
    )
    metadata = []
    for index, example in enumerate(examples):
        staged = forward_target_logits(backbone, example)
        path = spool_dir / f"base_{index:03d}.pt"
        torch.save({"logits_fp16": staged}, path)
        metadata.append({
            "id": example["id"],
            "spool_file": path.name,
            "sequence_tokens": example["sequence_tokens"],
            "target_tokens": example["target_tokens"],
            "sequence_sha256": example["sequence_sha256"],
            "target_sha256": example["target_sha256"],
            "base_vocab_size": int(staged.shape[-1]),
        })
        del staged
    all_frozen = all(not parameter.requires_grad for parameter in backbone.parameters())
    result = {
        "model_label": facts["model_label"],
        "pilot_steps_completed": facts["pilot_steps_completed"],
        "tokenizer_vocab_sha256": facts["tokenizer_vocab_sha256"],
        "all_parameters_frozen": all_frozen,
        "examples": metadata,
        "skipped_overlength": skipped,
        "eligible_examples_seen": eligible,
    }
    del backbone, tokenizer
    gc.collect()
    return examples, result


def compare_logits(base_logits: torch.Tensor, pilot_logits: torch.Tensor,
                   target_ids: torch.Tensor, chunk_tokens: int = 8) -> dict[str, Any]:
    if base_logits.shape != pilot_logits.shape:
        raise ValueError("Base/Pilot target-logit shapes differ")
    if base_logits.ndim != 2 or target_ids.ndim != 1:
        raise ValueError("expected [target_tokens, vocab] logits and [target_tokens] labels")
    if base_logits.shape[0] != target_ids.numel():
        raise ValueError("target token count does not match logit rows")
    token_count = int(target_ids.numel())
    vocab_size = int(base_logits.shape[-1])
    sums = {
        "js": 0.0, "kl_base_to_pilot": 0.0, "kl_pilot_to_base": 0.0,
        "base_entropy": 0.0, "pilot_entropy": 0.0,
        "base_nll": 0.0, "pilot_nll": 0.0,
        "top1_agreements": 0, "top10_overlap": 0.0,
    }
    for start in range(0, token_count, chunk_tokens):
        end = min(token_count, start + chunk_tokens)
        lp = F.log_softmax(base_logits[start:end].float(), dim=-1)
        lq = F.log_softmax(pilot_logits[start:end].float(), dim=-1)
        logm = torch.logaddexp(lp, lq) - math.log(2.0)
        p, q = lp.exp(), lq.exp()
        sums["js"] += float((0.5 * (
            (p * (lp - logm)).sum(dim=-1)
            + (q * (lq - logm)).sum(dim=-1)
        )).sum().item())
        sums["kl_base_to_pilot"] += float((p * (lp - lq)).sum(dim=-1).sum().item())
        sums["kl_pilot_to_base"] += float((q * (lq - lp)).sum(dim=-1).sum().item())
        sums["base_entropy"] += float((-(p * lp).sum(dim=-1)).sum().item())
        sums["pilot_entropy"] += float((-(q * lq).sum(dim=-1)).sum().item())
        labels = target_ids[start:end].view(-1, 1)
        sums["base_nll"] += float((-lp.gather(1, labels)).sum().item())
        sums["pilot_nll"] += float((-lq.gather(1, labels)).sum().item())
        top_p = torch.topk(lp, k=min(10, vocab_size), dim=-1).indices
        top_q = torch.topk(lq, k=min(10, vocab_size), dim=-1).indices
        sums["top1_agreements"] += int(top_p[:, :1].eq(top_q[:, :1]).sum().item())
        overlap = (top_p.unsqueeze(2) == top_q.unsqueeze(1)).any(dim=2).sum(dim=1)
        sums["top10_overlap"] += float((overlap.float() / min(10, vocab_size)).sum().item())
        del lp, lq, logm, p, q, top_p, top_q
    return {
        "target_tokens": token_count,
        "vocab_size": vocab_size,
        "top1_token_agreement_fraction": sums["top1_agreements"] / token_count,
        "mean_top10_overlap_fraction": sums["top10_overlap"] / token_count,
        "mean_jensen_shannon_nats": sums["js"] / token_count,
        "mean_kl_base_to_pilot_nats": sums["kl_base_to_pilot"] / token_count,
        "mean_kl_pilot_to_base_nats": sums["kl_pilot_to_base"] / token_count,
        "mean_base_entropy_nats": sums["base_entropy"] / token_count,
        "mean_pilot_entropy_nats": sums["pilot_entropy"] / token_count,
        "base_teacher_forced_nll_nats_per_token": sums["base_nll"] / token_count,
        "pilot_teacher_forced_nll_nats_per_token": sums["pilot_nll"] / token_count,
        "teacher_forced_nll_delta_pilot_minus_base": (sums["pilot_nll"] - sums["base_nll"]) / token_count,
    }


def evaluate_pilot(examples: list[dict[str, Any]], base_meta: dict[str, Any],
                   checkpoint_dir: str, validation_sha: str, threads: int,
                   spool_dir: Path, chunk_tokens: int):
    torch.set_num_threads(threads)
    backbone, tokenizer, facts = load_model("pilot", checkpoint_dir, validation_sha)
    if facts["tokenizer_vocab_sha256"] != base_meta["tokenizer_vocab_sha256"]:
        raise RuntimeError("Base/Pilot tokenizer vocabulary fingerprints differ")
    if not all(not parameter.requires_grad for parameter in backbone.parameters()):
        raise RuntimeError("Pilot parameters are not fully frozen")
    by_id = {entry["id"]: entry for entry in base_meta["examples"]}
    per_example = []
    for index, example in enumerate(examples):
        entry = by_id[example["id"]]
        if entry["sequence_sha256"] != example["sequence_sha256"] or entry["target_sha256"] != example["target_sha256"]:
            raise RuntimeError(f"paired target sequence mismatch for {example['id']}")
        base_path = spool_dir / entry["spool_file"]
        base_payload = torch.load(base_path, map_location="cpu", weights_only=True)
        base_logits = base_payload["logits_fp16"]
        pilot_logits = forward_target_logits(backbone, example)
        metrics = compare_logits(base_logits, pilot_logits, example["target_ids"], chunk_tokens)
        per_example.append({
            "id": example["id"],
            "sequence_tokens": example["sequence_tokens"],
            **metrics,
        })
        del base_payload, base_logits, pilot_logits
        base_path.unlink(missing_ok=True)
    all_frozen = all(not parameter.requires_grad for parameter in backbone.parameters())
    del backbone, tokenizer
    gc.collect()
    return per_example, {
        "model_label": facts["model_label"],
        "pilot_steps_completed": facts["pilot_steps_completed"],
        "tokenizer_vocab_sha256": facts["tokenizer_vocab_sha256"],
        "all_parameters_frozen": all_frozen,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--validation-jsonl", required=True)
    parser.add_argument("--dataset-manifest", required=True)
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--max-examples", type=int, default=16)
    parser.add_argument("--max-sequence-length", type=int, default=512)
    parser.add_argument("--sample-seed", type=int, default=20261221)
    parser.add_argument("--chunk-tokens", type=int, default=8)
    args = parser.parse_args()
    if not 1 <= args.threads <= 4 or not 1 <= args.max_examples <= 32:
        raise ValueError("threads must be 1..4 and max_examples 1..32")
    if not 32 <= args.max_sequence_length <= 1024 or not 1 <= args.chunk_tokens <= 32:
        raise ValueError("sequence length must be 32..1024 and chunk tokens 1..32")
    validation_path = Path(args.validation_jsonl)
    manifest = json.loads(Path(args.dataset_manifest).read_text(encoding="utf-8"))
    if manifest.get("dataset_id") != DATASET_ID:
        raise PermissionError("dataset ID mismatch")
    source = manifest.get("source") or {}
    if source.get("revision") != SOURCE_REVISION or source.get("license_id") != "MIT":
        raise PermissionError("dataset revision/license mismatch")
    validation_sha = sha256_file(validation_path)
    if (manifest.get("validation") or {}).get("sha256") != validation_sha:
        raise PermissionError("held-out validation hash mismatch")

    with tempfile.TemporaryDirectory(prefix="neurocore-seq-logits-") as temp:
        spool_dir = Path(temp)
        examples, base = evaluate_base(
            validation_path, validation_sha, args.sample_seed,
            args.max_examples, args.max_sequence_length, args.threads, spool_dir,
        )
        per_example, pilot = evaluate_pilot(
            examples, base, args.checkpoint_dir, validation_sha,
            args.threads, spool_dir, args.chunk_tokens,
        )
    if not base["all_parameters_frozen"] or not pilot["all_parameters_frozen"]:
        raise RuntimeError("read-only evaluation invariant failed")
    if base["tokenizer_vocab_sha256"] != pilot["tokenizer_vocab_sha256"]:
        raise RuntimeError("Base/Pilot tokenizer hash mismatch")

    total_tokens = sum(row["target_tokens"] for row in per_example)
    weighted_keys = (
        "top1_token_agreement_fraction", "mean_top10_overlap_fraction",
        "mean_jensen_shannon_nats", "mean_kl_base_to_pilot_nats",
        "mean_kl_pilot_to_base_nats", "mean_base_entropy_nats",
        "mean_pilot_entropy_nats", "base_teacher_forced_nll_nats_per_token",
        "pilot_teacher_forced_nll_nats_per_token",
        "teacher_forced_nll_delta_pilot_minus_base",
    )
    aggregate = {
        key: sum(row[key] * row["target_tokens"] for row in per_example) / total_tokens
        for key in weighted_keys
    }
    report = {
        "status": "READ_ONLY_PAIRED_TEACHER_FORCED_SEQUENCE_LOGIT_AUDIT_COMPLETED",
        "evaluation_scope": (
            "Every supervised assistant answer token, conditioned on the identical gold "
            "prefix from the pinned GSM8K response; not a free-running generation benchmark."
        ),
        "base_model": base["model_label"],
        "pilot_model": pilot["model_label"],
        "pilot_steps_completed": pilot["pilot_steps_completed"],
        "tokenizer_vocab_sha256": base["tokenizer_vocab_sha256"],
        "same_full_sequence_token_ids_and_targets": True,
        "examples_evaluated": len(per_example),
        "target_tokens_evaluated": total_tokens,
        "skipped_overlength": base["skipped_overlength"],
        "eligible_examples_seen": base["eligible_examples_seen"],
        "metrics_weighted_by_target_token_count": aggregate,
        "per_example": per_example,
        "logit_staging_dtype": "float16 on disk; metrics promoted to float32",
        "optimizer_created": False,
        "optimizer_steps": 0,
        "backward_called": False,
        "base_all_parameters_frozen": base["all_parameters_frozen"],
        "pilot_all_parameters_frozen": pilot["all_parameters_frozen"],
        "interpretation": (
            "Teacher-forced NLL compares probability assigned to the same reference answer "
            "tokens. Lower Pilot NLL would indicate better likelihood on this held-out sample, "
            "not proof of better free-generation accuracy or general reasoning."
        ),
        "validation_sha256": validation_sha,
        "sample_seed": args.sample_seed,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "examples_evaluated": report["examples_evaluated"],
        "target_tokens_evaluated": total_tokens,
        **aggregate,
        "optimizer_steps": 0,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
