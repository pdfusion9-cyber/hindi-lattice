"""Train the native Dhīr/NeuroCore dense backbone on a reviewed local-doc corpus.

This trainer is intentionally separate from the GSM8K one-step pilot. It
requires an exact user-owned local-document approval manifest, verifies all
source/train/validation/tokenizer hashes, and writes a new candidate checkpoint
without mutating the immutable source model.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import torch
from transformers import Adafactor

from full_weight_training import (
    enable_full_dense_training,
    enable_gradient_checkpointing,
    encode_prompt_response,
    evaluate_loss,
    save_full_weight_checkpoint,
    training_step,
    load_resume_checkpoint,
)
from dhir2b_neurocore import (
    ARCHITECTURE_VERSION,
    DEFAULT_MODEL_ID,
    Dhir2BNeuroCore,
    config_facts,
)
from neurocore_tokenizer import NeuroCoreTokenizer

BASE_REVISION = "7cbe444cd1e45e25197cfa0f683b2cb575858169"
FORBIDDEN_TRAINABLE = ("expert", "lora", "adapter", "router")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_rows(path: Path) -> list[dict[str, Any]]:
    rows, seen = [], set()
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8").split("\n"), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        row_id = row.get("id")
        text = row.get("text")
        if not isinstance(row_id, str) or not row_id or row_id in seen:
            raise ValueError(f"{path}:{line_number}: invalid or duplicate row id")
        if not isinstance(text, str) or len(text.strip()) < 80:
            raise ValueError(f"{path}:{line_number}: text must be at least 80 characters")
        prompt, response = row.get("prompt"), row.get("response")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"{path}:{line_number}: non-empty prompt is required")
        if not isinstance(response, str) or len(response.strip()) < 80:
            raise ValueError(f"{path}:{line_number}: response must be at least 80 characters")
        if response != text:
            raise ValueError(f"{path}:{line_number}: response/text mismatch")
        for key in ("document_id", "source_sha256", "extracted_text_sha256"):
            if not isinstance(row.get(key), str) or not row[key]:
                raise ValueError(f"{path}:{line_number}: provenance field {key} is required")
        seen.add(row_id)
        rows.append(row)
    if not rows:
        raise ValueError(f"no training examples in {path}")
    return rows


def validate_document_approval(
    approval: dict[str, Any],
    *,
    dataset_manifest: dict[str, Any],
    train_sha256: str,
    validation_sha256: str,
    tokenizer_vocab_sha256: str,
    requested_steps: int,
) -> dict[str, Any]:
    if approval.get("approved") is not True:
        raise PermissionError("local-document training approval is not approved")
    if approval.get("approval_scope") != "user_owned_local_documents_full_dense_internal":
        raise PermissionError("approval does not authorize this local-document full-dense training scope")
    for key in ("training_consent", "rights_confirmed", "personal_data_reviewed", "local_only", "validation_held_out"):
        if approval.get(key) is not True:
            raise PermissionError(f"approval must explicitly confirm {key}")
    if approval.get("internal_training_allowed") is not True:
        raise PermissionError("internal training is not authorized")
    if approval.get("commercial_training_allowed") is not False or approval.get("public_redistribution_allowed") is not False:
        raise PermissionError("commercial training and public redistribution must remain disabled")
    for key, value in (
        ("dataset_id", dataset_manifest.get("dataset_id")),
        ("base_model_id", DEFAULT_MODEL_ID),
        ("base_model_revision", BASE_REVISION),
        ("architecture_version", ARCHITECTURE_VERSION),
    ):
        if approval.get(key) != value:
            raise PermissionError(f"approval identity mismatch: {key}")
    if dataset_manifest.get("status") not in {
        "LOCAL_DOCUMENT_CORPUS_READY_FOR_REVIEWED_TRAINING",
        "LOCAL_DOCUMENT_CORPUS_READY_FOR_TRAINING_REVIEW",
    }:
        raise PermissionError("document dataset manifest has not reached a review-ready status")
    for key, observed in (
        ("train_sha256", train_sha256),
        ("validation_sha256", validation_sha256),
    ):
        if approval.get("content_hashes", {}).get(key) != observed:
            raise PermissionError(f"approved document corpus hash mismatch: {key}")
        if dataset_manifest.get(key) != observed:
            raise PermissionError(f"dataset manifest hash mismatch: {key}")
    manifest_hash = sha256_file(Path("dataset_manifest.json"))
    if approval.get("content_hashes", {}).get("dataset_manifest_sha256") != manifest_hash:
        raise PermissionError("dataset manifest SHA-256 does not match the training approval")
    if approval.get("content_hashes", {}).get("tokenizer_vocab_sha256") not in {
        "verified_at_training_time", tokenizer_vocab_sha256
    }:
        raise PermissionError("document training approval tokenizer fingerprint mismatch")
    maximum = approval.get("maximum_optimizer_steps")
    if isinstance(maximum, bool) or not isinstance(maximum, int) or not 1 <= maximum <= 64:
        raise PermissionError("document approval must set a 1..64 optimizer-step ceiling")
    if isinstance(requested_steps, bool) or not isinstance(requested_steps, int) or requested_steps < 1:
        raise ValueError("requested steps must be positive")
    if requested_steps > maximum:
        raise PermissionError("requested optimizer steps exceed user-approved document-training ceiling")
    source_ledger = approval.get("source_ledger")
    if not isinstance(source_ledger, list) or not source_ledger:
        raise PermissionError("document source ledger is required")
    source_hashes = {row.get("source_sha256") for row in source_ledger if isinstance(row, dict)}
    for row in dataset_manifest.get("source_documents", []):
        if row.get("source_sha256") not in source_hashes:
            raise PermissionError("dataset source ledger does not match the approval")
    return {
        "approval_id": str(approval.get("approval_id", "")),
        "maximum_optimizer_steps": maximum,
        "requested_optimizer_steps": requested_steps,
        "source_document_count": int(approval.get("source_document_count", 0)),
        "train_sha256": train_sha256,
        "validation_sha256": validation_sha256,
        "dataset_manifest_sha256": manifest_hash,
        "tokenizer_vocab_sha256": tokenizer_vocab_sha256,
    }


def train_document_corpus(
    *,
    dataset_dir: str | Path,
    approval_path: str | Path,
    output_dir: str | Path,
    steps: int = 8,
    max_sequence_length: int = 1024,
    validation_examples: int = 8,
    checkpoint_every_steps: int = 1,
    max_walltime_minutes: int = 240,
    threads: int = 4,
    resume_from: str | Path | None = None,
) -> dict[str, Any]:
    root = Path(dataset_dir).expanduser().resolve()
    train_path, validation_path = root / "train.jsonl", root / "validation.jsonl"
    manifest_path = root / "dataset_manifest.json"
    approval_file = Path(approval_path).expanduser().resolve()
    for path in (train_path, validation_path, manifest_path, approval_file):
        if not path.is_file():
            raise FileNotFoundError(path)
    train_sha, validation_sha = sha256_file(train_path), sha256_file(validation_path)
    dataset_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    approval = json.loads(approval_file.read_text(encoding="utf-8"))
    rows, validation_rows = load_rows(train_path), load_rows(validation_path)
    train_ids = {row["id"] for row in rows}
    validation_ids = {row["id"] for row in validation_rows}
    if train_ids & validation_ids:
        raise PermissionError("training and held-out validation row IDs overlap")
    train_docs = {row["document_id"] for row in rows}
    validation_docs = {row["document_id"] for row in validation_rows}
    split = (dataset_manifest.get("split_audit") or {}).get("strategy")
    if split == "document_level_hash_split_no_cross_document_leakage" and train_docs & validation_docs:
        raise PermissionError("document-level train/validation leakage detected")

    if resume_from:
        manifest = json.loads((Path(resume_from) / "training_manifest.json").read_text(encoding="utf-8"))
        if manifest.get("dataset_id") != dataset_manifest.get("dataset_id"):
            raise PermissionError("resume checkpoint uses a different document dataset")
        if manifest.get("train_sha256") != train_sha or manifest.get("validation_sha256") != validation_sha:
            raise PermissionError("resume checkpoint corpus hashes differ from the current approved data")
        backbone, tokenizer, resume_state, steps_before = load_resume_checkpoint(
            Path(resume_from),
            expected_metadata={
                "base_model_id": DEFAULT_MODEL_ID,
                "base_model_revision": BASE_REVISION,
                "architecture_version": ARCHITECTURE_VERSION,
                "dataset_id": dataset_manifest["dataset_id"],
                "train_sha256": train_sha,
                "validation_sha256": validation_sha,
            },
        )
    else:
        model, tokenizer, loading_info = Dhir2BNeuroCore.import_pretrained(
            model_id=DEFAULT_MODEL_ID, revision=BASE_REVISION, dtype=torch.bfloat16
        )
        problems = {
            key: loading_info.get(key, [])
            for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
            if loading_info.get(key)
        }
        if problems:
            raise RuntimeError("immutable base checkpoint loading audit failed: " + json.dumps(problems))
        if model.num_decoder_layers != 28 or model.vocab_size != 131072:
            raise RuntimeError("loaded Dhīr checkpoint architecture/tokenizer size mismatch")
        backbone = model.backbone
        resume_state, steps_before = None, 0

    tokenizer_sha = str(tokenizer.neurocore_manifest["tokenizer_vocab_sha256"])
    authorization = validate_document_approval(
        approval,
        dataset_manifest=dataset_manifest,
        train_sha256=train_sha,
        validation_sha256=validation_sha,
        tokenizer_vocab_sha256=tokenizer_sha,
        requested_steps=steps,
    )
    if steps < steps_before:
        raise ValueError("target optimizer steps cannot be less than the checkpoint's completed step count")
    parameter_audit = enable_full_dense_training(backbone)
    names = [name.casefold() for name, parameter in backbone.named_parameters() if parameter.requires_grad]
    if any(any(term in name for term in FORBIDDEN_TRAINABLE) for name in names):
        raise RuntimeError("document training attempted to enable Experts/LoRA/adapters/router")
    enable_gradient_checkpointing(backbone)
    torch.set_num_threads(max(1, min(threads, 8)))
    optimizer = Adafactor(
        [parameter for parameter in backbone.parameters() if parameter.requires_grad],
        lr=1e-5, scale_parameter=False, relative_step=False, warmup_init=False,
        clip_threshold=1.0, weight_decay=0.0,
    )
    metadata = {
        "base_model_id": DEFAULT_MODEL_ID,
        "base_model_revision": BASE_REVISION,
        "architecture_version": ARCHITECTURE_VERSION,
        "dataset_id": dataset_manifest["dataset_id"],
        "dataset_source": "user_owned_local_documents",
        "dataset_manifest_sha256": authorization["dataset_manifest_sha256"],
        "train_sha256": train_sha,
        "validation_sha256": validation_sha,
        "tokenizer_vocab_sha256": tokenizer_sha,
        "approval_id": authorization["approval_id"],
        "approval_scope": "user_owned_local_documents_full_dense_internal",
        "optimizer": "Adafactor",
        "optimizer_steps_authorized_max": authorization["maximum_optimizer_steps"],
        "full_dense_parameters": parameter_audit["total_parameters"],
        "source_document_count": authorization["source_document_count"],
        "training_rows": len(rows),
        "validation_rows": len(validation_rows),
        "commercial_training_allowed": False,
        "public_redistribution_allowed": False,
        "local_document_content_uploaded": False,
    }
    if resume_state is not None:
        from full_weight_training import restore_optimizer_state
        steps_before = restore_optimizer_state(optimizer, resume_state, expected_metadata=metadata)

    start = time.monotonic()
    losses = []
    completed = steps_before
    for target_step in range(steps_before + 1, steps + 1):
        if time.monotonic() - start >= max_walltime_minutes * 60:
            break
        row = rows[(target_step - 1) % len(rows)]
        batch = encode_prompt_response(
            tokenizer,
            row["prompt"],
            row["response"],
            max_sequence_length=max_sequence_length,
        )
        loss = training_step(backbone, optimizer, batch)
        losses.append(loss)
        completed = target_step
        if completed % checkpoint_every_steps == 0 or completed == steps:
            save_full_weight_checkpoint(
                backbone, tokenizer, optimizer, Path(output_dir),
                steps_completed=completed, metadata=metadata,
            )
    if completed == steps_before:
        raise RuntimeError("training wall-time elapsed before an optimizer step was completed")
    validation = evaluate_loss(
        backbone, tokenizer, validation_rows,
        max_sequence_length=max_sequence_length, max_examples=validation_examples,
    )
    report = {
        "status": "LOCAL_DOCUMENT_FULL_DENSE_WEIGHTS_UPDATED",
        "training_performed": True,
        "model_weights_updated": True,
        "checkpoint_kind": "full_dense_dhir_neurocore",
        "experts": False, "lora": False, "adapters": False, "routers": False,
        "base_model_id": DEFAULT_MODEL_ID,
        "base_model_revision": BASE_REVISION,
        "dataset_id": dataset_manifest["dataset_id"],
        "dataset_manifest_sha256": authorization["dataset_manifest_sha256"],
        "train_sha256": train_sha,
        "validation_sha256": validation_sha,
        "source_document_count": authorization["source_document_count"],
        "train_examples": len(rows),
        "validation_examples": len(validation_rows),
        "optimizer": "Adafactor",
        "optimizer_steps_completed_total": completed,
        "optimizer_steps_this_session": len(losses),
        "losses_this_session": losses,
        "held_out_validation_loss": validation["loss"],
        "held_out_validation_examples_total": validation["examples_total"],
        "held_out_validation_examples_evaluated": validation["examples_evaluated"],
        "held_out_validation_examples_skipped_overlength": validation["examples_skipped_overlength"],
        "held_out_validation_examples_eligible_not_evaluated_due_budget": validation["examples_eligible_not_evaluated_due_budget"],
        "base_checkpoint_unchanged": True,
        "new_candidate_checkpoint_written": True,
        "automatic_candidate_promotion": False,
        "training_data_uploaded": False,
        "elapsed_seconds": round(time.monotonic() - start, 2),
        "checkpoint_path": str(Path(output_dir) / "full_weight_checkpoint"),
    }
    report_path = Path(output_dir) / "document_full_weight_training_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Full-dense NeuroCore training on a reviewed local-document corpus.")
    parser.add_argument("--dataset-dir", required=True)
    parser.add_argument("--approval", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--max-sequence-length", type=int, default=1024)
    parser.add_argument("--validation-examples", type=int, default=8)
    parser.add_argument("--checkpoint-every-steps", type=int, default=1)
    parser.add_argument("--max-walltime-minutes", type=int, default=240)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--resume-from")
    args = parser.parse_args()
    report = train_document_corpus(
        dataset_dir=args.dataset_dir,
        approval_path=args.approval,
        output_dir=args.output_dir,
        steps=args.steps,
        max_sequence_length=args.max_sequence_length,
        validation_examples=args.validation_examples,
        checkpoint_every_steps=args.checkpoint_every_steps,
        max_walltime_minutes=args.max_walltime_minutes,
        threads=args.threads,
        resume_from=args.resume_from,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
