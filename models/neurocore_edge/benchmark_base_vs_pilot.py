"""Read-only comparison of pinned Dhīr-2B base vs one-step NeuroCore pilot.

This utility does inference/evaluation only. It never constructs an optimizer,
calls backward(), or updates model weights.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any

import torch

from dhir2b_neurocore import Dhir2BNeuroCore
from full_weight_training import (
    ARCHITECTURE_VERSION,
    BASE_REVISION,
    DEFAULT_MODEL_ID,
    evaluate_loss,
    load_jsonl,
    load_resume_checkpoint,
)

DATASET_ID = "openai_gsm8k_mit_full_weight_v1"
SOURCE_REVISION = "3101c7d5072418e28b9008a6636bde82a006892c"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


class _LossCapture(torch.nn.Module):
    """Capture each per-example loss while preserving read-only evaluation."""

    def __init__(self, inner: torch.nn.Module):
        super().__init__()
        self.inner = inner
        self.losses: list[float] = []

    def forward(self, **kwargs: Any) -> Any:
        output = self.inner(**kwargs)
        if output.loss is None or not bool(torch.isfinite(output.loss)):
            raise FloatingPointError("captured evaluation loss is missing or non-finite")
        self.losses.append(float(output.loss.detach().cpu().item()))
        return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--which", choices=("base", "pilot"), required=True)
    parser.add_argument("--validation-jsonl", required=True)
    parser.add_argument("--dataset-manifest", required=True)
    parser.add_argument("--checkpoint-dir", default=None)
    parser.add_argument("--output", required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--max-sequence-length", type=int, default=512)
    parser.add_argument("--max-examples", type=int, default=32)
    parser.add_argument("--sample-seed", type=int, default=20261220)
    args = parser.parse_args()

    if not 1 <= args.threads <= 4:
        raise ValueError("threads must be in [1, 4]")
    if args.max_sequence_length < 32 or args.max_sequence_length > 1024:
        raise ValueError("max sequence length must be in [32, 1024]")
    if not 1 <= args.max_examples <= 64:
        raise ValueError("max examples must be in [1, 64]")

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
        raise PermissionError("benchmark held-out dataset hash differs from its manifest")
    rows = load_jsonl(validation_path)

    steps_completed = 0
    if args.which == "base":
        model, tokenizer, loading_info = Dhir2BNeuroCore.import_pretrained(
            model_id=DEFAULT_MODEL_ID,
            revision=BASE_REVISION,
            dtype=torch.bfloat16,
        )
        backbone = model.backbone
        loading_problems = {
            key: loading_info.get(key, [])
            for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
            if loading_info.get(key)
        }
        if loading_problems:
            raise RuntimeError("base checkpoint loading audit failed: " + json.dumps(loading_problems))
        tokenizer_hash = str(tokenizer.neurocore_manifest["tokenizer_vocab_sha256"])
        model_label = "pinned_unmodified_dhir2b_base"
    else:
        if not args.checkpoint_dir:
            raise ValueError("--checkpoint-dir is required for pilot evaluation")
        checkpoint_dir = Path(args.checkpoint_dir)
        checkpoint_manifest = json.loads((checkpoint_dir / "training_manifest.json").read_text(encoding="utf-8"))
        expected_metadata = {
            key: checkpoint_manifest[key]
            for key in (
                "base_model_id",
                "base_model_revision",
                "architecture_version",
                "dataset_id",
                "train_sha256",
                "validation_sha256",
                "tokenizer_vocab_sha256",
            )
        }
        if expected_metadata["base_model_id"] != DEFAULT_MODEL_ID:
            raise PermissionError("pilot checkpoint base model ID mismatch")
        if expected_metadata["base_model_revision"] != BASE_REVISION:
            raise PermissionError("pilot checkpoint base revision mismatch")
        if expected_metadata["architecture_version"] != ARCHITECTURE_VERSION:
            raise PermissionError("pilot checkpoint architecture mismatch")
        if expected_metadata["dataset_id"] != DATASET_ID:
            raise PermissionError("pilot checkpoint dataset ID mismatch")
        if expected_metadata["validation_sha256"] != validation_sha:
            raise PermissionError("pilot checkpoint held-out data hash mismatch")
        backbone, tokenizer, _state, steps_completed = load_resume_checkpoint(
            checkpoint_dir,
            expected_metadata=expected_metadata,
        )
        tokenizer_hash = str(tokenizer.neurocore_manifest["tokenizer_vocab_sha256"])
        if tokenizer_hash != expected_metadata["tokenizer_vocab_sha256"]:
            raise PermissionError("loaded pilot tokenizer fingerprint differs from checkpoint manifest")
        if steps_completed != 1:
            raise PermissionError(f"expected the authorized one-step pilot checkpoint, got {steps_completed} steps")
        model_label = "neurocore_one_step_gsm8k_pilot"

    if tokenizer_hash != getattr(tokenizer, "neurocore_manifest", {}).get("tokenizer_vocab_sha256"):
        raise RuntimeError("tokenizer fingerprint could not be established")
    # Shuffle the held-out rows with a fixed seed so the bounded sample is
    # reproducible and is not simply the first examples in source-file order.
    sampled_rows = list(rows)
    random.Random(args.sample_seed).shuffle(sampled_rows)
    capture = _LossCapture(backbone)
    metrics = evaluate_loss(
        capture,
        tokenizer,
        sampled_rows,
        max_sequence_length=args.max_sequence_length,
        max_examples=args.max_examples,
    )
    if metrics["examples_evaluated"] < 1 or metrics["loss"] is None:
        raise RuntimeError("no held-out validation examples were evaluated")
    if len(capture.losses) != len(metrics["evaluated_ids"]):
        raise RuntimeError("per-example loss capture does not align with evaluated IDs")
    per_example_losses = [
        {"id": row_id, "loss": loss}
        for row_id, loss in zip(metrics["evaluated_ids"], capture.losses)
    ]
    report = {
        "status": "READ_ONLY_MODEL_EVALUATION_COMPLETED",
        "model_label": model_label,
        "base_model_id": DEFAULT_MODEL_ID,
        "base_model_revision": BASE_REVISION,
        "architecture_version": ARCHITECTURE_VERSION,
        "dataset_id": DATASET_ID,
        "dataset_source_revision": SOURCE_REVISION,
        "validation_sha256": validation_sha,
        "tokenizer_vocab_sha256": tokenizer_hash,
        "pilot_steps_completed": steps_completed,
        "optimizer_steps_this_evaluation": 0,
        "optimizer_created": False,
        "backward_called": False,
        "validation_loss": metrics["loss"],
        "sample_seed": args.sample_seed,
        "per_example_losses": per_example_losses,
        "validation_examples_total": metrics["examples_total"],
        "validation_examples_evaluated": metrics["examples_evaluated"],
        "validation_examples_skipped_overlength": metrics["examples_skipped_overlength"],
        "validation_examples_eligible_not_evaluated_due_budget": metrics["examples_eligible_not_evaluated_due_budget"],
        "validation_max_examples_limit": metrics["max_examples_limit"],
        "evaluated_ids": metrics["evaluated_ids"],
        "skipped_overlength": metrics["skipped_overlength"],
        "training_quality_claim": False,
    }
    write_json(Path(args.output), report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
