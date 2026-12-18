"""Bounded, resumable No-Experts LoRA pilot for owner-approved Expert 16 data.

The canonical Dhīr/NeuroCore base weights remain frozen. This script trains only
a temporary rank-2 LoRA sidecar on q_proj/v_proj in the final two layers.
It refuses any dataset/tokenizer/base revision outside the recorded approval.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import save_file

from cpu_lora_pilot import (
    attach_lora,
    cached_completion_loss,
    evaluate_cached,
    prepare_cached_examples,
)
from dhir2b_neurocore import ARCHITECTURE_VERSION, DEFAULT_MODEL_ID, Dhir2BNeuroCore

BASE_REVISION = "7cbe444cd1e45e25197cfa0f683b2cb575858169"
DATASET_ID = "local/neurocore_synthetic_sft/expert16_self_correction"
DATASET_REVISION = "e1b7824cccdc32004f4cfcd5acf91a2c76acfec9"
TRAIN_RELATIVE = Path("synthetic_sft/expert16_self_correction_train.jsonl")
VALIDATION_RELATIVE = Path("synthetic_sft/expert16_self_correction_validation.jsonl")
APPROVED_TRAIN_SHA256 = "ce148fd31b2850b18f0b398dd55cda12f30a33844b315c98dc8a16847ed23e66"
APPROVED_VALIDATION_SHA256 = "86e4ded58b5f97381843f15fe68cd74765de3f0b5c6a8206d73c5a966867244b"
APPROVED_TOKENIZER_SHA256 = "84dba4df7e54dddadd907939abbee248b181753ae97523a5407b48db7eabf990"
MAX_APPROVED_STEPS = 100
CHECKPOINT_INTERVAL_SECONDS = 280 * 60


def sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha_dir(path: Path) -> str:
    root = Path(path)
    if not root.is_dir():
        raise FileNotFoundError(root)
    files = sorted(item for item in root.rglob("*") if item.is_file())
    if not files:
        raise ValueError("tokenizer directory is empty")
    digest = hashlib.sha256()
    for item in files:
        digest.update(item.relative_to(root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(bytes.fromhex(sha_file(item)))
    return digest.hexdigest()


def load_prompt_response_rows(path: Path, *, expected_count: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        item = json.loads(line)
        prompt, response = item.get("prompt"), item.get("response")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"{path.name}:{line_number}: missing prompt")
        if not isinstance(response, str) or not response.strip():
            raise ValueError(f"{path.name}:{line_number}: missing response")
        # This approved corpus is Hindi-only self-correction content.
        rows.append({
            "id": f"expert16_{len(rows):03d}",
            "language": "hi",
            "task": "self_correction",
            "prompt": prompt,
            "response": response,
        })
    if len(rows) != expected_count:
        raise ValueError(f"{path.name}: expected {expected_count} rows, found {len(rows)}")
    return rows


def validate_approval(
    approval: dict[str, Any],
    *,
    train_sha256: str,
    requested_total_steps: int,
) -> dict[str, Any]:
    if requested_total_steps < 1 or requested_total_steps > MAX_APPROVED_STEPS:
        raise PermissionError("requested total optimizer steps exceed the owner-approved 100-step ceiling")
    dataset_rows = [
        row for row in approval.get("datasets", [])
        if row.get("expert_id") == 16
        and row.get("dataset_id") == DATASET_ID
        and row.get("revision") == DATASET_REVISION
    ]
    if len(dataset_rows) != 1:
        raise PermissionError("exactly one approved Expert 16 dataset/revision record is required")
    record = dataset_rows[0]
    required_true = (
        "approved", "internal_research_allowed",
        "pii_reviewed", "consent_reviewed", "schema_reviewed", "split_reviewed",
    )
    if any(record.get(key) is not True for key in required_true):
        raise PermissionError("Expert 16 human/internal-research approval fields are incomplete")
    if record.get("approval_scope") != "internal_research_only":
        raise PermissionError("only the internal-research approval scope is permitted")
    if record.get("max_approved_steps") != MAX_APPROVED_STEPS:
        raise PermissionError("dataset approval step ceiling does not match the reviewed 100-step limit")
    if record.get("commercial_training_allowed") is not False:
        raise PermissionError("commercial training must remain disabled")
    if record.get("public_redistribution_allowed") is not False:
        raise PermissionError("public redistribution must remain disabled")
    if record.get("train_split") != "models/neurocore_edge/" + TRAIN_RELATIVE.as_posix():
        raise PermissionError("approved training path differs from the exact Expert 16 source")
    if record.get("validation_split") != "models/neurocore_edge/" + VALIDATION_RELATIVE.as_posix():
        raise PermissionError("approved held-out validation path differs from the exact source")

    artifacts = [
        row for row in approval.get("approved_training_artifacts", [])
        if row.get("stage") == "dhir2b_expert"
        and row.get("expert_id") == 16
        and row.get("dataset_id") == DATASET_ID
        and row.get("dataset_revision") == DATASET_REVISION
        and row.get("sha256") == train_sha256
        and row.get("approved") is True
        and row.get("approval_scope") == "internal_research_only"
        and row.get("commercial_training_allowed") is False
        and row.get("public_redistribution_allowed") is False
    ]
    if len(artifacts) != 1:
        raise PermissionError("exact training-corpus SHA-256 is not approved for this run")
    if not all(artifacts[0].get(key) for key in ("approval_id", "reviewer", "reviewed_at")):
        raise PermissionError("training corpus approval record is missing ID/reviewer/date")

    tokenizer_records = [
        row for row in approval.get("approved_tokenizers", [])
        if row.get("sha256") == APPROVED_TOKENIZER_SHA256
        and row.get("approved") is True
        and row.get("approval_scope") == "internal_research_only"
        and row.get("commercial_training_allowed") is False
        and row.get("public_redistribution_allowed") is False
    ]
    if len(tokenizer_records) != 1:
        raise PermissionError("exact Dhīr tokenizer SHA-256 is not approved for internal research")
    if not all(tokenizer_records[0].get(key) for key in ("approval_id", "reviewer", "reviewed_at")):
        raise PermissionError("tokenizer approval record is missing ID/reviewer/date")
    return record


def adapter_state(backbone: torch.nn.Module) -> dict[str, torch.Tensor]:
    state = {
        name: parameter.detach().cpu().contiguous().clone()
        for name, parameter in backbone.named_parameters()
        if parameter.requires_grad
    }
    if not state or not all(".lora_" in name for name in state):
        raise RuntimeError("trainable state must contain LoRA parameters only")
    return state


def atomic_save_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    os.close(fd)
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def restore_checkpoint(
    checkpoint_path: Path,
    *,
    backbone: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    expected: dict[str, Any],
) -> int:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    for key, expected_value in expected.items():
        if checkpoint.get(key) != expected_value:
            raise ValueError("resume checkpoint provenance/config mismatch: " + key)
    parameters = dict(backbone.named_parameters())
    state = checkpoint.get("adapter_state_dict", {})
    if not state or set(state) != {name for name, p in parameters.items() if p.requires_grad}:
        raise ValueError("resume checkpoint LoRA parameter keys do not match")
    with torch.no_grad():
        for name, value in state.items():
            parameters[name].copy_(value.to(dtype=parameters[name].dtype, device=parameters[name].device))
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    torch.set_rng_state(checkpoint["torch_rng_state"].cpu())
    completed = int(checkpoint["steps_completed"])
    if completed < 0 or completed > MAX_APPROVED_STEPS:
        raise ValueError("resume checkpoint step count is outside the approved ceiling")
    if checkpoint.get("data_cursor") != completed:
        raise ValueError("resume checkpoint data cursor is invalid")
    return completed


def write_training_checkpoint(
    path: Path,
    *,
    backbone: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    completed_steps: int,
    train_sha256: str,
    validation_sha256: str,
    tokenizer_sha256: str,
    learning_rate: float,
    seed: int,
) -> None:
    payload = {
        "schema_version": 1,
        "status": "INTERNAL_RESEARCH_LORA_CHECKPOINT_UNVALIDATED",
        "architecture_version": ARCHITECTURE_VERSION,
        "base_model_id": DEFAULT_MODEL_ID,
        "base_revision": BASE_REVISION,
        "dataset_id": DATASET_ID,
        "dataset_revision": DATASET_REVISION,
        "train_sha256": train_sha256,
        "validation_sha256": validation_sha256,
        "tokenizer_sha256": tokenizer_sha256,
        "optimizer": "AdamW",
        "learning_rate": learning_rate,
        "lora_rank": 2,
        "target_layers": ["last_two_decoder_layers.q_proj", "last_two_decoder_layers.v_proj"],
        "completed_steps": completed_steps,
        "steps_completed": completed_steps,
        "data_cursor": completed_steps,
        "total_steps_authorized": MAX_APPROVED_STEPS,
        "seed": seed,
        "adapter_state_dict": adapter_state(backbone),
        "optimizer_state_dict": optimizer.state_dict(),
        "torch_rng_state": torch.get_rng_state(),
        "base_weights_trainable": False,
        "base_weights_modified": False,
        "commercial_training_allowed": False,
        "public_redistribution_allowed": False,
    }
    atomic_save_checkpoint(path, payload)


def run_training(
    *,
    data_root: Path,
    approval_path: Path,
    output_dir: Path,
    total_steps: int = MAX_APPROVED_STEPS,
    threads: int = 2,
    learning_rate: float = 2e-4,
    seed: int = 42,
    resume_from: Path | None = None,
    max_walltime_minutes: int = 330,
) -> dict[str, Any]:
    if not 1 <= threads <= 4:
        raise ValueError("threads must be between 1 and 4 on this CPU pilot")
    if not 1e-5 <= learning_rate <= 1e-3:
        raise ValueError("learning rate is outside the bounded pilot range")
    if not 1 <= max_walltime_minutes <= 330:
        raise ValueError("wall-time limit must be between 1 and 330 minutes")
    train_path = data_root / TRAIN_RELATIVE.name
    validation_path = data_root / VALIDATION_RELATIVE.name
    train_sha = sha_file(train_path)
    validation_sha = sha_file(validation_path)
    if train_sha != APPROVED_TRAIN_SHA256:
        raise PermissionError("training file SHA-256 differs from the owner-approved corpus")
    if validation_sha != APPROVED_VALIDATION_SHA256:
        raise PermissionError("held-out validation file SHA-256 differs from the reviewed corpus")
    approval = json.loads(approval_path.read_text(encoding="utf-8"))
    validate_approval(approval, train_sha256=train_sha, requested_total_steps=total_steps)
    train_rows = load_prompt_response_rows(train_path, expected_count=20)
    validation_rows = load_prompt_response_rows(validation_path, expected_count=4)

    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    model, tokenizer, loading = Dhir2BNeuroCore.import_pretrained(
        model_id=DEFAULT_MODEL_ID, revision=BASE_REVISION, dtype=torch.bfloat16
    )
    if model.num_decoder_layers != 28 or model.vocab_size != 131072:
        raise RuntimeError("loaded base model does not match the pinned Dhīr-2B architecture")
    if any(loading.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise RuntimeError("pinned Dhīr base-model tensor loading audit failed")
    if model.base_revision != BASE_REVISION:
        raise RuntimeError("loaded model revision differs from the approved immutable Dhīr revision")

    # Reproduce the exact saved-tokenizer directory fingerprint used by the approval record.
    fingerprint_dir = output_dir / "_tokenizer_fingerprint"
    if fingerprint_dir.exists():
        import shutil
        shutil.rmtree(fingerprint_dir)
    tokenizer.save_pretrained(str(fingerprint_dir))
    tokenizer_sha = sha_dir(fingerprint_dir)
    if tokenizer_sha != APPROVED_TOKENIZER_SHA256:
        raise PermissionError("loaded Dhīr tokenizer directory SHA-256 is not the approved fingerprint")
    import shutil
    shutil.rmtree(fingerprint_dir)

    backbone = model.backbone
    backbone.config.use_cache = False
    targets = attach_lora(backbone, rank=2, last_layers=2)
    trainable = [parameter for parameter in backbone.parameters() if parameter.requires_grad]
    if not trainable or not all(parameter.dtype == torch.float32 for parameter in trainable):
        raise RuntimeError("only FP32 LoRA parameters may be trainable")
    if any(parameter.requires_grad for name, parameter in backbone.named_parameters() if ".lora_" not in name):
        raise RuntimeError("a base-model parameter was unexpectedly made trainable")
    prefix_layers = model.num_decoder_layers - 2
    backbone.eval()  # Keep frozen base modules deterministic; LoRA parameters still receive gradients.

    train_cache = prepare_cached_examples(backbone, tokenizer, train_rows, prefix_layers=prefix_layers)
    validation_cache = prepare_cached_examples(backbone, tokenizer, validation_rows, prefix_layers=prefix_layers)
    initial_validation_loss = evaluate_cached(backbone, validation_cache, prefix_layers=prefix_layers)
    optimizer = torch.optim.AdamW(trainable, lr=learning_rate, weight_decay=0.0)

    expected_checkpoint = {
        "schema_version": 1,
        "status": "INTERNAL_RESEARCH_LORA_CHECKPOINT_UNVALIDATED",
        "architecture_version": ARCHITECTURE_VERSION,
        "base_model_id": DEFAULT_MODEL_ID,
        "base_revision": BASE_REVISION,
        "dataset_id": DATASET_ID,
        "dataset_revision": DATASET_REVISION,
        "train_sha256": train_sha,
        "validation_sha256": validation_sha,
        "tokenizer_sha256": tokenizer_sha,
        "learning_rate": learning_rate,
        "lora_rank": 2,
        "target_layers": ["last_two_decoder_layers.q_proj", "last_two_decoder_layers.v_proj"],
        "total_steps_authorized": MAX_APPROVED_STEPS,
        "seed": seed,
        "base_weights_trainable": False,
        "base_weights_modified": False,
        "commercial_training_allowed": False,
        "public_redistribution_allowed": False,
    }
    start_step = 0
    if resume_from is not None:
        start_step = restore_checkpoint(
            resume_from, backbone=backbone, optimizer=optimizer, expected=expected_checkpoint
        )
    if start_step > total_steps:
        raise ValueError("resume checkpoint is already beyond the requested total step count")

    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "neurocore_self_correction_checkpoint.pt"
    step_losses: list[float] = []
    started = time.monotonic()
    last_checkpoint = started
    deadline = started + max_walltime_minutes * 60
    status = "COMPLETED_INTERNAL_RESEARCH_PILOT"
    completed = start_step
    while completed < total_steps:
        if time.monotonic() >= deadline:
            status = "PAUSED_WALLTIME_CHECKPOINTED"
            break
        row_index = completed % len(train_cache)
        optimizer.zero_grad(set_to_none=True)
        loss = cached_completion_loss(backbone, train_cache[row_index], prefix_layers=prefix_layers)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss at optimizer step {completed + 1}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
        optimizer.step()
        completed += 1
        step_losses.append(float(loss.detach().float().item()))

        # Save after every optimizer step. This is strictly more frequent than
        # the requested 280-minute maximum checkpoint interval.
        write_training_checkpoint(
            checkpoint_path,
            backbone=backbone,
            optimizer=optimizer,
            completed_steps=completed,
            train_sha256=train_sha,
            validation_sha256=validation_sha,
            tokenizer_sha256=tokenizer_sha,
            learning_rate=learning_rate,
            seed=seed,
        )
        now = time.monotonic()
        if now - last_checkpoint >= CHECKPOINT_INTERVAL_SECONDS:
            last_checkpoint = now
        if completed == 1 or completed % 10 == 0 or completed == total_steps:
            print(json.dumps({
                "step": completed,
                "total_steps": total_steps,
                "loss": step_losses[-1],
                "checkpoint": str(checkpoint_path),
                "checkpoint_cadence": "every_optimizer_step",
                "requested_interval_minutes": 280,
            }), flush=True)

    final_validation_loss = evaluate_cached(backbone, validation_cache, prefix_layers=prefix_layers)
    state = adapter_state(backbone)
    adapter_path = output_dir / "neurocore_self_correction_lora.safetensors"
    save_file(state, str(adapter_path))
    if not checkpoint_path.is_file():
        write_training_checkpoint(
            checkpoint_path,
            backbone=backbone,
            optimizer=optimizer,
            completed_steps=completed,
            train_sha256=train_sha,
            validation_sha256=validation_sha,
            tokenizer_sha256=tokenizer_sha,
            learning_rate=learning_rate,
            seed=seed,
        )
    report = {
        "status": status,
        "architecture_version": ARCHITECTURE_VERSION,
        "base_model_id": DEFAULT_MODEL_ID,
        "base_revision": BASE_REVISION,
        "dataset_id": DATASET_ID,
        "dataset_revision": DATASET_REVISION,
        "domain": "self_correction",
        "device": "cpu",
        "dtype": "BF16 frozen base + FP32 LoRA",
        "train_rows": len(train_rows),
        "held_out_validation_rows": len(validation_rows),
        "optimizer_steps_completed": completed,
        "optimizer_steps_authorized_max": MAX_APPROVED_STEPS,
        "initial_validation_loss": initial_validation_loss,
        "final_validation_loss": final_validation_loss,
        "validation_loss_delta": final_validation_loss - initial_validation_loss,
        "training_loss_last_step": step_losses[-1] if step_losses else None,
        "checkpoint_cadence": "after_every_optimizer_step",
        "requested_max_checkpoint_interval_minutes": 280,
        "lora_rank": 2,
        "target_modules": targets,
        "trainable_parameters": sum(parameter.numel() for parameter in trainable),
        "base_weights_trainable": False,
        "base_weights_modified": False,
        "adapter_merged": False,
        "canonical_neurocore_checkpoint_modified": False,
        "tokenizer_vocab_modified": False,
        "commercial_training_allowed": False,
        "public_redistribution_allowed": False,
        "adapter_file": adapter_path.name,
        "adapter_sha256": sha_file(adapter_path),
        "checkpoint_file": checkpoint_path.name,
        "checkpoint_sha256": sha_file(checkpoint_path),
        "validation_used_for_optimizer_updates": False,
        "interpretation": (
            "A bounded internal-research adapter pilot only. A lower validation loss "
            "does not establish general reasoning improvement; use blind human evaluation."
        ),
    }
    (output_dir / "training_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path(__file__).parent / "synthetic_sft")
    parser.add_argument("--approval", type=Path, default=Path(__file__).parent / "dataset_approval.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--total-steps", type=int, default=MAX_APPROVED_STEPS)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume-from", type=Path)
    parser.add_argument("--max-walltime-minutes", type=int, default=330)
    args = parser.parse_args()
    report = run_training(
        data_root=args.data_root,
        approval_path=args.approval,
        output_dir=args.output_dir,
        total_steps=args.total_steps,
        threads=args.threads,
        learning_rate=args.learning_rate,
        seed=args.seed,
        resume_from=args.resume_from,
        max_walltime_minutes=args.max_walltime_minutes,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
