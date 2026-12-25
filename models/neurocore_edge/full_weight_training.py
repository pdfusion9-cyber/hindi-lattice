"""Fail-closed full-dense Dhīr/NeuroCore training.

This trainer updates the existing Dhīr-2B backbone parameters directly.
It does not create Experts, routers, LoRA, or adapter sidecars. Training is
blocked until an exact full-base-weight dataset approval is independently
recorded in full_weight_training_approval.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any, Mapping

import torch
from transformers import Adafactor

from dhir2b_neurocore import (
    ARCHITECTURE_VERSION,
    DEFAULT_MODEL_ID,
    Dhir2BNeuroCore,
    config_facts,
)
from neurocore_tokenizer import NeuroCoreTokenizer
from primitive_arithmetic import ChatTokenizationCache

# Process-local immutable token-ID cache; never caches trainable tensors.
_TRAINING_CHAT_TOKEN_CACHE = ChatTokenizationCache(
    max_entries=4096,
    max_cached_token_ids=250_000,
)

BASE_REVISION = "7cbe444cd1e45e25197cfa0f683b2cb575858169"
DATASET_ID = "openai_gsm8k_mit_full_weight_v1"
TRAIN_PATH = Path("gsm8k_openai_mit/train.jsonl")
VALIDATION_PATH = Path("gsm8k_openai_mit/validation.jsonl")
APPROVAL_PATH = Path("full_weight_training_approval.json")
FORBIDDEN_PARAMETER_TERMS = ("lora", "adapter", "expert", "router")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    # JSONL records are delimited by LF only. str.splitlines() also splits
    # valid Unicode separators (for example U+2028/U+2029) inside JSON strings.
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8").split("\n"), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        row_id = row.get("id")
        prompt, response = row.get("prompt"), row.get("response")
        if not isinstance(row_id, str) or not row_id.strip() or row_id in seen:
            raise ValueError(f"{path}:{line_number}: missing or duplicate row id")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"{path}:{line_number}: prompt must be non-empty")
        if not isinstance(response, str) or not response.strip():
            raise ValueError(f"{path}:{line_number}: response must be non-empty")
        seen.add(row_id)
        rows.append(row)
    if not rows:
        raise ValueError(f"{path}: no non-empty rows")
    return rows


def validate_full_weight_authorization(
    approval: Mapping[str, Any],
    *,
    train_sha256: str,
    validation_sha256: str,
    tokenizer_vocab_sha256: str,
    requested_steps: int,
    model_id: str = DEFAULT_MODEL_ID,
    model_revision: str = BASE_REVISION,
) -> dict[str, Any]:
    """Validate owner-authorized bounded continuation or independently reviewed training."""
    if approval.get("approved") is not True:
        raise PermissionError("full-weight training approval is not approved")
    scope = approval.get("approval_scope")
    pilot_scope = "internal_research_full_base_weight_one_step_pilot"
    owner_scope = "internal_research_full_base_weight_owner_authorized_continuation"
    independent_scope = "internal_research_full_base_weight"
    is_pilot = scope == pilot_scope
    is_owner_continuation = scope == owner_scope
    is_runtime_scoped = is_pilot or is_owner_continuation
    if scope not in (pilot_scope, owner_scope, independent_scope):
        raise PermissionError("approval scope must explicitly authorize full-base-weight training")
    if approval.get("dataset_id") != DATASET_ID:
        raise PermissionError("dataset ID does not match the pinned candidate")
    if approval.get("base_model_id") != model_id or approval.get("base_model_revision") != model_revision:
        raise PermissionError("approval does not match the immutable Dhīr base checkpoint")
    if approval.get("architecture_version") != ARCHITECTURE_VERSION:
        raise PermissionError("approval architecture version mismatch")

    hashes = approval.get("content_hashes") or {}
    observed_hashes = {
        "train_sha256": train_sha256,
        "validation_sha256": validation_sha256,
        "tokenizer_vocab_sha256": tokenizer_vocab_sha256,
    }
    for key, observed in observed_hashes.items():
        declared = hashes.get(key)
        if not observed:
            raise PermissionError(f"runtime content hash is missing: {key}")
        if declared != observed and not (is_runtime_scoped and declared == "runtime_manifest_required"):
            raise PermissionError(f"full-weight approval hash mismatch: {key}")

    if approval.get("validation_held_out") is not True:
        raise PermissionError("validation split must be explicitly certified as held out")
    if approval.get("internal_training_allowed") is not True:
        raise PermissionError("internal full-weight training is not authorized")
    if approval.get("commercial_training_allowed") is not False:
        raise PermissionError("commercial training must remain explicitly disabled")
    if approval.get("public_redistribution_allowed") is not False:
        raise PermissionError("public redistribution must remain explicitly disabled")

    reviewers = approval.get("independent_reviewers")
    reviewer_count = 0
    if is_runtime_scoped:
        source = approval.get("dataset_source") or {}
        if (
            source.get("repository") != "openai/grade-school-math"
            or source.get("revision") != "3101c7d5072418e28b9008a6636bde82a006892c"
            or source.get("license") != "MIT"
            or source.get("attribution_required") is not True
        ):
            raise PermissionError("GSM8K runtime scope source, revision, license, or attribution mismatch")
        if reviewers != []:
            raise PermissionError("runtime-scoped approval must not invent independent human reviewers")
        checks = approval.get("automated_checks") or {}
        required_checks = (
            "pinned_source_revision",
            "permissive_license_source_file_checked_at_import",
            "train_test_split_separated",
            "question_deduplication",
            "calculator_annotation_arithmetic_validation",
            "normalized_question_cross_split_leakage_check",
            "sha256_manifest",
        )
        if any(checks.get(name) is not True for name in required_checks):
            raise PermissionError("GSM8K runtime-scope automated provenance checks are incomplete")
        if is_owner_continuation:
            owner_record = approval.get("owner_authorization") or {}
            if owner_record.get("basis") != "explicit_project_owner_instruction_in_conversation":
                raise PermissionError("owner continuation requires an explicit project-owner authorization record")
            if owner_record.get("independent_review_claimed") is not False:
                raise PermissionError("owner continuation must not claim independent human review")
            if approval.get("supersedes_approval_id") != "neurocore-gsm8k-mit-internal-pilot-20261220":
                raise PermissionError("owner continuation must explicitly supersede the one-step pilot approval")
    else:
        if not isinstance(reviewers, list) or len(reviewers) < 2:
            raise PermissionError("two independent human reviewers are required")
        reviewer_ids = []
        for reviewer in reviewers:
            reviewer_id = str(reviewer.get("reviewer_id", "")).strip()
            if not reviewer_id:
                raise PermissionError("each reviewer needs a recorded reviewer_id")
            reviewer_ids.append(reviewer_id.casefold())
            required = (
                "all_train_rows_reviewed",
                "all_validation_rows_reviewed",
                "answer_accuracy_reviewed",
                "rights_and_license_reviewed",
                "pii_and_consent_reviewed",
                "split_leakage_reviewed",
            )
            if any(reviewer.get(field) is not True for field in required):
                raise PermissionError("each reviewer must certify every required review category")
            if not reviewer.get("reviewed_at"):
                raise PermissionError("each reviewer must supply a review date")
        if len(set(reviewer_ids)) != len(reviewer_ids):
            raise PermissionError("reviewer identities must be distinct")
        reviewer_count = len(reviewers)

    maximum = approval.get("maximum_optimizer_steps")
    if isinstance(maximum, bool) or not isinstance(maximum, int) or maximum < 1:
        raise PermissionError("approval must specify a positive maximum_optimizer_steps")
    if is_pilot and maximum != 1:
        raise PermissionError("GSM8K pilot approval authorizes exactly one optimizer step")
    if is_owner_continuation and maximum != 2:
        raise PermissionError("owner continuation authorizes exactly two total optimizer steps")
    if isinstance(requested_steps, bool) or not isinstance(requested_steps, int) or requested_steps < 1:
        raise ValueError("requested_steps must be a positive integer")
    if requested_steps > maximum:
        raise PermissionError("requested optimizer steps exceed the approved ceiling")
    approval_id = str(approval.get("approval_id", "")).strip()
    if not approval_id:
        raise PermissionError("an immutable approval_id is required")
    return {
        "approval_id": approval_id,
        "approved_maximum_optimizer_steps": maximum,
        "requested_optimizer_steps": requested_steps,
        "reviewer_count": reviewer_count,
        "approval_scope": scope,
        "content_hashes": observed_hashes,
    }


def validate_resume_approval_transition(previous_approval_id: str | None, approval: Mapping[str, Any]) -> None:
    """Permit resuming a checkpoint only under the same or explicitly superseding approval."""
    current = str(approval.get("approval_id", "")).strip()
    previous = str(previous_approval_id or "").strip()
    if not current or not previous:
        raise PermissionError("resume checkpoint and current approval must both carry approval IDs")
    if previous == current:
        return
    if (
        approval.get("approval_scope") == "internal_research_full_base_weight_owner_authorized_continuation"
        and approval.get("supersedes_approval_id") == previous
    ):
        return
    raise PermissionError("resume approval does not explicitly authorize continuation from the source checkpoint")
def enable_full_dense_training(backbone: torch.nn.Module) -> dict[str, int]:
    """Unfreeze every existing dense parameter and reject adapter/expert paths."""
    named = list(backbone.named_parameters())
    if not named:
        raise ValueError("backbone has no parameters")
    forbidden = [
        name for name, _ in named
        if any(term in name.casefold() for term in FORBIDDEN_PARAMETER_TERMS)
    ]
    if forbidden:
        raise RuntimeError("adapter/Expert/router parameter names are forbidden: " + ", ".join(forbidden[:8]))
    for _, parameter in named:
        parameter.requires_grad_(True)
    frozen = [name for name, parameter in named if not parameter.requires_grad]
    if frozen:
        raise RuntimeError("some backbone parameters remain frozen: " + ", ".join(frozen[:8]))
    total = sum(parameter.numel() for _, parameter in named)
    trainable = sum(parameter.numel() for _, parameter in named if parameter.requires_grad)
    if trainable != total:
        raise RuntimeError("full dense training invariant failed: trainable != total")
    return {"total_parameters": total, "trainable_parameters": trainable}


def enable_gradient_checkpointing(backbone: torch.nn.Module) -> None:
    """Enable per-decoder-layer activation recomputation for the Dhīr vendor model."""
    core = getattr(backbone, "model", None)
    if core is None or not hasattr(core, "layers") or not hasattr(core, "gradient_checkpointing"):
        raise TypeError("loaded backbone is not the reviewed Dhīr decoder implementation")
    core.gradient_checkpointing = True
    config = getattr(backbone, "config", None) or getattr(core, "config", None)
    if config is None or not hasattr(config, "use_cache"):
        raise TypeError("Dhīr backbone/core config must expose use_cache")
    config.use_cache = False
    if hasattr(core, "config") and hasattr(core.config, "use_cache"):
        core.config.use_cache = False


def _as_input_ids(value: Any) -> torch.Tensor:
    if isinstance(value, Mapping):
        value = value["input_ids"]
    tensor = value if torch.is_tensor(value) else torch.tensor(value, dtype=torch.long)
    if tensor.ndim == 1:
        tensor = tensor.unsqueeze(0)
    if tensor.ndim != 2 or tensor.shape[0] != 1:
        raise ValueError("training examples must encode to exactly one input sequence")
    return tensor.to(dtype=torch.long)


class SequenceLengthError(ValueError):
    """An example exceeds the configured token budget; no truncation is performed."""

    def __init__(self, sequence_length: int, max_sequence_length: int):
        self.sequence_length = int(sequence_length)
        self.max_sequence_length = int(max_sequence_length)
        super().__init__(
            f"example has {self.sequence_length} tokens, exceeding the "
            f"{self.max_sequence_length}-token limit; no truncation was applied"
        )


def encode_prompt_response(
    tokenizer: NeuroCoreTokenizer,
    prompt: str,
    response: str,
    *,
    max_sequence_length: int,
) -> dict[str, torch.Tensor]:
    """Encode user+assistant chat and mask user/header tokens from the loss."""
    raw = getattr(tokenizer, "_tokenizer", None)
    if raw is None or not getattr(raw, "chat_template", None):
        raise ValueError("full-weight SFT requires the pinned Dhīr chat template")
    prefix_ids_list, input_ids_list = _TRAINING_CHAT_TOKEN_CACHE.get_or_encode(
        raw, prompt, response, max_sequence_length=max_sequence_length,
    )
    prefix_ids = torch.tensor([prefix_ids_list], dtype=torch.long)
    input_ids = torch.tensor([input_ids_list], dtype=torch.long)
    prefix_length = int(prefix_ids.shape[1])
    if input_ids.shape[1] > max_sequence_length:
        raise SequenceLengthError(int(input_ids.shape[1]), max_sequence_length)
    if input_ids.shape[1] <= prefix_length:
        raise ValueError("training example has no assistant completion tokens")
    if not torch.equal(input_ids[:, :prefix_length], prefix_ids):
        raise ValueError("Dhīr chat template prefix is not stable; refuse unsafe label masking")
    labels = input_ids.clone()
    labels[:, :prefix_length] = -100
    if not bool((labels != -100).any()):
        raise ValueError("training example contains no supervised assistant tokens")
    return {
        "input_ids": input_ids,
        "attention_mask": torch.ones_like(input_ids),
        "labels": labels,
    }


def next_fitting_training_batch(
    rows: list[dict[str, Any]],
    tokenizer: NeuroCoreTokenizer,
    *,
    start_index: int,
    max_sequence_length: int,
) -> tuple[dict[str, Any], dict[str, torch.Tensor], int, list[dict[str, Any]]]:
    """Select the next complete training example; overlength rows are reported, never truncated."""
    if not rows:
        raise ValueError("training rows are empty")
    if not 0 <= start_index < len(rows):
        raise ValueError("training cursor outside row set")
    skipped: list[dict[str, Any]] = []
    for offset in range(len(rows)):
        index = (start_index + offset) % len(rows)
        row = rows[index]
        try:
            batch = encode_prompt_response(
                tokenizer, row["prompt"], row["response"],
                max_sequence_length=max_sequence_length,
            )
        except SequenceLengthError as exc:
            skipped.append({
                "id": str(row.get("id", "")),
                "sequence_length": exc.sequence_length,
                "max_sequence_length": exc.max_sequence_length,
            })
            continue
        return row, batch, (index + 1) % len(rows), skipped
    raise RuntimeError(
        f"no complete training example fits the {max_sequence_length}-token limit; "
        f"{len(skipped)} rows were skipped without truncation"
    )


def training_step(
    backbone: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    batch: Mapping[str, torch.Tensor],
    *,
    max_grad_norm: float = 1.0,
) -> float:
    backbone.train()
    optimizer.zero_grad(set_to_none=True)
    output = backbone(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        labels=batch["labels"],
        use_cache=False,
    )
    loss = output.loss
    if loss is None or not bool(torch.isfinite(loss)):
        raise FloatingPointError("full-weight training produced a missing or non-finite loss")
    loss.backward()
    trainable = [parameter for parameter in backbone.parameters() if parameter.requires_grad]
    if not trainable or any(parameter.grad is None for parameter in trainable):
        raise RuntimeError("not every dense parameter received a gradient; refusing partial update")
    torch.nn.utils.clip_grad_norm_(trainable, max_grad_norm)
    optimizer.step()
    return float(loss.detach().cpu().item())


def evaluate_loss(
    backbone: torch.nn.Module,
    tokenizer: NeuroCoreTokenizer,
    rows: list[dict[str, Any]],
    *,
    max_sequence_length: int,
    max_examples: int = 8,
) -> dict[str, Any]:
    """Evaluate a bounded held-out sample and explicitly account for long rows.

    All rows are tokenized for length accounting; at most max_examples fitting
    rows are forwarded through the full model. Nothing is silently truncated.
    """
    if not rows:
        raise ValueError("held-out validation set is empty")
    if max_examples < 1:
        raise ValueError("max_examples must be at least one")
    backbone.eval()
    selected_batches: list[tuple[str, dict[str, torch.Tensor]]] = []
    skipped_overlength: list[dict[str, Any]] = []
    eligible_count = 0
    for row in rows:
        try:
            batch = encode_prompt_response(
                tokenizer, row["prompt"], row["response"],
                max_sequence_length=max_sequence_length,
            )
        except SequenceLengthError as exc:
            skipped_overlength.append({
                "id": str(row.get("id", "")),
                "sequence_length": exc.sequence_length,
                "max_sequence_length": exc.max_sequence_length,
            })
            continue
        eligible_count += 1
        if len(selected_batches) < max_examples:
            selected_batches.append((str(row.get("id", "")), batch))

    losses: list[float] = []
    evaluated_ids: list[str] = []
    with torch.inference_mode():
        for row_id, batch in selected_batches:
            output = backbone(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                labels=batch["labels"],
                use_cache=False,
            )
            if output.loss is None or not bool(torch.isfinite(output.loss)):
                raise FloatingPointError("held-out evaluation produced a non-finite loss")
            losses.append(float(output.loss.cpu().item()))
            evaluated_ids.append(row_id)

    return {
        "loss": (sum(losses) / len(losses)) if losses else None,
        "examples_total": len(rows),
        "examples_evaluated": len(losses),
        "examples_skipped_overlength": len(skipped_overlength),
        "examples_eligible_not_evaluated_due_budget": max(0, eligible_count - len(losses)),
        "max_examples_limit": max_examples,
        "evaluated_ids": evaluated_ids,
        "skipped_overlength": skipped_overlength,
    }


def save_full_weight_checkpoint(
    backbone: torch.nn.Module,
    tokenizer: NeuroCoreTokenizer,
    optimizer: torch.optim.Optimizer,
    output_dir: Path,
    *,
    steps_completed: int,
    metadata: Mapping[str, Any],
) -> Path:
    """Atomically save full dense weights, tokenizer, optimizer, and resume metadata."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / "full_weight_checkpoint"
    staging = output_dir / ".full_weight_checkpoint.staging"
    backup = output_dir / ".full_weight_checkpoint.previous"
    for stale in (staging, backup):
        if stale.exists():
            shutil.rmtree(stale)
    staging.mkdir(parents=True)
    try:
        backbone.save_pretrained(
            str(staging / "backbone"),
            safe_serialization=True,
            max_shard_size="1GB",
        )
        tokenizer.save_pretrained(str(staging / "tokenizer"))
        torch.save(
            {
                "optimizer_state_dict": optimizer.state_dict(),
                "steps_completed": int(steps_completed),
                "torch_rng_state": torch.get_rng_state(),
                "metadata": dict(metadata),
            },
            staging / "optimizer_state.pt",
        )
        manifest = {
            "schema_version": 1,
            "checkpoint_kind": "full_dense_dhir_neurocore",
            "base_weights_updated": True,
            "experts": False,
            "lora": False,
            "adapters": False,
            "steps_completed": int(steps_completed),
            **dict(metadata),
        }
        (staging / "training_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        if target.exists():
            target.rename(backup)
        staging.rename(target)
        if backup.exists():
            shutil.rmtree(backup)
    except Exception:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
        if backup.exists() and not target.exists():
            backup.rename(target)
        raise
    return target


def load_resume_checkpoint(
    checkpoint_dir: Path,
    *,
    expected_metadata: Mapping[str, Any],
) -> tuple[torch.nn.Module, NeuroCoreTokenizer, dict[str, Any], int]:
    """Load a complete dense model/tokenizer/optimizer checkpoint for continuation."""
    from dhir_vendor.modeling_dhir import DhirForCausalLM

    root = Path(checkpoint_dir)
    manifest = json.loads((root / "training_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("checkpoint_kind") != "full_dense_dhir_neurocore":
        raise ValueError("resume checkpoint is not a full dense Dhīr/NeuroCore checkpoint")
    if any(manifest.get(key) is not False for key in ("experts", "lora", "adapters")):
        raise ValueError("resume checkpoint contains a forbidden Expert/adapter state")
    if manifest.get("base_weights_updated") is not True:
        raise ValueError("resume checkpoint does not attest full base-weight updates")
    for key, value in expected_metadata.items():
        if manifest.get(key) != value:
            raise ValueError("resume checkpoint manifest mismatch: " + key)

    backbone, loading = DhirForCausalLM.from_pretrained(
        str(root / "backbone"),
        torch_dtype=torch.bfloat16,
        local_files_only=True,
        output_loading_info=True,
    )
    problems = {
        key: loading.get(key, [])
        for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
        if loading.get(key)
    }
    if problems:
        raise RuntimeError("resume checkpoint tensor loading audit failed: " + json.dumps(problems))

    tokenizer = NeuroCoreTokenizer.from_pretrained(
        root / "tokenizer",
        base_model_id=str(expected_metadata["base_model_id"]),
        base_revision=str(expected_metadata["base_model_revision"]),
        expected_vocab_size=131072,
    )
    state = torch.load(root / "optimizer_state.pt", map_location="cpu", weights_only=True)
    state_metadata = state.get("metadata", {})
    for key, value in expected_metadata.items():
        if state_metadata.get(key) != value:
            raise ValueError("optimizer-state metadata mismatch: " + key)
    if state_metadata != {key: manifest.get(key) for key in state_metadata}:
        raise ValueError("optimizer state metadata differs from the training manifest")
    steps = int(state.get("steps_completed", -1))
    if steps < 0 or steps != int(manifest.get("steps_completed", -2)):
        raise ValueError("resume checkpoint step count is missing or inconsistent")
    if not isinstance(state.get("optimizer_state_dict"), dict):
        raise ValueError("resume checkpoint is missing optimizer_state_dict")
    if not torch.is_tensor(state.get("torch_rng_state")):
        raise ValueError("resume checkpoint is missing torch RNG state")
    return backbone, tokenizer, state, steps


def restore_optimizer_state(
    optimizer: torch.optim.Optimizer,
    checkpoint_state: Mapping[str, Any],
    *,
    expected_metadata: Mapping[str, Any],
) -> int:
    """Restore optimizer slots and CPU RNG after the dense model is trainable."""
    state_metadata = checkpoint_state.get("metadata", {})
    for key, value in expected_metadata.items():
        if state_metadata.get(key) != value:
            raise ValueError("optimizer resume metadata mismatch: " + key)
    optimizer_state = checkpoint_state.get("optimizer_state_dict")
    if not isinstance(optimizer_state, dict):
        raise ValueError("resume checkpoint is missing optimizer_state_dict")
    optimizer.load_state_dict(optimizer_state)
    rng_state = checkpoint_state.get("torch_rng_state")
    if not torch.is_tensor(rng_state):
        raise ValueError("resume checkpoint is missing torch RNG state")
    torch.set_rng_state(rng_state.cpu())
    return int(checkpoint_state["steps_completed"])
def run_synthetic_optimizer_smoke(
    backbone: torch.nn.Module,
    *,
    input_ids: torch.Tensor,
    learning_rate: float = 1e-3,
    max_grad_norm: float = 1.0,
) -> dict[str, Any]:
    """Run one disposable synthetic Adafactor update; never save the model or optimizer."""
    if not 1e-7 <= learning_rate <= 1e-3:
        raise ValueError("synthetic optimizer-smoke learning rate is outside the bounded range")
    if input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.shape[1] < 2:
        raise ValueError("synthetic optimizer smoke requires one sequence of at least two tokens")
    named = list(backbone.named_parameters())
    trainable = [parameter for _, parameter in named if parameter.requires_grad]
    if not trainable or len(trainable) != len(named):
        raise RuntimeError("synthetic optimizer smoke requires every dense parameter to be trainable")
    backbone.train()
    backbone.zero_grad(set_to_none=True)
    labels = input_ids.clone()
    labels[:, 0] = -100
    output = backbone(
        input_ids=input_ids,
        attention_mask=torch.ones_like(input_ids),
        labels=labels,
        use_cache=False,
    )
    if output.loss is None or not bool(torch.isfinite(output.loss)):
        raise FloatingPointError("synthetic optimizer smoke produced a non-finite loss")
    output.loss.backward()
    missing = [name for name, parameter in named if parameter.requires_grad and parameter.grad is None]
    if missing:
        raise RuntimeError("optimizer smoke has missing gradients: " + ", ".join(missing[:12]))

    probe = None
    probe_index = None
    for name, parameter in named:
        gradient = parameter.grad
        if gradient is None or gradient.numel() == 0:
            continue
        flat_gradient = gradient.detach().reshape(-1)
        index = int(torch.argmax(flat_gradient.abs()).item())
        if float(flat_gradient[index].abs().item()) > 0:
            probe = (name, parameter)
            probe_index = index
            break
    if probe is None or probe_index is None:
        raise RuntimeError("synthetic optimizer smoke found no non-zero dense gradient")
    probe_name, probe_parameter = probe
    before = probe_parameter.detach().reshape(-1)[probe_index].clone()

    optimizer = Adafactor(
        trainable,
        lr=learning_rate,
        scale_parameter=False,
        relative_step=False,
        warmup_init=False,
        clip_threshold=1.0,
        weight_decay=0.0,
    )
    torch.nn.utils.clip_grad_norm_(trainable, max_grad_norm)
    optimizer.step()
    after = probe_parameter.detach().reshape(-1)[probe_index].clone()
    if torch.equal(before, after):
        raise RuntimeError("synthetic optimizer step completed but the probe weight did not change")
    state_entries = len(optimizer.state)
    optimizer_state_tensors = sum(
        1 for state in optimizer.state.values()
        for value in state.values() if torch.is_tensor(value)
    )
    result = {
        "status": "SYNTHETIC_ADAFACTOR_STEP_PASSED",
        "loss_finite": True,
        "total_parameters": sum(parameter.numel() for parameter in trainable),
        "parameters_with_gradients": sum(
            parameter.numel() for parameter in trainable if parameter.grad is not None
        ),
        "gradient_coverage_complete": True,
        "optimizer": "Adafactor",
        "optimizer_steps": 1,
        "optimizer_state_parameter_entries": state_entries,
        "optimizer_state_tensor_count": optimizer_state_tensors,
        "probe_parameter": probe_name,
        "probe_weight_changed": True,
        "checkpoint_written": False,
        "dataset_rows_used": 0,
        "model_mutation_scope": "temporary_in_memory_model_discarded_after_job",
    }
    optimizer.zero_grad(set_to_none=True)
    backbone.zero_grad(set_to_none=True)
    del optimizer
    return result


def run_base_preflight(args: argparse.Namespace) -> dict[str, Any]:
    """Load the pinned real Dhīr model; optionally run backward-only synthetic smoke (no optimizer)."""
    import resource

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
    if model.num_decoder_layers != 28 or model.vocab_size != 131072:
        raise RuntimeError("loaded Dhīr model does not match the reviewed architecture")
    parameter_audit = enable_full_dense_training(backbone)
    enable_gradient_checkpointing(backbone)

    tokenizer_raw = getattr(tokenizer, "_tokenizer", None)
    chat_template = getattr(tokenizer_raw, "chat_template", None)
    if not isinstance(chat_template, str) or not chat_template.strip():
        raise RuntimeError("pinned Dhīr tokenizer has no usable chat_template for supervised fine-tuning")
    if len(tokenizer) != 131072:
        raise RuntimeError("pinned Dhīr tokenizer vocabulary size mismatch")

    named = list(backbone.named_parameters())
    dtype_bytes: dict[str, int] = {}
    for _, parameter in named:
        dtype_bytes[str(parameter.dtype)] = dtype_bytes.get(str(parameter.dtype), 0) + parameter.numel() * parameter.element_size()
    parameter_bytes = sum(dtype_bytes.values())
    smoke_report: dict[str, Any] = {
        "executed": False,
        "optimizer_created": False,
        "optimizer_steps": 0,
        "weights_modified": False,
    }
    if args.gradient_smoke_test:
        # Synthetic token IDs only: no unapproved corpus rows are read or trained on.
        # A backward pass allocates gradients, but deliberately no optimizer is constructed.
        torch.set_num_threads(args.threads)
        sequence_length = 32
        generator = torch.Generator(device="cpu")
        generator.manual_seed(20261220)
        input_ids = torch.randint(
            low=0,
            high=model.vocab_size,
            size=(1, sequence_length),
            generator=generator,
            dtype=torch.long,
        )
        labels = input_ids.clone()
        labels[:, 0] = -100
        backbone.train()
        backbone.zero_grad(set_to_none=True)
        started = time.monotonic()
        output = backbone(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            labels=labels,
            use_cache=False,
        )
        if output.loss is None or not bool(torch.isfinite(output.loss)):
            raise FloatingPointError("synthetic full-dense backward smoke produced a non-finite loss")
        output.loss.backward()
        missing_gradients = [
            name for name, parameter in named if parameter.requires_grad and parameter.grad is None
        ]
        gradient_parameters = sum(
            parameter.numel() for _, parameter in named
            if parameter.requires_grad and parameter.grad is not None
        )
        gradient_bytes = sum(
            parameter.grad.numel() * parameter.grad.element_size()
            for _, parameter in named if parameter.grad is not None
        )
        if missing_gradients:
            raise RuntimeError(
                "synthetic backward smoke did not reach every dense parameter: "
                + ", ".join(missing_gradients[:12])
            )
        smoke_report = {
            "executed": True,
            "input_source": "deterministic_synthetic_token_ids_no_dataset_rows",
            "sequence_length": sequence_length,
            "loss_finite": True,
            "loss": float(output.loss.detach().cpu().item()),
            "total_parameters": parameter_audit["total_parameters"],
            "parameters_with_gradients": gradient_parameters,
            "gradient_tensor_bytes": gradient_bytes,
            "all_trainable_parameters_received_gradients": True,
            "backward_seconds": round(time.monotonic() - started, 3),
            "optimizer_created": False,
            "optimizer_steps": 0,
            "weights_modified": False,
        }
        backbone.zero_grad(set_to_none=True)
        backbone.eval()
        del output, input_ids, labels
        if args.optimizer_smoke_test:
            optimizer_input = torch.randint(
                low=0,
                high=model.vocab_size,
                size=(1, sequence_length),
                generator=generator,
                dtype=torch.long,
            )
            opt_started = time.monotonic()
            optimizer_report = run_synthetic_optimizer_smoke(
                backbone,
                input_ids=optimizer_input,
                learning_rate=args.smoke_learning_rate,
            )
            optimizer_report["elapsed_seconds"] = round(time.monotonic() - opt_started, 3)
            smoke_report["optimizer_smoke"] = optimizer_report
            smoke_report["optimizer_steps"] = optimizer_report["optimizer_steps"]
            smoke_report["weights_modified"] = False
            backbone.eval()
            del optimizer_input
    report = {
        "status": "REAL_DHIR_BASE_PREFLIGHT_PASSED",
        "base_model_id": DEFAULT_MODEL_ID,
        "base_model_revision": BASE_REVISION,
        "architecture_version": ARCHITECTURE_VERSION,
        "num_decoder_layers": model.num_decoder_layers,
        "vocab_size": model.vocab_size,
        "total_parameters": parameter_audit["total_parameters"],
        "trainable_parameters": parameter_audit["trainable_parameters"],
        "all_backbone_parameters_trainable": parameter_audit["total_parameters"] == parameter_audit["trainable_parameters"],
        "forbidden_expert_lora_router_adapter_parameters": False,
        "parameter_bytes": parameter_bytes,
        "parameter_bytes_by_dtype": dtype_bytes,
        "minimum_parameter_plus_gradient_bytes_estimate": parameter_bytes * 2,
        "gradient_checkpointing_enabled": bool(backbone.model.gradient_checkpointing),
        "kv_cache_disabled_for_training": backbone.config.use_cache is False,
        "tokenizer_vocab_sha256": tokenizer.neurocore_manifest["tokenizer_vocab_sha256"],
        "chat_template_available": True,
        "checkpoint_loading_info_clean": True,
        "gradient_smoke_test": smoke_report,
        "max_rss_kib": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        "runner_cpu_count": os.cpu_count(),
        "torch_threads": args.threads,
        "note": "Preflight uses no dataset rows and writes no training checkpoint. With --optimizer-smoke-test enabled, one disposable synthetic in-memory Adafactor step may be taken; that temporary model is discarded and is not a retained base-weight update.",
    }
    output = Path(args.preflight_output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report

def resolve_checkpoint_dir(
    output_dir: Path,
    *,
    resume_from: str | None,
    validation_only: bool,
) -> Path:
    """Use the source checkpoint for read-only audits, never the fresh report directory."""
    if validation_only:
        if not resume_from:
            raise ValueError("validation-only mode requires a source checkpoint")
        return Path(resume_from)
    return Path(output_dir) / "full_weight_checkpoint"


def run_training(args: argparse.Namespace) -> dict[str, Any]:
    root = Path(__file__).resolve().parent
    train_path = root / TRAIN_PATH
    validation_path = root / VALIDATION_PATH
    approval_path = root / APPROVAL_PATH
    train_sha = sha256_file(train_path)
    validation_sha = sha256_file(validation_path)
    rows = load_jsonl(train_path)
    validation_rows = load_jsonl(validation_path)
    approval = json.loads(approval_path.read_text(encoding="utf-8"))
    dataset_manifest_path = root / "gsm8k_openai_mit" / "dataset_manifest.json"
    dataset_manifest = json.loads(dataset_manifest_path.read_text(encoding="utf-8"))
    manifest_source = dataset_manifest.get("source") or {}
    approval_source = approval.get("dataset_source") or {}
    if dataset_manifest.get("dataset_id") != DATASET_ID:
        raise PermissionError("runtime GSM8K manifest dataset ID mismatch")
    if manifest_source.get("repository") != approval_source.get("repository"):
        raise PermissionError("runtime GSM8K manifest repository mismatch")
    if manifest_source.get("revision") != approval_source.get("revision"):
        raise PermissionError("runtime GSM8K manifest revision mismatch")
    if manifest_source.get("license_id") != approval_source.get("license"):
        raise PermissionError("runtime GSM8K manifest license mismatch")
    if manifest_source.get("license_sha256") != sha256_file(root / "gsm8k_openai_mit" / "LICENSE"):
        raise PermissionError("runtime GSM8K license-file hash mismatch")
    if (dataset_manifest.get("train") or {}).get("sha256") != train_sha:
        raise PermissionError("runtime GSM8K training manifest hash mismatch")
    if (dataset_manifest.get("validation") or {}).get("sha256") != validation_sha:
        raise PermissionError("runtime GSM8K validation manifest hash mismatch")
    if approval.get("approved") is not True:
        raise PermissionError("full_weight_training_approval.json is default-deny; no optimizer step is permitted")
    if approval.get("approval_scope") != "internal_research_full_base_weight_one_step_pilot":
        raise PermissionError("only the bounded GSM8K internal one-step pilot approval scope is accepted")
    if approval.get("maximum_optimizer_steps") != 1 or args.steps != 1:
        raise PermissionError("GSM8K pilot approval authorizes exactly one optimizer step; no expansion permitted")
    source = approval.get("dataset_source") or {}
    if source.get("repository") != "openai/grade-school-math" or source.get("revision") != "3101c7d5072418e28b9008a6636bde82a006892c" or source.get("license") != "MIT":
        raise PermissionError("dataset source revision/license differs from bounded pilot approval")
    if source.get("commercial_training_allowed") is not False or source.get("public_redistribution_allowed") is not False:
        raise PermissionError("commercial training and public redistribution must remain disabled")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_state = None
    completed_before = 0

    if args.resume_from:
        checkpoint_dir = Path(args.resume_from)
        # Verify the data lock before loading a large model checkpoint.
        manifest = json.loads((checkpoint_dir / "training_manifest.json").read_text(encoding="utf-8"))
        if manifest.get("train_sha256") != train_sha:
            raise PermissionError("resume checkpoint training-data hash differs from current approved data")
        if manifest.get("validation_sha256") != validation_sha:
            raise PermissionError("resume checkpoint validation-data hash differs from current held-out data")
        backbone, tokenizer, checkpoint_state, completed_before = load_resume_checkpoint(
            checkpoint_dir,
            expected_metadata={
                "base_model_id": DEFAULT_MODEL_ID,
                "base_model_revision": BASE_REVISION,
                "architecture_version": ARCHITECTURE_VERSION,
                "dataset_id": DATASET_ID,
                "train_sha256": train_sha,
                "validation_sha256": validation_sha,
            },
        )
    else:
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
        if model.num_decoder_layers != 28 or model.vocab_size != 131072:
            raise RuntimeError("loaded Dhīr model does not match the expected native architecture")
        backbone = model.backbone

    if int(config_facts(backbone.config).get("num_hidden_layers", 0)) != 28:
        raise RuntimeError("loaded model does not contain the reviewed 28-layer Dhīr backbone")
    if int(config_facts(backbone.config).get("vocab_size", 0)) != 131072:
        raise RuntimeError("loaded model vocabulary does not match the pinned Dhīr checkpoint")
    if len(rows) > 10000 or len(validation_rows) > 2000:
        raise RuntimeError("GSM8K pilot row count exceeds expected source split bounds")
    train_questions = {str(row.get("question_sha256", "")) for row in rows}
    validation_questions = {str(row.get("question_sha256", "")) for row in validation_rows}
    if "" in train_questions or "" in validation_questions or train_questions & validation_questions:
        raise PermissionError("GSM8K train/test normalized-question leakage or missing hashes detected")

    tokenizer_sha = str(tokenizer.neurocore_manifest["tokenizer_vocab_sha256"])
    authorization = validate_full_weight_authorization(
        approval,
        train_sha256=train_sha,
        validation_sha256=validation_sha,
        tokenizer_vocab_sha256=tokenizer_sha,
        requested_steps=args.steps,
    )
    if args.steps < completed_before:
        raise ValueError("requested total target steps is below the resume checkpoint's completed steps")

    parameter_audit = enable_full_dense_training(backbone)
    enable_gradient_checkpointing(backbone)
    torch.set_num_threads(args.threads)
    optimizer = Adafactor(
        [parameter for parameter in backbone.parameters() if parameter.requires_grad],
        lr=args.learning_rate,
        scale_parameter=False,
        relative_step=False,
        warmup_init=False,
        clip_threshold=1.0,
        weight_decay=0.0,
    )

    metadata = {
        "base_model_id": DEFAULT_MODEL_ID,
        "base_model_revision": BASE_REVISION,
        "architecture_version": ARCHITECTURE_VERSION,
        "dataset_id": DATASET_ID,
        "dataset_source_revision": "3101c7d5072418e28b9008a6636bde82a006892c",
        "dataset_license": "MIT",
        "train_sha256": train_sha,
        "validation_sha256": validation_sha,
        "tokenizer_vocab_sha256": tokenizer_sha,
        "approval_id": authorization["approval_id"],
        "optimizer": "Adafactor",
        "optimizer_steps_authorized_max": authorization["approved_maximum_optimizer_steps"],
        "full_dense_parameters": parameter_audit["total_parameters"],
    }
    if checkpoint_state is not None:
        previous_approval_id = (checkpoint_state.get("metadata") or {}).get("approval_id")
        validate_resume_approval_transition(previous_approval_id, approval)
        # The optimizer slots and data/model fingerprints must match. Approval ID
        # may change only through the explicit supersedes_approval_id transition.
        # The new approval explicitly supersedes the one-step pilot and raises
        # only the total-step ceiling. All model, data, tokenizer and optimizer
        # identity fields remain locked to the source checkpoint.
        resume_metadata = {
            key: value for key, value in metadata.items()
            if key not in ("approval_id", "optimizer_steps_authorized_max")
        }
        completed_before = restore_optimizer_state(
            optimizer,
            checkpoint_state,
            expected_metadata=resume_metadata,
        )

    started = time.monotonic()
    losses: list[float] = []
    completed = completed_before
    training_cursor = completed_before % len(rows)
    if checkpoint_state is not None:
        training_cursor = int(
            (checkpoint_state.get("metadata") or {}).get(
                "training_data_cursor", training_cursor
            )
        ) % len(rows)
    training_row_ids: list[str] = []
    training_skipped_overlength: list[dict[str, Any]] = []
    for target_step in range(completed_before + 1, args.steps + 1):
        if (time.monotonic() - started) >= args.max_walltime_minutes * 60:
            break
        row, batch, training_cursor, skipped = next_fitting_training_batch(
            rows, tokenizer, start_index=training_cursor,
            max_sequence_length=args.max_sequence_length,
        )
        training_skipped_overlength.extend(skipped)
        loss = training_step(backbone, optimizer, batch)
        losses.append(loss)
        training_row_ids.append(str(row.get("id", "")))
        completed = target_step
        if completed % args.checkpoint_every_steps == 0 or completed == args.steps:
            checkpoint_metadata = {
                **metadata,
                "training_data_cursor": training_cursor,
            }
            save_full_weight_checkpoint(
                backbone,
                tokenizer,
                optimizer,
                output_dir,
                steps_completed=completed,
                metadata=checkpoint_metadata,
            )

    if completed == completed_before and not args.validation_only:
        raise RuntimeError("wall-time limit elapsed before the next optimizer step")
    if args.validation_only and completed_before < 1:
        raise RuntimeError("validation-only mode requires a checkpoint with a completed optimizer step")
    checkpoint_dir = resolve_checkpoint_dir(
        output_dir,
        resume_from=args.resume_from,
        validation_only=args.validation_only,
    )
    checkpoint_manifest = (
        json.loads((checkpoint_dir / "training_manifest.json").read_text(encoding="utf-8"))
        if (checkpoint_dir / "training_manifest.json").is_file() else {}
    )
    if checkpoint_manifest.get("steps_completed") != completed:
        if args.validation_only:
            raise RuntimeError("validation-only checkpoint manifest step count mismatch")
        save_full_weight_checkpoint(
            backbone, tokenizer, optimizer, output_dir,
            steps_completed=completed,
            metadata={**metadata, "training_data_cursor": training_cursor},
        )
    validation_metrics = evaluate_loss(
        backbone, tokenizer, validation_rows,
        max_sequence_length=args.max_sequence_length,
        max_examples=args.validation_examples,
    )
    report = {
        "status": "FULL_DENSE_CHECKPOINT_VALIDATED" if args.validation_only else "FULL_DENSE_WEIGHTS_UPDATED",
        "base_model_id": DEFAULT_MODEL_ID,
        "base_model_revision": BASE_REVISION,
        "architecture_version": ARCHITECTURE_VERSION,
        "dataset_id": DATASET_ID,
        "approval_id": authorization["approval_id"],
        "optimizer": "Adafactor",
        "steps_completed_total": completed,
        "steps_completed_this_session": len(losses),
        "step_losses_this_session": losses,
        "training_row_ids_this_session": training_row_ids,
        "training_rows_skipped_overlength_this_session": training_skipped_overlength,
        "training_data_cursor_after_session": training_cursor,
        "source_checkpoint_step_count": completed_before,
        "owner_approval_transition_verified": bool(checkpoint_state is not None),
        "held_out_validation_loss": validation_metrics["loss"],
        "held_out_validation_examples_total": validation_metrics["examples_total"],
        "held_out_validation_examples_evaluated": validation_metrics["examples_evaluated"],
        "held_out_validation_examples_skipped_overlength": validation_metrics["examples_skipped_overlength"],
        "held_out_validation_examples_eligible_not_evaluated_due_budget": validation_metrics["examples_eligible_not_evaluated_due_budget"],
        "held_out_validation_max_examples_limit": validation_metrics["max_examples_limit"],
        "held_out_validation_evaluated_ids": validation_metrics["evaluated_ids"],
        "held_out_validation_skipped_overlength": validation_metrics["skipped_overlength"],
        "validation_only": bool(args.validation_only),
        "total_parameters": parameter_audit["total_parameters"],
        "trainable_parameters": parameter_audit["trainable_parameters"],
        "base_weights_trainable": True,
        "experts": False,
        "lora": False,
        "adapters": False,
        "checkpoint": str(checkpoint_dir),
        "checkpoint_cadence": "every_configured_optimizer_steps_plus_session_end",
        "training_is_not_a_quality_or_convergence_guarantee": True,
    }
    (output_dir / "full_weight_training_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return report
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--max-walltime-minutes", type=int, default=300)
    parser.add_argument("--max-sequence-length", type=int, default=256)
    parser.add_argument("--checkpoint-every-steps", type=int, default=10)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--output-dir", default="artifacts/neurocore-full-weight")
    parser.add_argument("--resume-from", default=None)
    parser.add_argument("--validation-only", action="store_true",
                        help="Validate an existing checkpoint without taking another optimizer step")
    parser.add_argument("--validation-examples", type=int, default=8)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--preflight-output", default="artifacts/neurocore-full-weight/base_preflight_report.json")
    parser.add_argument("--gradient-smoke-test", action="store_true")
    parser.add_argument("--optimizer-smoke-test", action="store_true")
    parser.add_argument("--smoke-learning-rate", type=float, default=1e-3)
    args = parser.parse_args()
    if not 1 <= args.steps <= 100000:
        raise ValueError("--steps must be in [1, 100000]")
    if not 1 <= args.threads <= 4:
        raise ValueError("--threads must be in [1, 4] for the standard runner")
    if not 1 <= args.max_walltime_minutes <= 330:
        raise ValueError("--max-walltime-minutes must be in [1, 330]")
    if not 32 <= args.max_sequence_length <= 1024:
        raise ValueError("--max-sequence-length must be in [32, 1024]")
    if not 1 <= args.validation_examples <= 64:
        raise ValueError("--validation-examples must be in [1, 64]")
    if args.validation_only and not args.resume_from:
        raise ValueError("--validation-only requires --resume-from")
    if not 1 <= args.checkpoint_every_steps <= 100:
        raise ValueError("--checkpoint-every-steps must be in [1, 100]")
    if not 1e-7 <= args.learning_rate <= 1e-3:
        raise ValueError("--learning-rate is outside the bounded range")
    if args.preflight_only:
        if args.optimizer_smoke_test and not args.gradient_smoke_test:
            raise ValueError("--optimizer-smoke-test requires --gradient-smoke-test")
        report = run_base_preflight(args)
    else:
        report = run_training(args)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
