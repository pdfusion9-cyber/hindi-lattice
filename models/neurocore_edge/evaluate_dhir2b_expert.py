"""Read-only Dhīr/Expert-16 evaluation on validation or an isolated final-test split."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from dhir2b_neurocore import Dhir2BNeuroCore
from train_dhir2b_expert import batch_rows, read_rows, sha_dir, sha_file

MODEL_ID = "zenteiq-ai/Dhir-2B"
MODEL_REVISION = "7cbe444cd1e45e25197cfa0f683b2cb575858169"
ARCHITECTURE_VERSION = "0.4.0-dhir2b-adapters"
DATASET_ID = "local/neurocore_synthetic_sft/expert16_self_correction"
DATASET_REVISION = "e1b7824cccdc32004f4cfcd5acf91a2c76acfec9"
TRAIN_SHA256 = "ce148fd31b2850b18f0b398dd55cda12f30a33844b315c98dc8a16847ed23e66"
EXPERT_ID = 16
MAX_LENGTH = 256


def completion_loss(logits: torch.Tensor, labels: torch.Tensor) -> tuple[float, int]:
    """Return token-weighted assistant-completion loss and supervised target count."""
    if logits.ndim != 3 or labels.ndim != 2:
        raise ValueError("expected [batch, sequence, vocab] logits and [batch, sequence] labels")
    if logits.shape[:2] != labels.shape:
        raise ValueError("logits and label batch/sequence dimensions do not match")
    targets = labels[:, 1:].reshape(-1)
    count = int((targets != -100).sum().item())
    if count < 1:
        raise ValueError("validation row has no supervised assistant-completion targets")
    total = F.cross_entropy(
        logits[:, :-1, :].float().reshape(-1, logits.shape[-1]),
        targets,
        ignore_index=-100,
        reduction="sum",
    )
    if not bool(torch.isfinite(total)):
        raise FloatingPointError("non-finite validation completion loss")
    return float((total / count).detach().cpu()), count


def load_trained_expert(model, checkpoint_path: str | Path, *, tokenizer_sha: str) -> dict:
    """Load only a trainer-produced Expert 16 state after checking exact provenance."""
    path = Path(checkpoint_path)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    expected = {
        "schema_version": 3,
        "architecture_version": ARCHITECTURE_VERSION,
        "expert_id": EXPERT_ID,
        "base_model_id": MODEL_ID,
        "base_revision": MODEL_REVISION,
        "vocab_size": 131072,
        "num_hidden_layers": 28,
        "data_sha256": TRAIN_SHA256,
        "tokenizer_sha256": tokenizer_sha,
    }
    if payload.get("status") not in (
        "EXPERT_ADAPTER_TRAINED_UNVALIDATED",
        "EXPERT_ADAPTER_TRAINED_VALIDATED",
    ):
        raise ValueError("trained Expert 16 checkpoint status is not recognized")
    mismatches = {
        key: {"expected": value, "observed": payload.get(key)}
        for key, value in expected.items()
        if payload.get(key) != value
    }
    if mismatches:
        raise ValueError("trained Expert 16 checkpoint provenance mismatch: " + json.dumps(mismatches))
    if int(payload.get("steps_completed", 0)) < 1:
        raise ValueError("trained Expert 16 checkpoint must contain at least one optimizer step")
    model.load_expert_state_dict(EXPERT_ID, payload["expert_state_dict"])
    return {
        "checkpoint_sha256": sha_file(path),
        "checkpoint_status": payload["status"],
        "validation_metadata": payload.get("validation_metadata"),
        "steps_completed": int(payload["steps_completed"]),
        "training_objective": payload.get("training_objective"),
        "data_sha256": payload["data_sha256"],
        "tokenizer_sha256": payload["tokenizer_sha256"],
    }


def assert_final_test_isolated(training_path, validation_path, final_test_path) -> dict:
    """Require unique final-test prompts disjoint from train and checkpoint-selection validation."""
    def read_prompts(path):
        prompts = []
        with Path(path).open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                prompt, response = row.get("prompt"), row.get("response")
                if not isinstance(prompt, str) or not prompt.strip():
                    raise ValueError(f"split row {line_number} requires a non-empty prompt: {path}")
                if not isinstance(response, str) or not response.strip():
                    raise ValueError(f"split row {line_number} requires a non-empty response: {path}")
                prompts.append(prompt.strip())
        if not prompts:
            raise ValueError(f"split is empty: {path}")
        if len(set(prompts)) != len(prompts):
            raise ValueError(f"split contains duplicate prompts: {path}")
        return set(prompts)

    train_prompts = read_prompts(training_path)
    validation_prompts = read_prompts(validation_path)
    test_prompts = read_prompts(final_test_path)
    train_overlap = train_prompts & test_prompts
    validation_overlap = validation_prompts & test_prompts
    if train_overlap:
        raise ValueError(f"final-test prompts overlap training by {len(train_overlap)} row(s)")
    if validation_overlap:
        raise ValueError(
            f"final-test prompts overlap checkpoint-selection validation by {len(validation_overlap)} row(s)"
        )
    if len(test_prompts) < 10:
        raise ValueError("independent final-test split must contain at least 10 unique prompts")
    return {
        "training_prompts": len(train_prompts),
        "selection_validation_prompts": len(validation_prompts),
        "final_test_prompts": len(test_prompts),
        "train_overlap": 0,
        "validation_overlap": 0,
    }


def validate_final_test_checkpoint(trained_adapter, selection_validation_path) -> dict:
    """Prove that the evaluated checkpoint was selected using this exact validation file."""
    if trained_adapter.get("checkpoint_status") != "EXPERT_ADAPTER_TRAINED_VALIDATED":
        raise ValueError("final test requires a validation-selected Expert 16 checkpoint")
    metadata = trained_adapter.get("validation_metadata")
    if not isinstance(metadata, dict):
        raise ValueError("checkpoint is missing validation-selection metadata")
    expected_sha = sha_file(selection_validation_path)
    if metadata.get("validation_source_sha256") != expected_sha:
        raise ValueError("checkpoint-selection validation SHA-256 does not match supplied validation file")
    selected_step = metadata.get("selected_step")
    if not isinstance(selected_step, int) or selected_step < 1:
        raise ValueError("checkpoint validation metadata has an invalid selected_step")
    if selected_step != trained_adapter.get("steps_completed"):
        raise ValueError("checkpoint steps_completed does not match its selected validation step")
    loss = metadata.get("validation_loss")
    if not isinstance(loss, (int, float)) or not torch.isfinite(torch.tensor(float(loss))):
        raise ValueError("checkpoint validation metadata has a non-finite validation loss")
    if metadata.get("validation_rows", 0) < 2 or metadata.get("validation_targets", 0) < 1:
        raise ValueError("checkpoint validation metadata is incomplete")
    return {
        "validation_source_sha256": expected_sha,
        "selected_step": selected_step,
        "validation_loss": float(loss),
        "validation_rows": int(metadata["validation_rows"]),
        "validation_targets": int(metadata["validation_targets"]),
    }


def evaluate(model, tokenizer, validation_path: Path, *, split_role: str = 'validation') -> dict:
    """Evaluate each supplied split once against pure Dhīr and fixed Expert 16."""
    raw_count = sum(
        1 for line in validation_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    )
    tokenized = read_rows(validation_path, tokenizer, MAX_LENGTH, max_rows=100)
    if raw_count < 1 or raw_count != len(tokenized):
        raise ValueError(
            f"validation rows must all be usable; found raw={raw_count}, "
            f"usable={len(tokenized)}"
        )

    model.eval()
    expert_parameters = [
        parameter for layer in model.adapter_layers
        for parameter in layer.experts[EXPERT_ID].parameters()
    ]
    expert_snapshots = [parameter.detach().clone() for parameter in expert_parameters]
    rows = []
    total_base_loss = 0.0
    total_expert_loss = 0.0
    total_targets = 0
    exact_logit_matches = 0

    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
    if pad_id is None:
        raise ValueError("checkpoint tokenizer has neither pad nor EOS token")

    with torch.inference_mode():
        for index, row in enumerate(tokenized):
            input_ids, labels, attention_mask = batch_rows([row], [0], int(pad_id))
            base_output = model.forward_base(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
            )
            expert_output = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
                expert_id=EXPERT_ID,
            )
            base_loss, target_count = completion_loss(base_output.logits, labels)
            expert_loss, expert_target_count = completion_loss(expert_output.logits, labels)
            if target_count != expert_target_count:
                raise RuntimeError("base and Expert 16 evaluated different target counts")
            exact_match = bool(torch.equal(base_output.logits, expert_output.logits))
            exact_logit_matches += int(exact_match)
            total_base_loss += base_loss * target_count
            total_expert_loss += expert_loss * target_count
            total_targets += target_count
            # Keep raw prompt/reference text out of artifacts and workflow logs.
            rows.append({
                f"{split_role}_row": index + 1,
                "supervised_assistant_tokens": target_count,
                "base_dhir_completion_loss": base_loss,
                "expert16_completion_loss": expert_loss,
                "logits_exactly_equal": exact_match,
            })

    unchanged = all(
        torch.equal(parameter.detach(), before)
        for parameter, before in zip(expert_parameters, expert_snapshots, strict=True)
    )
    if not unchanged:
        raise RuntimeError("Expert 16 parameters changed during read-only evaluation")
    base_mean = total_base_loss / total_targets
    expert_mean = total_expert_loss / total_targets
    return {
        "evaluation_split_role": split_role,
        f"{split_role}_rows": len(rows),
        f"{split_role}_targets": total_targets,
        "base_dhir_token_weighted_completion_loss": base_mean,
        "expert16_token_weighted_completion_loss": expert_mean,
        "expert16_minus_base_loss": expert_mean - base_mean,
        "exact_logit_match_rows": exact_logit_matches,
        "adapter_weights_unchanged_during_evaluation": unchanged,
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True)
    split_group = parser.add_mutually_exclusive_group(required=True)
    split_group.add_argument("--validation-data", default=None)
    split_group.add_argument("--test-data", default=None)
    parser.add_argument("--selection-validation-data", default=None)
    parser.add_argument("--training-data", default=None)
    parser.add_argument("--output", required=True)
    parser.add_argument("--expert-checkpoint", default=None)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    torch.set_num_threads(args.threads)

    model_dir = Path(args.model_dir)
    is_final_test = args.test_data is not None
    evaluation_path = Path(args.test_data if is_final_test else args.validation_data)
    selection_metadata = None
    split_isolation = None
    if is_final_test:
        if not args.expert_checkpoint or not args.selection_validation_data or not args.training_data:
            parser.error(
                "--test-data requires --expert-checkpoint, --selection-validation-data, "
                "and --training-data"
            )
        split_isolation = assert_final_test_isolated(
            args.training_data, args.selection_validation_data, evaluation_path
        )
    elif args.selection_validation_data or args.training_data:
        parser.error("--selection-validation-data/--training-data are only valid with --test-data")

    model, tokenizer, manifest = Dhir2BNeuroCore.load_checkpoint(str(model_dir))
    if manifest.get("status") != "IMPORTED_BASE_UNTRAINED_EXPERTS":
        raise ValueError("baseline must start from the verified imported Dhīr base checkpoint")
    if manifest.get("base_model_id") != MODEL_ID or manifest.get("base_revision") != MODEL_REVISION:
        raise ValueError("baseline checkpoint Dhīr identity/revision mismatch")
    if manifest.get("architecture_version") != ARCHITECTURE_VERSION:
        raise ValueError("baseline checkpoint adapter architecture mismatch")

    tokenizer_sha = sha_dir(model_dir / "tokenizer")
    trained_adapter = None
    if args.expert_checkpoint:
        trained_adapter = load_trained_expert(
            model, args.expert_checkpoint, tokenizer_sha=tokenizer_sha
        )
    if is_final_test:
        selection_metadata = validate_final_test_checkpoint(
            trained_adapter, args.selection_validation_data
        )

    split_role = "final_test" if is_final_test else "validation"
    metrics = evaluate(model, tokenizer, evaluation_path, split_role=split_role)
    report = {
        "status": (
            "DHIR2B_EXPERT16_INDEPENDENT_FINAL_TEST_COMPLETE"
            if is_final_test else "DHIR2B_EXPERT16_HELDOUT_BASELINE_EVALUATION_COMPLETE"
        ),
        "evaluation_mode": "trained_expert16_vs_base_dhir" if trained_adapter else "untrained_expert16_initialization_vs_base_dhir",
        "base_model_id": MODEL_ID,
        "base_revision": MODEL_REVISION,
        "architecture_version": ARCHITECTURE_VERSION,
        "expert_id": EXPERT_ID,
        "dataset_id": DATASET_ID,
        "dataset_revision": DATASET_REVISION,
        "training_dataset_sha256_expected": TRAIN_SHA256,
        "evaluation_source_sha256": sha_file(evaluation_path),
        "evaluation_source_rows": len(metrics["rows"]),
        "evaluation_split_role": (
            "independent_final_test_after_validation_based_checkpoint_selection"
            if is_final_test else "validation_for_checkpoint_selection_not_an_independent_test"
        ),
        "final_test_is_independent": bool(is_final_test),
        "checkpoint_selection_validation": selection_metadata,
        "final_test_split_isolation": split_isolation,
        "tokenizer_directory_sha256": tokenizer_sha,
        "tokenizer_vocab_sha256": tokenizer.neurocore_manifest["tokenizer_vocab_sha256"],
        "trained_adapter_provenance": trained_adapter,
        "metrics": metrics,
        "training_performed": False,
        "optimizer_created": False,
        "optimizer_steps": 0,
        "validation_used_for_training": False,
        "interpretation_limit": (
            "Loss is a token-prediction diagnostic, not proof of factual or semantic correctness. "
            + (
                "The supplied final-test prompts are disjoint from the exact training and checkpoint-selection "
                "validation prompts; this evaluation is read-only and does not select checkpoints. "
                "Human review of reference answers remains required."
                if is_final_test else
                "This validation split is used for checkpoint selection and is not an independent final-test estimate. "
                "A separate untouched test set and human review remain required."
            )
        ),
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "evaluation_mode": report["evaluation_mode"],
        "evaluation_split_role": report["evaluation_split_role"],
        "evaluation_rows": metrics[f"{split_role}_rows"],
        "evaluation_targets": metrics[f"{split_role}_targets"],
        "base_loss": metrics["base_dhir_token_weighted_completion_loss"],
        "expert16_loss": metrics["expert16_token_weighted_completion_loss"],
        "exact_logit_match_rows": metrics["exact_logit_match_rows"],
        "optimizer_steps": 0,
        "report": str(output_path),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
