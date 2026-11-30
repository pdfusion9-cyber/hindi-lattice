"""Read-only baseline/Expert-16 evaluation on the held-out validation split."""
from __future__ import annotations

import argparse
import hashlib
import json
import unicodedata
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



MAX_EVAL_ROWS = 500


def _read_structured_prompt_rows(path: str | Path) -> list[tuple[str, str]]:
    """Read prompt/response pairs without exposing content in errors or reports."""
    pairs = []
    with Path(path).open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            item = json.loads(line)
            prompt, response = item.get("prompt"), item.get("response")
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError(
                    f"independent-test row {line_number} requires a non-empty prompt"
                )
            if not isinstance(response, str) or not response.strip():
                raise ValueError(
                    f"independent-test row {line_number} requires a non-empty response"
                )
            pairs.append((prompt, response))
    if not pairs:
        raise ValueError(f"independent-test split is empty: {path}")
    return pairs


def _normalize_prompt_for_leak_check(prompt: str) -> str:
    normalized = unicodedata.normalize("NFKC", prompt).casefold()
    return " ".join(normalized.split())


def assert_independent_test_disjoint(
    training_path: str | Path,
    selection_validation_path: str | Path,
    independent_test_path: str | Path,
) -> dict:
    """Fail closed on duplicate/overlapping prompts across all three splits."""
    train_pairs = _read_structured_prompt_rows(training_path)
    validation_pairs = _read_structured_prompt_rows(selection_validation_path)
    test_pairs = _read_structured_prompt_rows(independent_test_path)

    train_prompts = {_normalize_prompt_for_leak_check(prompt) for prompt, _ in train_pairs}
    validation_prompts = {
        _normalize_prompt_for_leak_check(prompt) for prompt, _ in validation_pairs
    }
    test_prompts = [_normalize_prompt_for_leak_check(prompt) for prompt, _ in test_pairs]

    train_validation_overlap = train_prompts.intersection(validation_prompts)
    if train_validation_overlap:
        raise ValueError(
            "training and checkpoint-selection validation contain "
            f"{len(train_validation_overlap)} overlapping normalized prompt(s)"
        )

    duplicate_test_prompts = len(test_prompts) - len(set(test_prompts))
    if duplicate_test_prompts:
        raise ValueError(
            f"independent test contains {duplicate_test_prompts} duplicate normalized prompt(s)"
        )

    reserved_prompts = train_prompts.union(validation_prompts)
    test_overlap = reserved_prompts.intersection(set(test_prompts))
    if test_overlap:
        raise ValueError(
            "independent test overlaps training/checkpoint-selection validation by "
            f"{len(test_overlap)} normalized prompt(s)"
        )

    return {
        "training_rows_checked": len(train_pairs),
        "checkpoint_selection_validation_rows_checked": len(validation_pairs),
        "independent_test_rows_checked": len(test_pairs),
        "normalized_prompt_overlap_count": 0,
        "check_scope": "exact prompt overlap after NFKC, casefold and whitespace normalization",
    }


def validate_independent_test_approval(
    approval_path: str | Path, test_data_path: str | Path
) -> dict:
    """Require explicit owner approval bound to the exact test-file SHA-256."""
    approval = json.loads(Path(approval_path).read_text(encoding="utf-8"))
    required_text = (
        "dataset_id",
        "dataset_revision",
        "dataset_sha256",
        "approval_id",
        "reviewer",
        "reviewed_at",
    )
    if approval.get("schema_version") != 1:
        raise PermissionError("independent-test approval schema_version must be 1")
    if approval.get("status") != "APPROVED_FOR_INDEPENDENT_EVALUATION":
        raise PermissionError("independent-test approval status is not approved")
    if approval.get("evaluation_role") != "independent_test":
        raise PermissionError("approval is not scoped to independent_test")
    if approval.get("approved") is not True:
        raise PermissionError("independent-test dataset has not been explicitly approved")
    if approval.get("use_scope") != "internal_research_only":
        raise PermissionError("independent-test use_scope must be internal_research_only")
    missing = [
        key for key in required_text
        if not isinstance(approval.get(key), str) or not approval.get(key).strip()
    ]
    if missing:
        raise PermissionError(
            "independent-test approval is incomplete: " + ", ".join(missing)
        )
    if approval["dataset_revision"].strip().lower() in ("main", "master", "latest", "head"):
        raise PermissionError("independent-test dataset_revision must be immutable")
    actual_sha = sha_file(test_data_path)
    if approval["dataset_sha256"] != actual_sha:
        raise PermissionError("independent-test dataset SHA-256 does not match the approval")
    return {
        "dataset_id": approval["dataset_id"],
        "dataset_revision": approval["dataset_revision"],
        "dataset_sha256": actual_sha,
        "approval_id": approval["approval_id"],
        "reviewer": approval["reviewer"],
        "reviewed_at": approval["reviewed_at"],
        "use_scope": approval["use_scope"],
    }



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


def evaluate(model, tokenizer, validation_path: Path, *, max_rows: int = MAX_EVAL_ROWS) -> dict:
    """Evaluate each validation row once against pure Dhīr and fixed Expert 16."""
    raw_count = sum(
        1 for line in validation_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    )
    tokenized = read_rows(validation_path, tokenizer, MAX_LENGTH, max_rows=max_rows)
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
                "validation_row": index + 1,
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
        "validation_rows": len(rows),
        "validation_targets": total_targets,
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
    parser.add_argument("--validation-data", required=True)
    parser.add_argument("--evaluation-role", choices=("checkpoint_selection_validation", "independent_test"), default="checkpoint_selection_validation")
    parser.add_argument("--independent-test-approval", default=None)
    parser.add_argument("--training-data-for-leak-check", default=None)
    parser.add_argument("--checkpoint-selection-validation-data", default=None)
    parser.add_argument("--max-evaluation-rows", type=int, default=MAX_EVAL_ROWS)
    parser.add_argument("--output", required=True)
    parser.add_argument("--expert-checkpoint", default=None)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.threads < 1 or args.max_evaluation_rows < 1:
        parser.error("--threads and --max-evaluation-rows must be positive")
    torch.set_num_threads(args.threads)

    model_dir = Path(args.model_dir)
    validation_path = Path(args.validation_data)
    independent_test_approval = None
    independent_test_leakage = None
    if args.evaluation_role == "independent_test":
        required = {
            "--independent-test-approval": args.independent_test_approval,
            "--training-data-for-leak-check": args.training_data_for_leak_check,
            "--checkpoint-selection-validation-data": args.checkpoint_selection_validation_data,
            "--expert-checkpoint": args.expert_checkpoint,
        }
        missing = [name for name, value in required.items() if not value]
        if missing:
            parser.error(
                "independent_test requires " + ", ".join(missing)
                + "; the trained Expert 16 checkpoint is mandatory"
            )
        training_path = Path(args.training_data_for_leak_check)
        selection_validation_path = Path(args.checkpoint_selection_validation_data)
        if sha_file(training_path) != TRAIN_SHA256:
            raise PermissionError(
                "leak-check training corpus SHA-256 is not the exact approved Expert 16 corpus"
            )
        independent_test_approval = validate_independent_test_approval(
            args.independent_test_approval, validation_path
        )
        independent_test_leakage = assert_independent_test_disjoint(
            training_path, selection_validation_path, validation_path
        )
        test_sha = sha_file(validation_path)
        if test_sha in (TRAIN_SHA256, sha_file(selection_validation_path)):
            raise ValueError("independent-test file is byte-identical to a training/validation file")
    elif any((
        args.independent_test_approval,
        args.training_data_for_leak_check,
        args.checkpoint_selection_validation_data,
    )):
        parser.error(
            "independent-test approval/leak-check arguments may only be used with "
            "--evaluation-role independent_test"
        )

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

    metrics = evaluate(model, tokenizer, validation_path, max_rows=args.max_evaluation_rows)
    report = {
        "status": (
            "DHIR2B_EXPERT16_INDEPENDENT_TEST_COMPLETE"
            if args.evaluation_role == "independent_test"
            else "DHIR2B_EXPERT16_HELDOUT_BASELINE_EVALUATION_COMPLETE"
        ),
        "evaluation_mode": "trained_expert16_vs_base_dhir" if trained_adapter else "untrained_expert16_initialization_vs_base_dhir",
        "base_model_id": MODEL_ID,
        "base_revision": MODEL_REVISION,
        "architecture_version": ARCHITECTURE_VERSION,
        "expert_id": EXPERT_ID,
        "dataset_id": DATASET_ID,
        "dataset_revision": DATASET_REVISION,
        "training_dataset_sha256_expected": TRAIN_SHA256,
        "evaluation_source_sha256": sha_file(validation_path),
        "evaluation_source_rows": len(metrics["rows"]),
        "independent_test_approval": independent_test_approval,
        "independent_test_leakage_checks": independent_test_leakage,
        "training_source_sha256_for_leak_check": (
            sha_file(args.training_data_for_leak_check)
            if args.evaluation_role == "independent_test" else None
        ),
        "checkpoint_selection_validation_sha256_for_leak_check": (
            sha_file(args.checkpoint_selection_validation_data)
            if args.evaluation_role == "independent_test" else None
        ),
        "tokenizer_directory_sha256": tokenizer_sha,
        "tokenizer_vocab_sha256": tokenizer.neurocore_manifest["tokenizer_vocab_sha256"],
        "trained_adapter_provenance": trained_adapter,
        "metrics": metrics,
        "evaluation_split_role": (
            "independent_test_not_used_for_training_or_checkpoint_selection"
            if args.evaluation_role == "independent_test"
            else "checkpoint_selection_validation_not_an_independent_test"
        ),
        "training_performed": False,
        "optimizer_created": False,
        "optimizer_steps": 0,
        "validation_used_for_training": False,
        "interpretation_limit": (
            "Loss is a token-prediction diagnostic, not proof of factual or semantic correctness. "
            "A validation report is not an independent final-test estimate because those rows "
            "participated in checkpoint selection. An independent_test report additionally requires "
            "an exact-SHA owner approval manifest, the exact approved training corpus, a separate "
            "checkpoint-selection validation file, normalized prompt-overlap checks, and a trained "
            "Expert 16 checkpoint. Prompt-overlap checks do not detect paraphrases or semantic leakage."
        ),
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "evaluation_mode": report["evaluation_mode"],
        "validation_rows": metrics["validation_rows"],
        "base_loss": metrics["base_dhir_token_weighted_completion_loss"],
        "expert16_loss": metrics["expert16_token_weighted_completion_loss"],
        "exact_logit_match_rows": metrics["exact_logit_match_rows"],
        "optimizer_steps": 0,
        "report": str(output_path),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
