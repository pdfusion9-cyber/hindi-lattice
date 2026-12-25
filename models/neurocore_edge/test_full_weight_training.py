from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn

from full_weight_training import (
    ARCHITECTURE_VERSION,
    BASE_REVISION,
    DATASET_ID,
    DEFAULT_MODEL_ID,
    enable_full_dense_training,
    enable_gradient_checkpointing,
    evaluate_loss,
    next_fitting_training_batch,
    validate_resume_approval_transition,
    load_jsonl,
    resolve_checkpoint_dir,
    SequenceLengthError,
    validate_full_weight_authorization,
)

from prepare_gsm8k_dataset import convert_split


def valid_approval():
    flags = {
        "all_train_rows_reviewed": True,
        "all_validation_rows_reviewed": True,
        "answer_accuracy_reviewed": True,
        "rights_and_license_reviewed": True,
        "pii_and_consent_reviewed": True,
        "split_leakage_reviewed": True,
        "reviewed_at": "2026-12-20",
    }
    return {
        "approved": True,
        "approval_scope": "internal_research_full_base_weight",
        "dataset_id": "openai_gsm8k_mit_full_weight_v1",
        "base_model_id": "zenteiq-ai/Dhir-2B",
        "base_model_revision": "7cbe444cd1e45e25197cfa0f683b2cb575858169",
        "architecture_version": "0.5.0-dhir-native-noexperts",
        "content_hashes": {
            "train_sha256": "train",
            "validation_sha256": "validation",
            "tokenizer_vocab_sha256": "tokenizer",
        },
        "validation_held_out": True,
        "internal_training_allowed": True,
        "commercial_training_allowed": False,
        "public_redistribution_allowed": False,
        "maximum_optimizer_steps": 10,
        "approval_id": "test-approval",
        "independent_reviewers": [
            {"reviewer_id": "reviewer-a", **flags},
            {"reviewer_id": "reviewer-b", **flags},
        ],
    }


class FakeBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(16, 4)
        self.projection = nn.Linear(4, 16)
        for parameter in self.parameters():
            parameter.requires_grad_(False)


class FakeDhirCore(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(4, 4)])
        self.gradient_checkpointing = False
        self.config = type("Config", (), {"use_cache": True})()



class OwnerAuthorizedContinuationTests(unittest.TestCase):
    def test_owner_continuation_requires_explicit_supersession_and_no_fake_reviewers(self):
        approval = {
            "approved": True,
            "approval_scope": "internal_research_full_base_weight_owner_authorized_continuation",
            "dataset_id": DATASET_ID,
            "dataset_source": {
                "repository": "openai/grade-school-math",
                "revision": "3101c7d5072418e28b9008a6636bde82a006892c",
                "license": "MIT",
                "attribution_required": True,
            },
            "base_model_id": DEFAULT_MODEL_ID,
            "base_model_revision": BASE_REVISION,
            "architecture_version": ARCHITECTURE_VERSION,
            "content_hashes": {
                "train_sha256": "runtime_manifest_required",
                "validation_sha256": "runtime_manifest_required",
                "tokenizer_vocab_sha256": "runtime_manifest_required",
            },
            "validation_held_out": True,
            "internal_training_allowed": True,
            "commercial_training_allowed": False,
            "public_redistribution_allowed": False,
            "maximum_optimizer_steps": 2,
            "approval_id": "test-owner-continuation",
            "supersedes_approval_id": "neurocore-gsm8k-mit-internal-pilot-20261220",
            "owner_authorization": {
                "basis": "explicit_project_owner_instruction_in_conversation",
                "independent_review_claimed": False,
            },
            "independent_reviewers": [],
            "automated_checks": {
                "pinned_source_revision": True,
                "permissive_license_source_file_checked_at_import": True,
                "train_test_split_separated": True,
                "question_deduplication": True,
                "calculator_annotation_arithmetic_validation": True,
                "normalized_question_cross_split_leakage_check": True,
                "sha256_manifest": True,
            },
        }
        result = validate_full_weight_authorization(
            approval,
            train_sha256="train",
            validation_sha256="validation",
            tokenizer_vocab_sha256="tokenizer",
            requested_steps=2,
        )
        self.assertEqual(result["approved_maximum_optimizer_steps"], 2)
        self.assertEqual(result["reviewer_count"], 0)
        with self.assertRaises(PermissionError):
            validate_full_weight_authorization(
                {**approval, "maximum_optimizer_steps": 3},
                train_sha256="train", validation_sha256="validation",
                tokenizer_vocab_sha256="tokenizer", requested_steps=2,
            )
        with self.assertRaises(PermissionError):
            validate_full_weight_authorization(
                {**approval, "independent_reviewers": [{"reviewer_id": "fake"}]},
                train_sha256="train", validation_sha256="validation",
                tokenizer_vocab_sha256="tokenizer", requested_steps=2,
            )

    def test_checkpoint_approval_must_be_superseded_explicitly(self):
        approval = {
            "approval_id": "new",
            "approval_scope": "internal_research_full_base_weight_owner_authorized_continuation",
            "supersedes_approval_id": "old",
        }
        validate_resume_approval_transition("old", approval)
        validate_resume_approval_transition("new", approval)
        with self.assertRaises(PermissionError):
            validate_resume_approval_transition("other", approval)


class TrainingCursorTests(unittest.TestCase):
    def test_skips_overlength_training_rows_without_truncating(self):
        from unittest.mock import patch

        rows = [
            {"id": "long", "prompt": "long", "response": "answer"},
            {"id": "fits", "prompt": "short", "response": "answer"},
        ]

        def fake_encode(tokenizer, prompt, response, *, max_sequence_length):
            if prompt == "long":
                raise SequenceLengthError(400, max_sequence_length)
            tokens = torch.tensor([[1, 2]], dtype=torch.long)
            return {"input_ids": tokens, "attention_mask": tokens, "labels": tokens}

        with patch("full_weight_training.encode_prompt_response", side_effect=fake_encode):
            row, batch, next_cursor, skipped = next_fitting_training_batch(
                rows, object(), start_index=0, max_sequence_length=256
            )
        self.assertEqual(row["id"], "fits")
        self.assertEqual(batch["input_ids"].tolist(), [[1, 2]])
        self.assertEqual(next_cursor, 0)
        self.assertEqual(skipped[0]["id"], "long")
        self.assertEqual(skipped[0]["sequence_length"], 400)

    def test_fails_when_no_training_row_fits(self):
        from unittest.mock import patch

        rows = [{"id": "long", "prompt": "long", "response": "answer"}]
        with patch(
            "full_weight_training.encode_prompt_response",
            side_effect=SequenceLengthError(400, 256),
        ):
            with self.assertRaisesRegex(RuntimeError, "no complete training example fits"):
                next_fitting_training_batch(rows, object(), start_index=0, max_sequence_length=256)


class ValidationOnlyCheckpointPathTests(unittest.TestCase):
    def test_validation_only_uses_source_checkpoint_not_output_directory(self):
        source = Path("artifacts/source/full_weight_checkpoint")
        output = Path("artifacts/new-validation-report")
        resolved = resolve_checkpoint_dir(
            output, resume_from=str(source), validation_only=True
        )
        self.assertEqual(resolved, source)

    def test_normal_training_uses_output_checkpoint_directory(self):
        output = Path("artifacts/training-output")
        resolved = resolve_checkpoint_dir(
            output, resume_from=None, validation_only=False
        )
        self.assertEqual(resolved, output / "full_weight_checkpoint")

    def test_validation_only_requires_resume_checkpoint(self):
        with self.assertRaisesRegex(ValueError, "requires a source checkpoint"):
            resolve_checkpoint_dir(
                Path("artifacts/out"), resume_from=None, validation_only=True
            )


class ValidationLengthHandlingTests(unittest.TestCase):
    def test_evaluator_skips_overlength_rows_and_reports_ids(self):
        from unittest.mock import patch

        class TinyEvalBackbone(nn.Module):
            def forward(self, input_ids, attention_mask, labels, use_cache=False):
                return type("Output", (), {"loss": torch.tensor(2.5)})()

        rows = [
            {"id": "fits", "prompt": "short", "response": "answer"},
            {"id": "too-long", "prompt": "long", "response": "answer"},
        ]

        def fake_encode(tokenizer, prompt, response, *, max_sequence_length):
            if prompt == "long":
                raise SequenceLengthError(300, max_sequence_length)
            tokens = torch.tensor([[1, 2]], dtype=torch.long)
            return {"input_ids": tokens, "attention_mask": torch.ones_like(tokens), "labels": tokens}

        with patch("full_weight_training.encode_prompt_response", side_effect=fake_encode):
            result = evaluate_loss(TinyEvalBackbone(), object(), rows, max_sequence_length=256)

        self.assertEqual(result["loss"], 2.5)
        self.assertEqual(result["examples_total"], 2)
        self.assertEqual(result["examples_evaluated"], 1)
        self.assertEqual(result["examples_skipped_overlength"], 1)
        self.assertEqual(result["skipped_overlength"][0]["id"], "too-long")
        self.assertEqual(result["skipped_overlength"][0]["sequence_length"], 300)

    def test_evaluator_returns_none_loss_when_all_rows_are_overlength(self):
        from unittest.mock import patch

        class TinyEvalBackbone(nn.Module):
            def forward(self, input_ids, attention_mask, labels, use_cache=False):
                return type("Output", (), {"loss": torch.tensor(1.0)})()

        rows = [{"id": "long", "prompt": "long", "response": "answer"}]

        def fake_encode(tokenizer, prompt, response, *, max_sequence_length):
            raise SequenceLengthError(400, max_sequence_length)

        with patch("full_weight_training.encode_prompt_response", side_effect=fake_encode):
            result = evaluate_loss(TinyEvalBackbone(), object(), rows, max_sequence_length=256)

        self.assertIsNone(result["loss"])
        self.assertEqual(result["examples_evaluated"], 0)
        self.assertEqual(result["examples_skipped_overlength"], 1)


class JsonlUnicodeBoundaryTests(unittest.TestCase):
    def test_training_loader_keeps_unicode_separator_inside_json_value(self):
        row = {
            "id": "unicode-separator-row",
            "prompt": "keep this separator \u2028 inside the prompt",
            "response": "keep this paragraph separator \u2029 inside the response",
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "unicode.jsonl"
            path.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
            loaded = load_jsonl(path)
        self.assertEqual(len(loaded), 1)
        self.assertEqual(loaded[0]["prompt"], row["prompt"])
        self.assertEqual(loaded[0]["response"], row["response"])

    def test_gsm8k_importer_keeps_unicode_separator_inside_source_record(self):
        source_row = {
            "question": "keep this separator \u2028 inside the question",
            "answer": "The result is one.\n#### 1",
        }
        raw = (json.dumps(source_row, ensure_ascii=False) + "\n").encode("utf-8")
        rows, stats = convert_split(raw, "train")
        self.assertEqual(len(rows), 1)
        self.assertEqual(stats["invalid_rows_removed"], 0)
        self.assertIn("\u2028", rows[0]["prompt"])


class FullWeightTrainingTests(unittest.TestCase):
    def test_default_deny_blocks_before_any_optimizer_authorization(self):
        approval = valid_approval()
        approval["approved"] = False
        with self.assertRaisesRegex(PermissionError, "not approved"):
            validate_full_weight_authorization(
                approval,
                train_sha256="train",
                validation_sha256="validation",
                tokenizer_vocab_sha256="tokenizer",
                requested_steps=1,
            )

    def test_exact_full_weight_scope_and_distinct_reviewers_required(self):
        approval = valid_approval()
        approval["independent_reviewers"][1]["reviewer_id"] = "reviewer-a"
        with self.assertRaisesRegex(PermissionError, "distinct"):
            validate_full_weight_authorization(
                approval,
                train_sha256="train",
                validation_sha256="validation",
                tokenizer_vocab_sha256="tokenizer",
                requested_steps=1,
            )

    def test_full_weight_approval_must_match_all_exact_hashes(self):
        approval = valid_approval()
        with self.assertRaisesRegex(PermissionError, "train_sha256"):
            validate_full_weight_authorization(
                approval,
                train_sha256="wrong",
                validation_sha256="validation",
                tokenizer_vocab_sha256="tokenizer",
                requested_steps=1,
            )

    def test_validation_must_be_held_out(self):
        approval = valid_approval()
        approval["validation_held_out"] = False
        with self.assertRaisesRegex(PermissionError, "held out"):
            validate_full_weight_authorization(
                approval,
                train_sha256="train",
                validation_sha256="validation",
                tokenizer_vocab_sha256="tokenizer",
                requested_steps=1,
            )

    def test_requested_steps_cannot_exceed_approved_ceiling(self):
        with self.assertRaisesRegex(PermissionError, "ceiling"):
            validate_full_weight_authorization(
                valid_approval(),
                train_sha256="train",
                validation_sha256="validation",
                tokenizer_vocab_sha256="tokenizer",
                requested_steps=11,
            )

    def test_unfreezes_every_dense_parameter_and_no_adapter(self):
        model = FakeBackbone()
        audit = enable_full_dense_training(model)
        self.assertEqual(audit["trainable_parameters"], audit["total_parameters"])
        self.assertTrue(all(p.requires_grad for p in model.parameters()))

    def test_forbidden_adapter_parameter_is_rejected(self):
        model = FakeBackbone()
        model.lora_sidecar = nn.Linear(4, 4)
        with self.assertRaisesRegex(RuntimeError, "adapter/Expert/router"):
            enable_full_dense_training(model)

    def test_gradient_checkpointing_disables_kv_cache(self):
        backbone = FakeBackbone()
        backbone.model = FakeDhirCore()
        enable_gradient_checkpointing(backbone)
        self.assertTrue(backbone.model.gradient_checkpointing)
        self.assertFalse(backbone.model.config.use_cache)


    def test_gradient_checkpointing_uses_core_config_when_wrapper_has_none(self):
        backbone = FakeBackbone()
        backbone.model = FakeDhirCore()
        enable_gradient_checkpointing(backbone)
        self.assertTrue(backbone.model.gradient_checkpointing)
        self.assertFalse(backbone.model.config.use_cache)

    def test_full_dense_training_step_updates_all_toy_parameters(self):
        class TinyCausalLM(nn.Module):
            def __init__(self):
                super().__init__()
                self.embedding = nn.Embedding(16, 8)
                self.projection = nn.Linear(8, 16)

            def forward(self, input_ids, attention_mask=None, labels=None, use_cache=False):
                logits = self.projection(self.embedding(input_ids))
                loss = nn.functional.cross_entropy(
                    logits[:, :-1, :].reshape(-1, 16),
                    labels[:, 1:].reshape(-1),
                    ignore_index=-100,
                )
                return type("Output", (), {"loss": loss})()

        from full_weight_training import training_step
        model = TinyCausalLM()
        for parameter in model.parameters():
            parameter.requires_grad_(True)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        before = [parameter.detach().clone() for parameter in model.parameters()]
        batch = {
            "input_ids": torch.tensor([[1, 2, 3, 4]], dtype=torch.long),
            "attention_mask": torch.ones((1, 4), dtype=torch.long),
            "labels": torch.tensor([[-100, 2, 3, 4]], dtype=torch.long),
        }
        loss = training_step(model, optimizer, batch)
        self.assertTrue(torch.isfinite(torch.tensor(loss)))
        self.assertTrue(all(parameter.grad is not None for parameter in model.parameters()))
        self.assertTrue(any(not torch.equal(old, new) for old, new in zip(before, model.parameters())))

    def test_optimizer_resume_restores_step_cursor_and_state(self):
        from full_weight_training import restore_optimizer_state
        model = nn.Linear(3, 2)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        x = torch.ones((2, 3))
        loss = model(x).square().mean()
        loss.backward()
        optimizer.step()
        expected = {"dataset_id": "test-dataset", "approval_id": "test-approval"}
        state = {
            "metadata": expected,
            "steps_completed": 7,
            "optimizer_state_dict": optimizer.state_dict(),
            "torch_rng_state": torch.get_rng_state(),
        }
        second_model = nn.Linear(3, 2)
        second_optimizer = torch.optim.AdamW(second_model.parameters(), lr=1e-3)
        steps = restore_optimizer_state(second_optimizer, state, expected_metadata=expected)
        self.assertEqual(steps, 7)
        self.assertTrue(second_optimizer.state)


    def test_synthetic_adafactor_step_updates_toy_weights_without_checkpoint(self):
        from full_weight_training import run_synthetic_optimizer_smoke

        class TinyCausalLM(nn.Module):
            def __init__(self):
                super().__init__()
                self.embedding = nn.Embedding(16, 8)
                self.projection = nn.Linear(8, 16)

            def forward(self, input_ids, attention_mask=None, labels=None, use_cache=False):
                logits = self.projection(self.embedding(input_ids))
                loss = nn.functional.cross_entropy(
                    logits[:, :-1, :].reshape(-1, 16),
                    labels[:, 1:].reshape(-1),
                    ignore_index=-100,
                )
                return type("Output", (), {"loss": loss})()

        model = TinyCausalLM()
        result = run_synthetic_optimizer_smoke(
            model,
            input_ids=torch.tensor([[1, 2, 3, 4]], dtype=torch.long),
        )
        self.assertEqual(result["status"], "SYNTHETIC_ADAFACTOR_STEP_PASSED")
        self.assertEqual(result["optimizer_steps"], 1)
        self.assertTrue(result["gradient_coverage_complete"])
        self.assertTrue(result["probe_weight_changed"])
        self.assertFalse(result["checkpoint_written"])
        self.assertEqual(result["dataset_rows_used"], 0)

    def test_synthetic_optimizer_smoke_rejects_frozen_parameter(self):
        from full_weight_training import run_synthetic_optimizer_smoke
        model = nn.Linear(4, 4)
        model.weight.requires_grad_(False)
        with self.assertRaisesRegex(RuntimeError, "every dense parameter"):
            run_synthetic_optimizer_smoke(
                model,
                input_ids=torch.tensor([[1, 2, 3]], dtype=torch.long),
            )




class GSM8KOneStepPilotApprovalTests(unittest.TestCase):
    def pilot_approval(self):
        return {
            "approved": True,
            "approval_scope": "internal_research_full_base_weight_one_step_pilot",
            "dataset_id": DATASET_ID,
            "base_model_id": DEFAULT_MODEL_ID,
            "base_model_revision": BASE_REVISION,
            "architecture_version": ARCHITECTURE_VERSION,
            "validation_held_out": True,
            "internal_training_allowed": True,
            "commercial_training_allowed": False,
            "public_redistribution_allowed": False,
            "maximum_optimizer_steps": 1,
            "approval_id": "neurocore-gsm8k-mit-internal-pilot-20261220",
            "independent_reviewers": [],
            "content_hashes": {
                "train_sha256": "runtime_manifest_required",
                "validation_sha256": "runtime_manifest_required",
                "tokenizer_vocab_sha256": "runtime_manifest_required",
            },
            "dataset_source": {
                "repository": "openai/grade-school-math",
                "revision": "3101c7d5072418e28b9008a6636bde82a006892c",
                "license": "MIT",
                "attribution_required": True,
            },
            "automated_checks": {
                "pinned_source_revision": True,
                "permissive_license_source_file_checked_at_import": True,
                "train_test_split_separated": True,
                "question_deduplication": True,
                "calculator_annotation_arithmetic_validation": True,
                "normalized_question_cross_split_leakage_check": True,
                "sha256_manifest": True,
            },
        }

    def validate(self, approval=None, steps=1):
        return validate_full_weight_authorization(
            approval or self.pilot_approval(),
            train_sha256="a" * 64,
            validation_sha256="b" * 64,
            tokenizer_vocab_sha256="c" * 64,
            requested_steps=steps,
        )

    def test_valid_mit_pilot_approval_accepts_exactly_one_step(self):
        result = self.validate()
        self.assertEqual(result["reviewer_count"], 0)
        self.assertEqual(result["approved_maximum_optimizer_steps"], 1)
        self.assertEqual(
            result["approval_scope"],
            "internal_research_full_base_weight_one_step_pilot",
        )

    def test_pilot_rejects_more_than_one_step(self):
        with self.assertRaisesRegex(PermissionError, "exceed the approved ceiling"):
            self.validate(steps=2)

    def test_pilot_rejects_fabricated_human_reviewers(self):
        approval = self.pilot_approval()
        approval["independent_reviewers"] = [{"reviewer_id": "invented-reviewer"}]
        with self.assertRaisesRegex(PermissionError, "must not invent"):
            self.validate(approval=approval)

    def test_pilot_rejects_wrong_dataset_revision_or_license(self):
        for field, value in (
            ("revision", "main"),
            ("license", "unknown"),
        ):
            approval = self.pilot_approval()
            approval["dataset_source"][field] = value
            with self.assertRaises(PermissionError):
                self.validate(approval=approval)

    def test_pilot_requires_every_automated_provenance_check(self):
        approval = self.pilot_approval()
        approval["automated_checks"]["sha256_manifest"] = False
        with self.assertRaisesRegex(PermissionError, "automated provenance"):
            self.validate(approval=approval)

    def test_pilot_rejects_commercial_or_public_redistribution(self):
        approval = self.pilot_approval()
        approval["commercial_training_allowed"] = True
        with self.assertRaisesRegex(PermissionError, "commercial training"):
            self.validate(approval=approval)

if __name__ == "__main__":
    unittest.main(verbosity=2)
