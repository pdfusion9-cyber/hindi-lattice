from __future__ import annotations

import unittest
import torch
from torch import nn

from full_weight_training import (
    enable_full_dense_training,
    enable_gradient_checkpointing,
    validate_full_weight_authorization,
)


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
        "dataset_id": "neurocore_advanced_reasoning_candidate_v3",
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


if __name__ == "__main__":
    unittest.main(verbosity=2)
