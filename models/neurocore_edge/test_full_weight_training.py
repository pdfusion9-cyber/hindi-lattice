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
        self.assertFalse(backbone.config.use_cache if hasattr(backbone, "config") else True)
        self.assertFalse(backbone.model.config.use_cache)


if __name__ == "__main__":
    unittest.main(verbosity=2)
