import tempfile
import unittest
from pathlib import Path

import torch

from neurocore_noexperts_self_correction_train import (
    MAX_APPROVED_STEPS,
    adapter_state,
    restore_checkpoint,
    validate_approval,
)


def make_lora_fixture():
    """Mirror the production LoRALinear parameter naming/layout."""
    backbone = torch.nn.Module()
    backbone.layer = torch.nn.Module()
    backbone.layer.q_proj = torch.nn.Module()
    backbone.layer.q_proj.base = torch.nn.Linear(2, 2)
    for parameter in backbone.layer.q_proj.base.parameters():
        parameter.requires_grad_(False)
    backbone.layer.q_proj.lora_A = torch.nn.Parameter(torch.ones(2, 2))
    backbone.layer.q_proj.lora_B = torch.nn.Parameter(torch.ones(2, 2))
    return backbone


class ApprovalGateTests(unittest.TestCase):
    def base_approval(self):
        return {
            "datasets": [{
                "expert_id": 16,
                "dataset_id": "local/neurocore_synthetic_sft/expert16_self_correction",
                "revision": "e1b7824cccdc32004f4cfcd5acf91a2c76acfec9",
                "approved": True,
                "internal_research_allowed": True,
                "pii_reviewed": True,
                "consent_reviewed": True,
                "schema_reviewed": True,
                "split_reviewed": True,
                "approval_scope": "internal_research_only",
                "max_approved_steps": 100,
                "commercial_training_allowed": False,
                "public_redistribution_allowed": False,
                "train_split": "models/neurocore_edge/synthetic_sft/expert16_self_correction_train.jsonl",
                "validation_split": "models/neurocore_edge/synthetic_sft/expert16_self_correction_validation.jsonl",
            }],
            "approved_training_artifacts": [{
                "stage": "dhir2b_expert",
                "expert_id": 16,
                "dataset_id": "local/neurocore_synthetic_sft/expert16_self_correction",
                "dataset_revision": "e1b7824cccdc32004f4cfcd5acf91a2c76acfec9",
                "sha256": "ce148fd31b2850b18f0b398dd55cda12f30a33844b315c98dc8a16847ed23e66",
                "approved": True,
                "approval_scope": "internal_research_only",
                "commercial_training_allowed": False,
                "public_redistribution_allowed": False,
                "approval_id": "unit-test-approval",
                "reviewer": "unit-test",
                "reviewed_at": "2026-12-19",
            }],
            "approved_tokenizers": [{
                "sha256": "84dba4df7e54dddadd907939abbee248b181753ae97523a5407b48db7eabf990",
                "approved": True,
                "approval_scope": "internal_research_only",
                "commercial_training_allowed": False,
                "public_redistribution_allowed": False,
                "approval_id": "unit-test-tokenizer",
                "reviewer": "unit-test",
                "reviewed_at": "2026-12-19",
            }],
        }

    def test_approved_exact_dataset_and_steps_pass(self):
        approval = self.base_approval()
        record = validate_approval(
            approval,
            train_sha256=approval["approved_training_artifacts"][0]["sha256"],
            requested_total_steps=MAX_APPROVED_STEPS,
        )
        self.assertEqual(record["expert_id"], 16)

    def test_over_100_steps_refused(self):
        approval = self.base_approval()
        with self.assertRaises(PermissionError):
            validate_approval(
                approval,
                train_sha256=approval["approved_training_artifacts"][0]["sha256"],
                requested_total_steps=101,
            )

    def test_wrong_hash_refused(self):
        approval = self.base_approval()
        with self.assertRaises(PermissionError):
            validate_approval(
                approval, train_sha256="0" * 64, requested_total_steps=20
            )

    def test_missing_tokenizer_approval_refused(self):
        approval = self.base_approval()
        approval["approved_tokenizers"][0]["approved"] = False
        with self.assertRaises(PermissionError):
            validate_approval(
                approval,
                train_sha256=approval["approved_training_artifacts"][0]["sha256"],
                requested_total_steps=20,
            )

    def test_commercial_permission_refused(self):
        approval = self.base_approval()
        approval["datasets"][0]["commercial_training_allowed"] = True
        with self.assertRaises(PermissionError):
            validate_approval(
                approval,
                train_sha256=approval["approved_training_artifacts"][0]["sha256"],
                requested_total_steps=20,
            )


class CheckpointGuardTests(unittest.TestCase):
    def make_checkpoint(self, module, optimizer, *, steps=3):
        return {
            "architecture_version": "0.5.0-dhir-native-noexperts",
            "train_sha256": "abc",
            "steps_completed": steps,
            "data_cursor": steps,
            "adapter_state_dict": adapter_state(module),
            "optimizer_state_dict": optimizer.state_dict(),
            "torch_rng_state": torch.get_rng_state(),
        }

    def test_adapter_state_contains_only_nested_lora_parameters(self):
        module = make_lora_fixture()
        state = adapter_state(module)
        self.assertEqual(set(state), {
            "layer.q_proj.lora_A",
            "layer.q_proj.lora_B",
        })

    def test_resume_rejects_provenance_mismatch(self):
        module = make_lora_fixture()
        optimizer = torch.optim.AdamW(
            [p for p in module.parameters() if p.requires_grad], lr=1e-3
        )
        checkpoint = self.make_checkpoint(module, optimizer, steps=2)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.pt"
            torch.save(checkpoint, path)
            with self.assertRaises(ValueError):
                restore_checkpoint(
                    path,
                    backbone=module,
                    optimizer=optimizer,
                    expected={"architecture_version": "different"},
                )

    def test_resume_restores_step_and_cursor(self):
        module = make_lora_fixture()
        optimizer = torch.optim.AdamW(
            [p for p in module.parameters() if p.requires_grad], lr=1e-3
        )
        checkpoint = self.make_checkpoint(module, optimizer, steps=3)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.pt"
            torch.save(checkpoint, path)
            completed = restore_checkpoint(
                path,
                backbone=module,
                optimizer=optimizer,
                expected={
                    "architecture_version": "0.5.0-dhir-native-noexperts",
                    "train_sha256": "abc",
                },
            )
            self.assertEqual(completed, 3)


if __name__ == "__main__":
    unittest.main()
