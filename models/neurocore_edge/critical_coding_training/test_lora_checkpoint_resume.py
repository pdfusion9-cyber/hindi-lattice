"""Tests for atomic LoRA + optimizer checkpoint save/reload and resume."""
import tempfile
import unittest
from pathlib import Path

import torch

from lora_checkpoint import (
    load_lora_training_checkpoint,
    save_lora_training_checkpoint,
)


class LoraCheckpointTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(20270102)

    def test_adapter_and_optimizer_resume_exactly(self):
        model = torch.nn.Sequential(torch.nn.Linear(5, 8), torch.nn.Tanh(), torch.nn.Linear(8, 3))
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
        x = torch.arange(20, dtype=torch.float32).reshape(4, 5) / 10
        y = torch.tensor([[1., 0., 0.], [0., 1., 0.], [0., 0., 1.], [1., 0., 0.]])

        optimizer.zero_grad(set_to_none=True)
        loss = torch.nn.functional.mse_loss(model(x), y)
        loss.backward()
        optimizer.step()

        expected_state = {
            name: value.detach().cpu().contiguous().clone()
            for name, value in model.state_dict().items()
        }
        metadata = {
            "base_model_id": "unit-test-tiny-model",
            "base_model_revision": "fixed-test-revision",
            "architecture_version": "checkpoint-unit-test-v1",
            "train_sha256": "a" * 64,
            "validation_sha256": "b" * 64,
            "tokenizer_vocab_sha256": "c" * 64,
            "seed": 20270102,
            "learning_rate": 0.003,
            "loss_token_budget": 64,
            "lora_rank": 2,
            "global_step": 1,
            "epoch": 0,
            "next_row_index": 1,
        }

        with tempfile.TemporaryDirectory() as tmp:
            checkpoint_root = Path(tmp) / "checkpoints"
            save_lora_training_checkpoint(
                checkpoint_root,
                adapter_state=expected_state,
                optimizer_state=optimizer.state_dict(),
                metadata=metadata,
            )
            restored = load_lora_training_checkpoint(
                checkpoint_root,
                expected_metadata={
                    "base_model_revision": "fixed-test-revision",
                    "train_sha256": "a" * 64,
                    "tokenizer_vocab_sha256": "c" * 64,
                },
            )

            reloaded = torch.nn.Sequential(
                torch.nn.Linear(5, 8), torch.nn.Tanh(), torch.nn.Linear(8, 3)
            )
            reloaded.load_state_dict(restored["adapter_state"], strict=True)
            reloaded_optimizer = torch.optim.AdamW(reloaded.parameters(), lr=0.003)
            reloaded_optimizer.load_state_dict(restored["optimizer_state"])

            for name, value in reloaded.state_dict().items():
                self.assertTrue(torch.equal(expected_state[name], value), name)

            # Identical next update proves optimizer moments and parameter state resume.
            for candidate, candidate_optimizer in (
                (model, optimizer), (reloaded, reloaded_optimizer)
            ):
                candidate_optimizer.zero_grad(set_to_none=True)
                next_loss = torch.nn.functional.mse_loss(candidate(x), y)
                next_loss.backward()
                candidate_optimizer.step()

            for (name_a, value_a), (name_b, value_b) in zip(
                model.state_dict().items(), reloaded.state_dict().items()
            ):
                self.assertEqual(name_a, name_b)
                self.assertTrue(torch.equal(value_a, value_b), name_a)

    def test_provenance_mismatch_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = torch.nn.Linear(2, 2)
            optimizer = torch.optim.AdamW(model.parameters())
            save_lora_training_checkpoint(
                tmp,
                adapter_state=model.state_dict(),
                optimizer_state=optimizer.state_dict(),
                metadata={"global_step": 0, "base_model_revision": "revision-A"},
            )
            with self.assertRaisesRegex(ValueError, "provenance mismatch"):
                load_lora_training_checkpoint(
                    tmp, expected_metadata={"base_model_revision": "revision-B"}
                )

    def test_tampered_optimizer_is_detected(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = torch.nn.Linear(2, 2)
            optimizer = torch.optim.AdamW(model.parameters())
            generation = save_lora_training_checkpoint(
                tmp,
                adapter_state=model.state_dict(),
                optimizer_state=optimizer.state_dict(),
                metadata={"global_step": 0},
            )
            with (generation / "optimizer.pt").open("ab") as stream:
                stream.write(b"tamper")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                load_lora_training_checkpoint(tmp)


if __name__ == "__main__":
    unittest.main(verbosity=2)
