"""Synthetic CPU test for LoRA update and resumable checkpoint mechanics.

This validates the optimizer/checkpoint mechanics only; it does not load or train
Dhīr-2B weights and is not a model-quality result.
"""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn as nn
from safetensors.torch import save_file, load_file


class TinyLoRA(nn.Module):
    def __init__(self, in_features=12, out_features=9, rank=2):
        super().__init__()
        self.base = nn.Linear(in_features, out_features, bias=False)
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.a = nn.Parameter(torch.randn(rank, in_features) * 0.02)
        self.b = nn.Parameter(torch.zeros(out_features, rank))
        self.scale = 2.0 / rank

    def forward(self, x):
        return self.base(x) + (x @ self.a.T @ self.b.T) * self.scale


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class LoRACheckpointMechanics(unittest.TestCase):
    def test_one_optimizer_step_and_exact_adapter_reload(self):
        torch.manual_seed(1701)
        torch.set_num_threads(1)
        model = TinyLoRA()
        frozen_before = model.base.weight.detach().clone()
        trainable = [model.a, model.b]
        optimizer = torch.optim.AdamW(trainable, lr=1e-2)
        x = torch.randn(8, 12)
        target = torch.randn(8, 9)

        before = torch.nn.functional.mse_loss(model(x), target).item()
        optimizer.zero_grad(set_to_none=True)
        loss = torch.nn.functional.mse_loss(model(x), target)
        loss.backward()
        self.assertTrue(all(p.grad is not None for p in trainable))
        optimizer.step()
        after = torch.nn.functional.mse_loss(model(x), target).item()

        self.assertFalse(torch.equal(model.b.detach(), torch.zeros_like(model.b)))
        self.assertTrue(torch.equal(frozen_before, model.base.weight.detach()))
        self.assertTrue(torch.isfinite(torch.tensor(after)))
        self.assertNotEqual(before, after)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            adapter_path = root / "adapter.safetensors"
            optimizer_path = root / "optimizer.pt"
            report_path = root / "manifest.json"
            save_file({"a": model.a.detach().contiguous(),
                       "b": model.b.detach().contiguous()}, str(adapter_path))
            torch.save(optimizer.state_dict(), optimizer_path)
            expected = model(x).detach()

            reloaded = TinyLoRA()
            reloaded.base.load_state_dict(model.base.state_dict())
            state = load_file(str(adapter_path))
            with torch.no_grad():
                reloaded.a.copy_(state["a"])
                reloaded.b.copy_(state["b"])
            reloaded_optimizer = torch.optim.AdamW(
                [reloaded.a, reloaded.b], lr=1e-2
            )
            reloaded_optimizer.load_state_dict(torch.load(
                optimizer_path, map_location="cpu", weights_only=True
            ))
            actual = reloaded(x).detach()
            self.assertTrue(torch.equal(expected, actual))
            report = {
                "status": "PASS_SYNTHETIC_LORA_UPDATE_CHECKPOINT_RELOAD",
                "device": "cpu",
                "optimizer_steps": 1,
                "base_weights_changed": not torch.equal(
                    frozen_before, reloaded.base.weight.detach()
                ),
                "adapter_sha256": sha(adapter_path),
                "optimizer_state_restored": bool(reloaded_optimizer.state),
                "logits_identical_after_reload": torch.equal(expected, actual),
                "dhir2b_weights_loaded": False,
                "real_model_training_performed": False,
            }
            report_path.write_text(json.dumps(report, indent=2) + "\n")
            self.assertTrue(report["optimizer_state_restored"])
            self.assertTrue(report["logits_identical_after_reload"])
            self.assertFalse(report["base_weights_changed"])

    def test_base_is_frozen_and_lora_has_trainable_parameters(self):
        model = TinyLoRA()
        self.assertFalse(model.base.weight.requires_grad)
        self.assertTrue(model.a.requires_grad)
        self.assertTrue(model.b.requires_grad)


if __name__ == "__main__":
    unittest.main(verbosity=2)
