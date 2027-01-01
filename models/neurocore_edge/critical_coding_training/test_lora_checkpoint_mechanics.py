"""CPU-only LoRA/checkpoint tests using the vendored Dhīr model architecture.

The model config is intentionally tiny and randomly initialized. These tests
validate Dhīr-specific optimizer mechanics, not real Dhīr-2B training or quality.
"""
import copy
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file, load_file

from cpu_lora_pilot import attach_lora
from dhir_vendor.configuration_dhir import DhirConfig
from dhir_vendor.modeling_dhir import DhirForCausalLM


def tiny_dhir():
    config = DhirConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=32,
        rope_theta=10000.0,
        tie_word_embeddings=True,
    )
    return DhirForCausalLM(config)


def adapter_state(model):
    return {
        name: parameter.detach().cpu().contiguous().clone()
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }


class LoRACheckpointMechanics(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(1701)

    def test_one_optimizer_step_and_exact_adapter_reload(self):
        model = tiny_dhir()
        base_state = {
            name: value.detach().clone()
            for name, value in model.state_dict().items()
        }
        torch.manual_seed(2718)
        target_names = attach_lora(model, rank=2, last_layers=2)
        trainable = [p for p in model.parameters() if p.requires_grad]
        self.assertEqual(len(target_names), 4)
        self.assertEqual(len(trainable), 8)
        self.assertTrue(all(p.dtype == torch.float32 for p in trainable))

        frozen_before = {
            name: parameter.detach().clone()
            for name, parameter in model.named_parameters()
            if not parameter.requires_grad
        }
        optimizer = torch.optim.AdamW(trainable, lr=1e-2)
        input_ids = torch.tensor([[2, 4, 6, 8, 10, 12, 14, 16]], dtype=torch.long)
        labels = input_ids.clone()
        labels[:, :3] = -100
        mask = torch.ones_like(input_ids)

        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = model(
            input_ids=input_ids,
            attention_mask=mask,
            labels=labels,
            use_cache=False,
        ).loss
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(all(p.grad is not None for p in trainable))
        torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
        optimizer.step()

        current_adapter = adapter_state(model)
        self.assertTrue(any(
            not torch.equal(current_adapter[name], torch.zeros_like(current_adapter[name]))
            for name in current_adapter if name.endswith("lora_B")
        ))
        for name, before in frozen_before.items():
            self.assertTrue(torch.equal(before, dict(model.named_parameters())[name].detach()),
                            msg=f"frozen parameter changed: {name}")

        model.eval()
        with torch.no_grad():
            expected_logits = model(input_ids=input_ids, attention_mask=mask,
                                    use_cache=False).logits

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            adapter_path = root / "adapter.safetensors"
            optimizer_path = root / "optimizer.pt"
            save_file(current_adapter, str(adapter_path))
            torch.save(optimizer.state_dict(), optimizer_path)

            reloaded = tiny_dhir()
            reloaded.load_state_dict(base_state)
            torch.manual_seed(2718)
            attach_lora(reloaded, rank=2, last_layers=2)
            incoming = load_file(str(adapter_path))
            current = dict(reloaded.named_parameters())
            self.assertEqual(set(incoming), set(current_adapter))
            with torch.no_grad():
                for name, value in incoming.items():
                    current[name].copy_(value)

            reloaded_trainable = [p for p in reloaded.parameters() if p.requires_grad]
            reloaded_optimizer = torch.optim.AdamW(reloaded_trainable, lr=1e-2)
            reloaded_optimizer.load_state_dict(torch.load(
                optimizer_path, map_location="cpu", weights_only=True
            ))
            reloaded.eval()
            with torch.no_grad():
                actual_logits = reloaded(input_ids=input_ids, attention_mask=mask,
                                         use_cache=False).logits
            self.assertTrue(torch.equal(expected_logits, actual_logits))

            # Prove optimizer-state resume: one additional identical update on
            # both branches must leave the LoRA state bit-identical.
            model.train()
            reloaded.train()
            for candidate, candidate_optimizer in (
                (model, optimizer), (reloaded, reloaded_optimizer)
            ):
                candidate_optimizer.zero_grad(set_to_none=True)
                next_loss = candidate(
                    input_ids=input_ids,
                    attention_mask=mask,
                    labels=labels,
                    use_cache=False,
                ).loss
                next_loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    [p for p in candidate.parameters() if p.requires_grad], max_norm=1.0
                )
                candidate_optimizer.step()

            resumed_a = adapter_state(model)
            resumed_b = adapter_state(reloaded)
            for name in resumed_a:
                self.assertTrue(torch.equal(resumed_a[name], resumed_b[name]),
                                msg=f"optimizer resume diverged for {name}")

    def test_base_is_frozen_and_lora_targets_only_q_v_last_two_layers(self):
        model = tiny_dhir()
        targets = attach_lora(model, rank=2, last_layers=2)
        self.assertEqual(len(targets), 4)
        self.assertTrue(all(".q_proj" in name or ".v_proj" in name for name in targets))
        self.assertEqual(
            sum(1 for p in model.parameters() if p.requires_grad), 8
        )
        self.assertTrue(all(
            not p.requires_grad
            for name, p in model.named_parameters()
            if ".base." in name
        ))


if __name__ == "__main__":
    unittest.main(verbosity=2)
