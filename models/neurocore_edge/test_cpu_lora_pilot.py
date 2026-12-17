import json
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn as nn
from unittest import mock

from cpu_lora_pilot import LoRALinear, attach_lora, load_jsonl, validate_manifest_counts, select_training_rows, run_pilot

class CpuLoraPilotTests(unittest.TestCase):
    def test_lora_is_initially_identity_and_freezes_base(self):
        base = nn.Linear(5, 4, bias=False)
        layer = LoRALinear(base, rank=2, alpha=4.0)
        x = torch.randn(3, 5)
        self.assertTrue(torch.allclose(layer(x), base(x), atol=1e-6))
        self.assertFalse(any(p.requires_grad for p in layer.base.parameters()))
        self.assertTrue(layer.lora_A.requires_grad)
        self.assertTrue(layer.lora_B.requires_grad)

    def test_lora_parameters_receive_gradients(self):
        base = nn.Linear(5, 4, bias=False)
        layer = LoRALinear(base, rank=2, alpha=2.0)
        with torch.no_grad():
            layer.lora_B.fill_(0.1)
        layer(torch.randn(2, 5)).sum().backward()
        self.assertIsNotNone(layer.lora_A.grad)
        self.assertIsNotNone(layer.lora_B.grad)
        self.assertGreater(float(layer.lora_B.grad.abs().sum()), 0.0)

    def test_attach_lora_targets_only_last_layers_q_and_v(self):
        class Attention(nn.Module):
            def __init__(self):
                super().__init__()
                self.q_proj = nn.Linear(4, 4, bias=False)
                self.v_proj = nn.Linear(4, 4, bias=False)
                self.k_proj = nn.Linear(4, 4, bias=False)
        class Block(nn.Module):
            def __init__(self):
                super().__init__()
                self.self_attn = Attention()
        class Backbone(nn.Module):
            def __init__(self):
                super().__init__()
                self.model = nn.Module()
                self.model.layers = nn.ModuleList([Block(), Block(), Block()])
        backbone = Backbone()
        names = attach_lora(backbone, rank=2, last_layers=2)
        self.assertEqual(len(names), 4)
        self.assertIsInstance(backbone.model.layers[-1].self_attn.q_proj, LoRALinear)
        self.assertIsInstance(backbone.model.layers[-2].self_attn.v_proj, LoRALinear)
        self.assertIsInstance(backbone.model.layers[0].self_attn.q_proj, nn.Linear)
        self.assertFalse(backbone.model.layers[0].self_attn.q_proj.weight.requires_grad)

    def test_repository_dataset_matches_manifest_counts(self):
        data_dir = Path(__file__).parent / "reasoning_sft_cpu_pilot"
        manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
        train_rows = load_jsonl(data_dir / "train.jsonl")
        validation_rows = load_jsonl(data_dir / "validation.jsonl")
        validate_manifest_counts(manifest, train_rows, validation_rows)

    def test_manifest_count_mismatch_is_rejected(self):
        data_dir = Path(__file__).parent / "reasoning_sft_cpu_pilot"
        manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
        train_rows = load_jsonl(data_dir / "train.jsonl")
        validation_rows = load_jsonl(data_dir / "validation.jsonl")
        manifest["train_rows"] += 1
        with self.assertRaisesRegex(ValueError, "row counts"):
            validate_manifest_counts(manifest, train_rows, validation_rows)

    def test_balanced_sampler_selects_unique_bilingual_scenarios(self):
        rows = []
        for i in range(12):
            for lang in ("hi", "en"):
                rows.append({"id": f"s{i}_{lang}", "scenario_id": f"s{i}", "task": f"task{i % 4}", "language": lang})
        selected = select_training_rows(rows, max_steps=8, seed=7)
        self.assertEqual(len(selected), 8)
        self.assertEqual(len({r["scenario_id"] for r in selected}), 4)
        self.assertEqual(sum(r["language"] == "hi" for r in selected), 4)
        self.assertEqual(sum(r["language"] == "en" for r in selected), 4)

    def test_sampler_is_deterministic_and_uses_more_than_first_rows(self):
        rows = []
        for i in range(12):
            for lang in ("hi", "en"):
                rows.append({"id": f"s{i}_{lang}", "scenario_id": f"s{i}", "task": f"task{i % 3}", "language": lang})
        first = select_training_rows(rows, max_steps=10, seed=42)
        second = select_training_rows(rows, max_steps=10, seed=42)
        self.assertEqual([r["id"] for r in first], [r["id"] for r in second])
        self.assertNotEqual({r["id"] for r in first}, {r["id"] for r in rows[:10]})

    def test_unapproved_candidate_is_blocked_before_model_load(self):
        source = Path(__file__).parent / "reasoning_sft_candidate_v2"
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "candidate"
            target.mkdir()
            for name in ("manifest.json", "train.jsonl", "validation.jsonl"):
                (target / name).write_bytes((source / name).read_bytes())
            manifest = json.loads((target / "manifest.json").read_text(encoding="utf-8"))
            manifest["permissions"]["cpu_mechanics_pilot_only"] = True
            (target / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            with mock.patch("cpu_lora_pilot.Dhir2BNeuroCore.import_pretrained") as loader:
                with self.assertRaisesRegex(PermissionError, "independent human review"):
                    run_pilot(data_dir=target, output_dir=Path(tmp) / "out", max_steps=20)
                loader.assert_not_called()

    def test_cached_tail_loss_and_lora_gradients_match_full_dhir_forward(self):
        import copy
        from dhir_vendor.configuration_dhir import DhirConfig
        from dhir_vendor.modeling_dhir import DhirForCausalLM
        from cpu_lora_pilot import prepare_prefix_cache, cached_completion_loss

        config = DhirConfig(
            vocab_size=64, hidden_size=32, intermediate_size=64,
            num_hidden_layers=4, num_attention_heads=4,
            num_key_value_heads=2, head_dim=8,
            max_position_embeddings=32, rope_theta=10000.0,
            tie_word_embeddings=True,
        )
        torch.manual_seed(314159)
        source = DhirForCausalLM(config).eval()
        full = copy.deepcopy(source)
        cached_model = copy.deepcopy(source)
        torch.manual_seed(2718)
        attach_lora(full, rank=2, last_layers=2)
        torch.manual_seed(2718)
        attach_lora(cached_model, rank=2, last_layers=2)
        input_ids = torch.tensor([[2, 4, 6, 8, 10, 12, 14, 16, 18]])
        labels = input_ids.clone()
        labels[:, :4] = -100
        batch = {
            "input_ids": input_ids,
            "attention_mask": torch.ones_like(input_ids),
            "labels": labels,
        }
        full_loss = full(
            input_ids=input_ids, attention_mask=batch["attention_mask"],
            labels=labels, use_cache=False,
        ).loss
        full_loss.backward()
        cached = prepare_prefix_cache(cached_model, batch, prefix_layers=2)
        fast_loss = cached_completion_loss(
            cached_model, cached, prefix_layers=2
        )
        fast_loss.backward()
        self.assertTrue(torch.allclose(full_loss, fast_loss, atol=1e-6, rtol=1e-5))
        full_grads = {
            name: param.grad for name, param in full.named_parameters()
            if param.requires_grad
        }
        fast_grads = {
            name: param.grad for name, param in cached_model.named_parameters()
            if param.requires_grad
        }
        self.assertEqual(set(full_grads), set(fast_grads))
        for name in full_grads:
            self.assertTrue(
                torch.allclose(full_grads[name], fast_grads[name], atol=1e-6, rtol=1e-5),
                msg=f"cached-tail gradient mismatch: {name}",
            )

    def test_jsonl_loader_rejects_duplicate_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rows.jsonl"
            row = {"id":"same","language":"en","task":"logic","prompt":"p","response":"r"}
            path.write_text(json.dumps(row)+"\n"+json.dumps(row)+"\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_jsonl(path)

if __name__ == "__main__":
    unittest.main()
