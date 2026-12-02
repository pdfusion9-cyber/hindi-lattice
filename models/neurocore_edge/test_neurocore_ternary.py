import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

from neurocore_ternary import (
    NeuroCoreTernaryLinear,
    convert_dhir_backbone_to_ternary_,
    load_ternary_checkpoint,
    pack_ternary,
    quantize_linear_weight,
    save_ternary_checkpoint,
    ternary_linear_cpu,
    unpack_ternary,
)


class TinyAttention(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.q_proj = nn.Linear(width, width, bias=False)
        self.k_proj = nn.Linear(width, width, bias=False)
        self.v_proj = nn.Linear(width, width, bias=False)
        self.o_proj = nn.Linear(width, width, bias=False)


class TinyMLP(nn.Module):
    def __init__(self, width, intermediate):
        super().__init__()
        self.gate_proj = nn.Linear(width, intermediate, bias=False)
        self.up_proj = nn.Linear(width, intermediate, bias=False)
        self.down_proj = nn.Linear(intermediate, width, bias=False)


class TinyLayer(nn.Module):
    def __init__(self, width, intermediate):
        super().__init__()
        self.self_attn = TinyAttention(width)
        self.mlp = TinyMLP(width, intermediate)


class TinyBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(
            model_type="dhir", vocab_size=16, hidden_size=4,
            num_hidden_layers=28, num_attention_heads=2,
            num_key_value_heads=1, tie_word_embeddings=True,
        )
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([TinyLayer(4, 8) for _ in range(28)])
        self.embed_tokens = nn.Embedding(16, 4)
        self.norm = nn.LayerNorm(4)
        self.lm_head = nn.Linear(4, 16, bias=False)
        self.lm_head.weight = self.embed_tokens.weight


class TernaryTests(unittest.TestCase):
    def test_pack_unpack_roundtrip_with_padding(self):
        codes = torch.tensor([[-1, 0, 1, -1, 1], [0, 0, -1, 1, 0]], dtype=torch.int8)
        packed = pack_ternary(codes)
        self.assertEqual(packed.dtype, torch.uint8)
        self.assertEqual(packed.numel(), 3)
        self.assertTrue(torch.equal(unpack_ternary(packed, tuple(codes.shape)), codes))

    def test_reserved_code_rejected(self):
        with self.assertRaisesRegex(ValueError, "reserved"):
            unpack_ternary(torch.tensor([255], dtype=torch.uint8), (4, 1))

    def test_quantize_and_operator_matches_dequantized_reference(self):
        torch.manual_seed(4)
        weight = torch.randn(7, 11)
        packed, scales, _ = quantize_linear_weight(weight)
        x = torch.randn(3, 5, 11)
        actual = ternary_linear_cpu(x, packed.reshape(7, 3), scales, 7, 11)
        codes = unpack_ternary(packed, (7, 11)).float()
        expected = torch.nn.functional.linear(x, codes * scales[:, None])
        self.assertTrue(torch.allclose(actual, expected, atol=1e-5, rtol=1e-5))

    def test_linear_module_preserves_bias_and_shape(self):
        torch.manual_seed(5)
        source = nn.Linear(9, 6, bias=True)
        converted = NeuroCoreTernaryLinear.from_linear(source)
        x = torch.randn(2, 3, 9)
        self.assertEqual(converted(x).shape, (2, 3, 6))
        expected = torch.nn.functional.linear(x, converted.dequantize_weight(), converted.bias)
        self.assertTrue(torch.allclose(converted(x), expected, atol=1e-5, rtol=1e-5))

    def test_convert_all_196_dhir_projections_and_preserve_dense_state(self):
        model = TinyBackbone()
        original_embedding = model.embed_tokens.weight.detach().clone()
        original_norm = model.norm.weight.detach().clone()
        report = convert_dhir_backbone_to_ternary_(model)
        self.assertEqual(report["converted_linear_count"], 196)
        self.assertTrue(all(
            isinstance(getattr(getattr(layer, group), name), NeuroCoreTernaryLinear)
            for layer in model.model.layers
            for group, names in (
                ("self_attn", ("q_proj", "k_proj", "v_proj", "o_proj")),
                ("mlp", ("gate_proj", "up_proj", "down_proj")),
            )
            for name in names
        ))
        self.assertTrue(torch.equal(model.embed_tokens.weight, original_embedding))
        self.assertTrue(torch.equal(model.norm.weight, original_norm))
        self.assertIs(model.lm_head.weight, model.embed_tokens.weight)

    def test_full_checkpoint_save_and_reload(self):
        torch.manual_seed(9)
        source = TinyBackbone()
        report = convert_dhir_backbone_to_ternary_(source)
        probe = torch.randint(0, 16, (2, 5))
        expected = source.norm(source.embed_tokens(probe))
        with tempfile.TemporaryDirectory() as temp:
            manifest = save_ternary_checkpoint(
                source, temp, source_model_id="zenteiq-ai/Dhir-2B",
                source_revision="a" * 40, conversion_report=report,
            )
            self.assertEqual(manifest["converted_linear_count"], 196)
            self.assertEqual(manifest["package_status"], "BACKBONE_COMPLETE_TOKENIZER_NOT_INCLUDED")
            restored = TinyBackbone()
            loaded = load_ternary_checkpoint(
                restored, temp, expected_source_model_id="zenteiq-ai/Dhir-2B",
                expected_source_revision="a" * 40,
            )
            self.assertEqual(loaded["state_sha256"], manifest["state_sha256"])
            self.assertTrue(torch.equal(expected, restored.norm(restored.embed_tokens(probe))))

    def test_checkpoint_rejects_source_revision_mismatch(self):
        model = TinyBackbone()
        report = convert_dhir_backbone_to_ternary_(model)
        with tempfile.TemporaryDirectory() as temp:
            save_ternary_checkpoint(
                model, temp, source_model_id="zenteiq-ai/Dhir-2B",
                source_revision="a" * 40, conversion_report=report,
            )
            with self.assertRaisesRegex(ValueError, "revision mismatch"):
                load_ternary_checkpoint(
                    TinyBackbone(), temp, expected_source_revision="b" * 40
                )


if __name__ == "__main__":
    unittest.main()
