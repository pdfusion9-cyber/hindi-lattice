from __future__ import annotations

import unittest
import torch
from torch import nn

from ternary_w158 import (
    PackedTernaryEmbedding, PackedTernaryLinear, PackedTernaryWeight,
    _pack_trits_2d, _unpack_trits_2d, pack_neurocore_backbone,
    replace_backbone_with_empty_packed,
)


class FakeBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(48, 16)
        self.model.proj = nn.Linear(16, 16, bias=False)
        self.layers = nn.ModuleList([
            nn.Sequential(nn.Linear(16, 32, bias=False), nn.Linear(32, 16, bias=False))
            for _ in range(2)
        ])
        self.lm_head = nn.Linear(16, 48, bias=False)
        self.lm_head.weight = self.model.embed_tokens.weight

    def forward(self, ids):
        x = self.model.embed_tokens(ids)
        x = self.model.proj(x)
        for layer in self.layers:
            x = layer(x)
        return self.lm_head(x)


class Wrapper(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone


class TernaryPackingTests(unittest.TestCase):
    def test_five_trits_per_byte_exact_roundtrip(self):
        for cols in (1, 4, 5, 6, 31, 256, 257):
            with self.subTest(cols=cols):
                source = torch.randint(-1, 2, (9, cols), dtype=torch.int8)
                encoded = _pack_trits_2d(source)
                self.assertTrue(torch.equal(source, _unpack_trits_2d(encoded, cols)))
                self.assertEqual(encoded.dtype, torch.uint8)

    def test_invalid_ternary_value_is_rejected(self):
        with self.assertRaises(ValueError):
            _pack_trits_2d(torch.tensor([[0, 1, 2]], dtype=torch.int8))

    def test_pure_ternary_has_no_residual_tensors_and_reports_storage(self):
        source = torch.randn(17, 513)
        packed = PackedTernaryWeight.from_tensor(
            source, group_size=256, row_chunk=5, use_residuals=False
        )
        restored = packed.unpack(dtype=torch.float32)
        self.assertEqual(tuple(restored.shape), tuple(source.shape))
        self.assertIsNone(packed.residuals)
        self.assertIsNone(packed.residual_scales)
        self.assertEqual(packed.residual_bytes, 0)
        self.assertEqual(packed.residual_scale_bytes, 0)
        self.assertFalse(packed.use_residuals)
        self.assertTrue(torch.isfinite(restored).all())
        self.assertLess(packed.effective_bits_per_weight, 2.0)
        self.assertGreater(packed.effective_bits_per_weight, 1.58)

    def test_pure_ternary_embedding_lookup(self):
        source = nn.Embedding(64, 32)
        packed = PackedTernaryEmbedding.from_embedding(source, group_size=32, use_residuals=False)
        out = packed(torch.tensor([[0, 3, 63]]))
        self.assertEqual(tuple(out.shape), (1, 3, 32))
        self.assertTrue(torch.isfinite(out).all())
        self.assertIsNone(packed.packed_weight.residuals)

    def test_weight_pack_unpack_and_shape(self):
        source = torch.randn(31, 512)
        packed = PackedTernaryWeight.from_tensor(source, group_size=256, row_chunk=7)
        restored = packed.unpack(dtype=torch.float32)
        self.assertEqual(tuple(restored.shape), tuple(source.shape))
        self.assertTrue(torch.isfinite(restored).all())
        self.assertEqual(packed.packed.dtype, torch.uint8)
        self.assertEqual(packed.scales.dtype, torch.float16)
        self.assertGreater(packed.effective_bits_per_weight, 8.0)
        self.assertLess(packed.effective_bits_per_weight, 10.0)
        self.assertEqual(packed.residuals.dtype, torch.int8)
        self.assertEqual(packed.residual_scales.dtype, torch.float16)
        residual_scale = torch.repeat_interleave(
            packed.residual_scales.to(torch.float32), packed.group_size, dim=1
        )[:, :source.shape[1]]
        ternary_only = restored - packed.residuals.to(torch.float32) * residual_scale
        self.assertLess((restored - source).abs().mean(), (ternary_only - source).abs().mean())

    def test_packed_linear_streaming_matches_full_unpack_reference(self):
        source = nn.Linear(512, 37, bias=False).to(dtype=torch.bfloat16)
        packed = PackedTernaryLinear.from_linear(source, group_size=256)
        x = torch.randn(2, 5, 512, dtype=torch.bfloat16)
        out = packed(x)
        self.assertEqual(tuple(out.shape), (2, 5, 37))
        self.assertTrue(torch.isfinite(out).all())
        self.assertIsNone(packed._cached_weight)
        self.assertFalse(packed._cache_dense_weights)
        self.assertNotIn("_cached_weight", packed.state_dict())
        reference_weight = packed.packed_weight.unpack(dtype=x.dtype, device=x.device)
        reference = torch.nn.functional.linear(x, reference_weight)
        self.assertTrue(torch.allclose(out, reference, atol=1e-2, rtol=1e-2))

    def test_residual_correction_reduces_reconstruction_error(self):
        torch.manual_seed(91)
        source = torch.randn(23, 777)
        packed = PackedTernaryWeight.from_tensor(source, group_size=256, row_chunk=6)
        restored = packed.unpack(dtype=torch.float32)
        scale = torch.repeat_interleave(
            packed.residual_scales.to(torch.float32), packed.group_size, dim=1
        )[:, :source.shape[1]]
        ternary_only = restored - packed.residuals.to(torch.float32) * scale
        self.assertLess((restored - source).abs().mean(), (ternary_only - source).abs().mean())
        self.assertTrue(torch.isfinite(restored).all())

    def test_unpack_rows_matches_full_unpack(self):
        source = torch.randn(29, 513)
        packed = PackedTernaryWeight.from_tensor(source, group_size=256, row_chunk=5)
        full = packed.unpack(dtype=torch.float32)
        chunked = torch.cat([
            packed.unpack_rows(start, min(29, start + 7), dtype=torch.float32)
            for start in range(0, 29, 7)
        ], dim=0)
        self.assertTrue(torch.equal(full, chunked))

    def test_packed_embedding_row_lookup(self):
        source = nn.Embedding(64, 32)
        packed = PackedTernaryEmbedding.from_embedding(source, group_size=32)
        ids = torch.tensor([[0, 2, 63], [5, 8, 12]])
        out = packed(ids)
        self.assertEqual(tuple(out.shape), (2, 3, 32))
        self.assertTrue(torch.isfinite(out).all())

    def test_optional_dense_cache_matches_streaming_and_is_not_serialized(self):
        torch.manual_seed(123)
        source = nn.Linear(96, 41, bias=True).to(dtype=torch.bfloat16)
        packed = PackedTernaryLinear.from_linear(source, group_size=32)
        x = torch.randn(2, 3, 96, dtype=torch.bfloat16)

        streamed = packed(x)
        self.assertIsNone(packed._cached_weight)
        self.assertNotIn("_cached_weight", packed.state_dict())

        packed.enable_dense_cache(True)
        cached = packed(x)
        self.assertIsNotNone(packed._cached_weight)
        self.assertTrue(torch.allclose(streamed, cached, atol=1e-2, rtol=1e-2))
        self.assertNotIn("_cached_weight", packed.state_dict())

        packed.enable_dense_cache(False)
        self.assertIsNone(packed._cached_weight)
        uncached_again = packed(x)
        self.assertTrue(torch.allclose(streamed, uncached_again, atol=1e-2, rtol=1e-2))

    def test_backbone_pack_and_topology_reload_preserves_logits(self):
        torch.manual_seed(5)
        source = Wrapper(FakeBackbone())
        ids = torch.randint(0, 48, (2, 7))
        report = pack_neurocore_backbone(source, group_size=16, row_chunk=16)
        self.assertGreater(report["unique_matrices"], 0)
        self.assertIsInstance(source.backbone.model.embed_tokens, PackedTernaryEmbedding)
        self.assertIsInstance(source.backbone.lm_head, PackedTernaryLinear)
        self.assertIs(source.backbone.model.embed_tokens.packed_weight,
                      source.backbone.lm_head.packed_weight)
        packed_logits = source.backbone(ids)
        clone = FakeBackbone()
        replace_backbone_with_empty_packed(clone, report["module_specs"])
        clone.load_state_dict(source.backbone.state_dict(), strict=True, assign=True)
        after = clone(ids)
        self.assertTrue(torch.isfinite(packed_logits).all())
        self.assertTrue(torch.equal(packed_logits, after))


if __name__ == "__main__":
    unittest.main(verbosity=2)
