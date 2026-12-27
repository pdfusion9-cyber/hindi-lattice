from __future__ import annotations
import math
import unittest
from neurocore_kimi_72_layer_attnres_real_smoke import (
    BLOCK_LAYERS, DSA_LAYERS, KDA_LAYERS, MOE_LAYERS,
    attention_family_for_layer,
)
from neurocore_kimi_decoder_block_residual import (
    KimiDecoderBlockResidualRuntime,
    KimiDecoderLayerResidualWeights,
    KimiDecoderResidualState,
)

class Kimi72LayerPlanTests(unittest.TestCase):
    def test_exact_72_layer_coverage(self):
        self.assertEqual(BLOCK_LAYERS, tuple(range(72)))
        self.assertEqual(DSA_LAYERS, (3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51, 55, 59, 63, 67, 71))
        self.assertEqual(len(KDA_LAYERS), 54)
        self.assertTrue(set(KDA_LAYERS).isdisjoint(DSA_LAYERS))
        self.assertEqual(set(KDA_LAYERS) | set(DSA_LAYERS), set(range(72)))

    def test_attention_family_at_each_four_layer_pattern_over_72_layers(self):
        for layer in DSA_LAYERS:
            self.assertEqual(attention_family_for_layer(layer), "DSA_MLA")
        for layer in KDA_LAYERS:
            self.assertEqual(attention_family_for_layer(layer), "KDA")

    def test_moe_paths_cover_layers_1_through_71(self):
        self.assertEqual(MOE_LAYERS, tuple(range(1, 72)))
        self.assertNotIn(0, MOE_LAYERS)

    def test_six_attnres_blocks_chain_layers_0_through_71(self):
        hidden_size = 2
        decoder = KimiDecoderBlockResidualRuntime(
            hidden_size=hidden_size, block_size=12, layer_count=93,
        )
        state = KimiDecoderResidualState.from_embeddings([[0.25, -0.5]], hidden_size)
        weights = KimiDecoderLayerResidualWeights(
            input_norm=[1.0, 1.0],
            attention_res_norm=[1.0, 1.0],
            attention_res_projection=[0.0, 0.0],
            post_attention_norm=[1.0, 1.0],
            mlp_res_norm=[1.0, 1.0],
            mlp_res_projection=[0.0, 0.0],
        )
        pending = None
        for layer in range(72):
            def attention(rows):
                return [[0.01 * (layer + 1), -0.02 * (layer + 1)]
                        for _ in rows]
            def mlp(rows):
                return [[-0.005 * (layer + 1), 0.0075 * (layer + 1)]
                        for _ in rows]
            result = decoder.forward(
                pending, layer_index=layer, state=state, weights=weights,
                attention=attention, mlp_or_moe=mlp,
            )
            pending = result["pending_mlp_delta"]
            if layer == 11:
                self.assertEqual(result["block_residual_anchor_count"], 1)
            if layer == 12:
                self.assertEqual(result["block_residual_anchor_count"], 2)
            if layer == 23:
                self.assertEqual(result["block_residual_anchor_count"], 2)
            if layer == 24:
                self.assertEqual(result["block_residual_anchor_count"], 3)
            if layer == 35:
                self.assertEqual(result["block_residual_anchor_count"], 3)
            if layer == 36:
                self.assertEqual(result["block_residual_anchor_count"], 4)
            if layer == 47:
                self.assertEqual(result["block_residual_anchor_count"], 4)
            if layer == 48:
                self.assertEqual(result["block_residual_anchor_count"], 5)
            if layer == 59:
                self.assertEqual(result["block_residual_anchor_count"], 5)
            if layer == 60:
                self.assertEqual(result["block_residual_anchor_count"], 6)
            if layer == 71:
                self.assertEqual(result["block_residual_anchor_count"], 6)
        self.assertEqual(state.next_layer_index, 72)
        self.assertEqual(len(state.block_residual), 6)
        self.assertEqual(len(pending), 1)
        self.assertEqual(len(pending[0]), hidden_size)
        self.assertTrue(all(math.isfinite(value) for value in pending[0]))

    def test_out_of_span_layers_rejected(self):
        with self.assertRaises(ValueError):
            attention_family_for_layer(72)
        with self.assertRaises(ValueError):
            attention_family_for_layer(-1)

if __name__ == "__main__":
    unittest.main()
