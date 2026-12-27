from __future__ import annotations
import math
import unittest
from neurocore_kimi_93_layer_attnres_real_smoke import (
    BLOCK_LAYERS, DSA_LAYERS, KDA_LAYERS, MOE_LAYERS, FINAL_LAYER_INDEX,
    attention_family_for_layer,
)
from neurocore_kimi_decoder_block_residual import (
    KimiDecoderBlockResidualRuntime,
    KimiDecoderLayerResidualWeights,
    KimiDecoderResidualState,
)

class Kimi93LayerPlanTests(unittest.TestCase):
    def test_exact_93_layer_coverage(self):
        self.assertEqual(BLOCK_LAYERS, tuple(range(93)))
        self.assertEqual(DSA_LAYERS, tuple(range(3, 92, 4)) + (92,))
        self.assertEqual(len(DSA_LAYERS), 24)
        self.assertEqual(len(set(DSA_LAYERS)), 24)
        self.assertEqual(len(KDA_LAYERS), 69)
        self.assertNotIn(92, KDA_LAYERS)
        self.assertTrue(set(KDA_LAYERS).isdisjoint(DSA_LAYERS))
        self.assertEqual(set(KDA_LAYERS) | set(DSA_LAYERS), set(range(93)))

    def test_attention_family_matches_map_and_final_layer_92(self):
        for layer in DSA_LAYERS:
            self.assertEqual(attention_family_for_layer(layer), "DSA_MLA")
        for layer in KDA_LAYERS:
            self.assertEqual(attention_family_for_layer(layer), "KDA")

    def test_moe_paths_cover_layers_1_through_92(self):
        self.assertEqual(MOE_LAYERS, tuple(range(1, 93)))
        self.assertIsNone(FINAL_LAYER_INDEX)
        self.assertNotIn(0, MOE_LAYERS)

    def test_eight_attnres_blocks_chain_layers_0_through_92(self):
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
        for layer in range(93):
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
            if layer == 72:
                self.assertEqual(result["block_residual_anchor_count"], 7)
            if layer == 83:
                self.assertEqual(result["block_residual_anchor_count"], 7)
            if layer == 84:
                self.assertEqual(result["block_residual_anchor_count"], 8)
            if layer == 92:
                self.assertEqual(result["block_residual_anchor_count"], 8)
        self.assertEqual(state.next_layer_index, 93)
        self.assertEqual(len(state.block_residual), 8)
        self.assertEqual(len(pending), 1)
        self.assertEqual(len(pending[0]), hidden_size)
        self.assertTrue(all(math.isfinite(value) for value in pending[0]))

    def test_out_of_span_layers_rejected(self):
        with self.assertRaises(ValueError):
            attention_family_for_layer(93)
        with self.assertRaises(ValueError):
            attention_family_for_layer(-1)

if __name__ == "__main__":
    unittest.main()
