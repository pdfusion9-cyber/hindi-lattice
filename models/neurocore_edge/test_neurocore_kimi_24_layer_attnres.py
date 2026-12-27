from __future__ import annotations
import math
import unittest
from neurocore_kimi_24_layer_attnres_real_smoke import (
    BLOCK_LAYERS, DSA_LAYERS, KDA_LAYERS, MOE_LAYERS,
    attention_family_for_layer,
)
from neurocore_kimi_decoder_block_residual import (
    KimiDecoderBlockResidualRuntime,
    KimiDecoderLayerResidualWeights,
    KimiDecoderResidualState,
)

class Kimi24LayerPlanTests(unittest.TestCase):
    def test_exact_24_layer_coverage(self):
        self.assertEqual(BLOCK_LAYERS, tuple(range(24)))
        self.assertEqual(DSA_LAYERS, (3, 7, 11, 15, 19, 23))
        self.assertEqual(len(KDA_LAYERS), 18)
        self.assertEqual(set(KDA_LAYERS).isdisjoint(DSA_LAYERS), True)
        self.assertEqual(set(KDA_LAYERS) | set(DSA_LAYERS), set(range(24)))

    def test_attention_family_at_each_four_layer_pattern(self):
        for layer in (3, 7, 11, 15, 19, 23):
            self.assertEqual(attention_family_for_layer(layer), "DSA_MLA")
        for layer in (0, 1, 2, 4, 12, 13, 14, 16, 17, 18, 20, 21, 22):
            self.assertEqual(attention_family_for_layer(layer), "KDA")

    def test_moe_paths_cover_layers_1_through_23(self):
        self.assertEqual(MOE_LAYERS, tuple(range(1, 24)))
        self.assertNotIn(0, MOE_LAYERS)


    def test_two_attnres_blocks_chain_layers_0_through_23(self):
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
        for layer in range(24):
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
            self.assertEqual(result["layer_index"], layer)
            pending = result["pending_mlp_delta"]
            if layer == 11:
                self.assertEqual(result["block_residual_anchor_count"], 1)
                self.assertEqual(state.next_layer_index, 12)
            if layer == 12:
                self.assertEqual(result["block_residual_anchor_count"], 2)
                self.assertTrue(result["block_boundary"])
        self.assertEqual(state.next_layer_index, 24)
        self.assertEqual(len(state.block_residual), 2)
        self.assertEqual(len(pending), 1)
        self.assertEqual(len(pending[0]), hidden_size)
        self.assertTrue(all(math.isfinite(value) for value in pending[0]))

    def test_out_of_span_layers_rejected(self):
        with self.assertRaises(ValueError):
            attention_family_for_layer(24)
        with self.assertRaises(ValueError):
            attention_family_for_layer(-1)

if __name__ == "__main__":
    unittest.main()
