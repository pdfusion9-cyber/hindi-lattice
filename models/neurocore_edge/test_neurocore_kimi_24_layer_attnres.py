from __future__ import annotations
import unittest
from neurocore_kimi_24_layer_attnres_real_smoke import (
    BLOCK_LAYERS, DSA_LAYERS, KDA_LAYERS, MOE_LAYERS,
    attention_family_for_layer,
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

    def test_out_of_span_layers_rejected(self):
        with self.assertRaises(ValueError):
            attention_family_for_layer(24)
        with self.assertRaises(ValueError):
            attention_family_for_layer(-1)

if __name__ == "__main__":
    unittest.main()
