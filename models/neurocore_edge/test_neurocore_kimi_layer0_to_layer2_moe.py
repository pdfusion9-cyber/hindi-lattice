from __future__ import annotations

import math
import unittest

from neurocore_kimi_layer0_to_layer2_real_moe_smoke import (
    MOE_EXPERT_COUNT,
    MOE_TOP_K,
    route_topk,
    situ_glu,
    SITU_BETA,
    SITU_LINEAR_BETA,
)


class KimiThreeLayerMoeTests(unittest.TestCase):
    def test_router_is_independent_for_each_layer_input(self):
        logits_a = [0.0] * MOE_EXPERT_COUNT
        logits_b = [0.0] * MOE_EXPERT_COUNT
        bias = [0.0] * MOE_EXPERT_COUNT
        logits_a[31] = 4.0
        logits_b[512] = 4.0
        selected_a, weights_a = route_topk(logits_a, bias)
        selected_b, weights_b = route_topk(logits_b, bias)
        self.assertEqual(selected_a[0], 31)
        self.assertEqual(selected_b[0], 512)
        self.assertEqual(len(selected_a), MOE_TOP_K)
        self.assertEqual(len(selected_b), MOE_TOP_K)
        self.assertAlmostEqual(sum(weights_a), 1.0, places=14)
        self.assertAlmostEqual(sum(weights_b), 1.0, places=14)

    def test_width_generic_situ_for_all_three_mlp_widths(self):
        for width in (3072, 6144, 33792):
            gate = [[0.125] * width]
            up = [[-0.25] * width]
            output = situ_glu(
                gate, up, beta=SITU_BETA, linear_beta=SITU_LINEAR_BETA
            )
            self.assertEqual(len(output), 1)
            self.assertEqual(len(output[0]), width)
            self.assertTrue(all(math.isfinite(value) for value in output[0]))

    def test_router_bias_changes_selection_not_unbiased_mixing_scores(self):
        logits = [index / 100.0 for index in range(MOE_EXPERT_COUNT)]
        bias = [0.0] * MOE_EXPERT_COUNT
        bias[1] = 50.0
        selected, weights = route_topk(logits, bias)
        self.assertEqual(selected[0], 1)
        raw = [1.0 / (1.0 + math.exp(-logits[index])) for index in selected]
        expected = [value / sum(raw) for value in raw]
        for actual, wanted in zip(weights, expected):
            self.assertAlmostEqual(actual, wanted, places=14)


if __name__ == "__main__":
    unittest.main()
