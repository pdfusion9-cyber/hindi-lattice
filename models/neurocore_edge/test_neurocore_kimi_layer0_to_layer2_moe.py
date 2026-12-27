from __future__ import annotations

import math
import unittest

from neurocore_kimi_layer0_to_layer2_real_moe_smoke import (
    MOE_EXPERT_COUNT,
    MOE_TOP_K,
    SITU_BETA,
    SITU_LINEAR_BETA,
    route_topk,
    situ_glu,
)


class ThreeLayerKimiMoeTests(unittest.TestCase):
    def test_independent_layer_routes_select_different_experts(self):
        logits1 = [0.0] * MOE_EXPERT_COUNT
        logits2 = [0.0] * MOE_EXPERT_COUNT
        bias = [0.0] * MOE_EXPERT_COUNT
        logits1[31] = 4.0
        logits2[512] = 4.0
        ids1, weights1 = route_topk(logits1, bias)
        ids2, weights2 = route_topk(logits2, bias)
        self.assertEqual(ids1[0], 31)
        self.assertEqual(ids2[0], 512)
        self.assertEqual(len(ids1), MOE_TOP_K)
        self.assertEqual(len(ids2), MOE_TOP_K)
        self.assertAlmostEqual(sum(weights1), 1.0, places=14)
        self.assertAlmostEqual(sum(weights2), 1.0, places=14)

    def test_correction_bias_selects_but_raw_sigmoid_scores_mix(self):
        logits = [index / 100.0 for index in range(MOE_EXPERT_COUNT)]
        bias = [0.0] * MOE_EXPERT_COUNT
        bias[1] = 50.0
        ids, weights = route_topk(logits, bias)
        self.assertEqual(ids[0], 1)
        scores = [1.0 / (1.0 + math.exp(-logits[index])) for index in ids]
        expected = [score / sum(scores) for score in scores]
        for actual, wanted in zip(weights, expected):
            self.assertAlmostEqual(actual, wanted, places=14)

    def test_width_generic_situ_glu_for_all_moe_branches(self):
        for width in (3072, 6144, 33792):
            gate = [[0.125] * width]
            up = [[-0.25] * width]
            out = situ_glu(
                gate, up, beta=SITU_BETA, linear_beta=SITU_LINEAR_BETA
            )
            self.assertEqual(len(out), 1)
            self.assertEqual(len(out[0]), width)
            self.assertTrue(all(math.isfinite(v) for v in out[0]))


if __name__ == "__main__":
    unittest.main()
