from __future__ import annotations

import math
import unittest

from neurocore_kimi_layer0_to_layer1_real_moe_smoke import (
    MOE_EXPERT_COUNT,
    MOE_INTERMEDIATE_SIZE,
    MOE_LATENT_SIZE,
    MOE_SHARED_INTERMEDIATE_SIZE,
    MOE_TOP_K,
    SITU_BETA,
    SITU_LINEAR_BETA,
    route_topk,
    situ_glu,
)


class KimiMoeRoutingTests(unittest.TestCase):
    def test_sigmoid_router_selects_top16_with_correction_bias(self):
        logits = [0.0] * MOE_EXPERT_COUNT
        bias = [0.0] * MOE_EXPERT_COUNT
        bias[77] = 10.0
        selected, weights = route_topk(logits, bias)
        self.assertEqual(len(selected), MOE_TOP_K)
        self.assertEqual(selected[0], 77)
        self.assertEqual(set(selected), {77, *range(15)})
        self.assertAlmostEqual(sum(weights), 1.0, places=14)
        self.assertTrue(all(abs(w - 1.0 / MOE_TOP_K) < 1e-14 for w in weights))

    def test_mixing_weights_use_unbiased_sigmoid_scores(self):
        logits = [float(index) / 100.0 for index in range(MOE_EXPERT_COUNT)]
        bias = [0.0] * MOE_EXPERT_COUNT
        bias[0] = 100.0
        selected, weights = route_topk(logits, bias)
        self.assertEqual(selected[0], 0)
        scores = [1.0 / (1.0 + math.exp(-logits[i])) for i in selected]
        expected = [score / sum(scores) for score in scores]
        for actual, wanted in zip(weights, expected):
            self.assertAlmostEqual(actual, wanted, places=14)

    def test_topk_ties_have_deterministic_expert_id_order(self):
        selected, weights = route_topk([0.0] * MOE_EXPERT_COUNT, [0.0] * MOE_EXPERT_COUNT)
        self.assertEqual(selected, list(range(MOE_TOP_K)))
        self.assertEqual(weights, [1.0 / MOE_TOP_K] * MOE_TOP_K)

    def test_situ_glu_handles_dense_shared_and_routed_widths(self):
        for width in (MOE_INTERMEDIATE_SIZE, MOE_SHARED_INTERMEDIATE_SIZE, 33792):
            gate = [[0.0, 1.0, -2.0] + [0.25] * (width - 3)]
            up = [[1.0, -1.0, 2.0] + [-0.5] * (width - 3)]
            result = situ_glu(gate, up, beta=SITU_BETA, linear_beta=SITU_LINEAR_BETA)
            self.assertEqual(len(result), 1)
            self.assertEqual(len(result[0]), width)
            self.assertTrue(all(math.isfinite(x) for x in result[0]))

    def test_situ_glu_matches_reference_equation(self):
        gate = [[0.0, 1.0, -2.0]]
        up = [[1.0, -1.0, 2.0]]
        result = situ_glu(gate, up)[0]
        expected = []
        for g, u in zip(gate[0], up[0]):
            ga = SITU_BETA * math.tanh(g / SITU_BETA) / (1.0 + math.exp(-g))
            ua = SITU_LINEAR_BETA * math.tanh(u / SITU_LINEAR_BETA)
            expected.append(ga * ua)
        for actual, wanted in zip(result, expected):
            self.assertAlmostEqual(actual, wanted, places=14)

    def test_routing_rejects_wrong_shapes_and_non_finite_values(self):
        with self.assertRaises(ValueError):
            route_topk([0.0], [0.0])
        with self.assertRaises(ValueError):
            route_topk([float("nan")] * MOE_EXPERT_COUNT, [0.0] * MOE_EXPERT_COUNT)

    def test_router_requires_the_pinned_top16_contract(self):
        with self.assertRaises(ValueError):
            route_topk([0.0] * MOE_EXPERT_COUNT, [0.0] * MOE_EXPERT_COUNT, top_k=8)

    def test_moe_geometry_matches_checkpoint(self):
        self.assertEqual(MOE_EXPERT_COUNT, 896)
        self.assertEqual(MOE_TOP_K, 16)
        self.assertEqual(MOE_LATENT_SIZE, 3584)
        self.assertEqual(MOE_INTERMEDIATE_SIZE, 3072)
        self.assertEqual(MOE_SHARED_INTERMEDIATE_SIZE, 6144)


if __name__ == "__main__":
    unittest.main()
