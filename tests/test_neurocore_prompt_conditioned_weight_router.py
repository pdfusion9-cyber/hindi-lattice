import unittest

from neurocore_prompt_conditioned_weight_router import (
    NUM_EXPERTS,
    NUM_LAYERS,
    NUM_MOE_LAYERS,
    MOE_LAYER_IDS,
    build_layer_requests_from_gate_logits,
    build_prompt_conditioned_route,
    prompt_fingerprint,
    route_layer_from_gate_logits,
)


def scores_for(*pairs):
    scores = [-1000.0] * NUM_EXPERTS
    for expert_id, score in pairs:
        scores[expert_id] = score
    return scores


class PromptConditionedWeightRouterTests(unittest.TestCase):
    def test_routes_all_92_moe_layers_with_stable_top2_selection(self):
        logits = {
            layer: scores_for((17, 0.9 + layer / 1000), (1, 0.8), (3, 0.1))
            for layer in MOE_LAYER_IDS
        }
        trace = build_layer_requests_from_gate_logits(logits, top_k=2)
        self.assertEqual(len(trace), NUM_MOE_LAYERS)
        self.assertEqual([row["layer_index"] for row in trace], list(MOE_LAYER_IDS))
        self.assertEqual(trace[0]["layer_index"], 1)
        self.assertEqual(trace[-1]["layer_index"], 92)
        self.assertEqual(trace[0]["active_expert_ids"], [17, 1])
        self.assertEqual(trace[-1]["active_expert_ids"], [17, 1])
        self.assertTrue(all(len(row["gate_logits_sha256"]) == 64 for row in trace))

    def test_tie_breaks_by_lower_expert_id(self):
        result = route_layer_from_gate_logits(1, scores_for((9, 1.0), (3, 1.0)), 2)
        self.assertEqual(result["active_expert_ids"], [3, 9])

    def test_rejects_wrong_gate_vector_width(self):
        with self.assertRaisesRegex(ValueError, "exactly 896"):
            route_layer_from_gate_logits(1, [0.0] * 895, 2)

    def test_rejects_invalid_layer_and_top_k(self):
        with self.assertRaisesRegex(ValueError, "layer_index"):
            route_layer_from_gate_logits(93, scores_for((1, 1.0)), 1)
        with self.assertRaisesRegex(ValueError, "layer 0 is dense"):
            route_layer_from_gate_logits(0, scores_for((1, 1.0)), 1)
        with self.assertRaisesRegex(ValueError, "top_k"):
            route_layer_from_gate_logits(1, scores_for((1, 1.0)), 17)

    def test_rejects_nan_infinite_and_boolean_scores(self):
        for bad in (float("nan"), float("inf"), True):
            logits = scores_for((2, 0.5))
            logits[3] = bad
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, "must be"):
                    route_layer_from_gate_logits(1, logits, 1)

    def test_rejects_duplicate_normalized_layer_keys(self):
        with self.assertRaisesRegex(ValueError, "duplicate layer"):
            build_layer_requests_from_gate_logits(
                {"1": scores_for((1, 1.0)), 1: scores_for((2, 1.0))}, 1
            )

    def test_prompt_is_fingerprinted_not_retained(self):
        route = build_prompt_conditioned_route(
            "Solve this test prompt.",
            {1: scores_for((17, 0.9), (1, 0.8))},
            top_k=2,
        )
        self.assertEqual(route["prompt_sha256"], prompt_fingerprint("Solve this test prompt."))
        self.assertFalse(route["raw_prompt_retained"])
        self.assertNotIn("Solve this test prompt.", str(route))

    def test_rejects_non_finite_prompt_and_empty_layer_map(self):
        with self.assertRaisesRegex(ValueError, "non-empty string"):
            prompt_fingerprint("   ")
        with self.assertRaisesRegex(ValueError, "non-empty layer"):
            build_layer_requests_from_gate_logits({}, 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
