import unittest

from neurocore_kimi_hidden_state_route_trace import (
    HIDDEN_SIZE,
    MOE_LAYER_IDS,
    REAL_EMBEDDING_SEQUENCE_SOURCE,
    build_kimi_hidden_state_route_record,
    build_kimi_hidden_state_route_trace_payload,
)


class HiddenStateRouteTraceTests(unittest.TestCase):
    def _record(self, layer=1, token_index=0, token_id=42):
        logits = [float(i) / 100.0 for i in range(896)]
        bias = [0.0] * 896
        bias[895] = 0.8
        hidden = [float((i % 17) - 8) / 10.0 for i in range(HIDDEN_SIZE)]
        record = build_kimi_hidden_state_route_record(layer, hidden, logits, bias)
        return {
            **record,
            "token_index": token_index,
            "token_id": token_id,
        }

    def test_real_hidden_state_route_record_native_top16_and_top2(self):
        row = self._record()
        self.assertEqual(len(row["native_selected_expert_ids"]), 16)
        self.assertEqual(len(row["neurocore_top2_expert_ids"]), 2)
        self.assertEqual(row["neurocore_top2_expert_ids"], row["native_selected_expert_ids"][:2])
        self.assertAlmostEqual(sum(row["native_top16_route_weights"]), 1.0)
        self.assertAlmostEqual(sum(row["neurocore_top2_route_weights"]), 1.0)
        self.assertTrue(row["top2_is_truncated_native_top16"])
        self.assertNotIn("gate_logits", row)

    def test_trace_requires_complete_92_moe_layer_coverage_per_token(self):
        events = [self._record(layer=layer) for layer in MOE_LAYER_IDS]
        payload = build_kimi_hidden_state_route_trace_payload(
            events, [42], input_vector_source=REAL_EMBEDDING_SEQUENCE_SOURCE
        )
        self.assertEqual(payload["route_event_count"], 92)
        self.assertTrue(payload["all_92_moe_layers_present_for_each_token"])

    def test_trace_rejects_missing_layer(self):
        events = [self._record(layer=layer) for layer in MOE_LAYER_IDS[:-1]]
        with self.assertRaisesRegex(ValueError, "expected all 92 MoE layers"):
            build_kimi_hidden_state_route_trace_payload(
                events, [42], input_vector_source=REAL_EMBEDDING_SEQUENCE_SOURCE
            )

    def test_trace_rejects_synthetic_embedding_origin(self):
        events = [self._record(layer=layer) for layer in MOE_LAYER_IDS]
        with self.assertRaisesRegex(ValueError, "requires the verified pinned Kimi tokenizer"):
            build_kimi_hidden_state_route_trace_payload(
                events, [42], input_vector_source="synthetic"
            )

    def test_route_rejects_dense_layer_zero(self):
        with self.assertRaisesRegex(ValueError, "routed Kimi layer"):
            self._record(layer=0)

    def test_runner_route_capture_requires_real_tokenizer_sequence(self):
        from neurocore_kimi_93_layer_attnres_real_smoke import REAL_EMBEDDING_SEQUENCE_SOURCE
        self.assertEqual(
            REAL_EMBEDDING_SEQUENCE_SOURCE,
            "pinned_kimi_bf16_tokenizer_embedding_sequence_json",
        )

    def test_top2_is_explicitly_truncated_native_route_not_native_equivalent(self):
        row = self._record()
        self.assertEqual(row["neurocore_top2_expert_ids"], row["native_selected_expert_ids"][:2])
        self.assertTrue(row["top2_is_truncated_native_top16"])
        self.assertEqual(row["native_top_k"], 16)
        self.assertEqual(row["neurocore_top_k"], 2)

    def test_route_rejects_bad_hidden_state_width(self):
        with self.assertRaisesRegex(ValueError, "exactly 7168"):
            build_kimi_hidden_state_route_record(1, [0.0], [0.0] * 896, [0.0] * 896)


if __name__ == "__main__":
    unittest.main()
