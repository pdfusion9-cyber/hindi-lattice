import unittest

from analyze_autoregressive_generation_traces import analyze, trace_metrics


class TraceMetricTests(unittest.TestCase):
    def test_correction_marker_is_detected(self):
        result = trace_metrics("Let me re-check that. Actually, my earlier calculation was wrong.")
        self.assertGreaterEqual(result["explicit_self_correction_marker_count"], 2)
        self.assertTrue(result["has_explicit_self_correction_marker"])

    def test_duplicate_lines_and_math_lines(self):
        result = trace_metrics("Step 1: calculate\n5 + 3 = 8\n5 + 3 = 8")
        self.assertEqual(result["numbered_or_labeled_step_lines"], 1)
        self.assertGreater(result["math_or_reasoning_lines"], 0)
        self.assertGreater(result["repeated_line_ratio"], 0)

    def test_capture_cap_is_flagged(self):
        self.assertTrue(trace_metrics("x" * 3000)["capture_may_be_truncated"])
        self.assertFalse(trace_metrics("x" * 2999)["capture_may_be_truncated"])

    def test_pair_mismatch_rejected(self):
        base = {"model":"base","validation_sha256":"a","evaluated_ids":["x"],"prompt_sha256_by_id":{"x":"1"},"budget_by_id":{"x":8},"examples_evaluated":1,"optimizer_steps":0,"optimizer_created":False,"backward_called":False,"strategies":{}}
        pilot = {**base,"model":"pilot","validation_sha256":"b"}
        with self.assertRaises(ValueError):
            analyze(base,pilot)


if __name__ == "__main__":
    unittest.main()

# Trigger-only marker: exercise the saved-trace audit workflow on this branch.
