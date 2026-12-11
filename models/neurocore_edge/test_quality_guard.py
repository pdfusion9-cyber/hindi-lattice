import unittest

from quality_guard import inspect_answer, normalize_for_guard


class QualityGuardTests(unittest.TestCase):
    def inspect(self, prompt, answer, **kwargs):
        defaults = {
            "generated_tokens": 20,
            "max_new_tokens": 1024,
            "elapsed_seconds": 1.0,
        }
        defaults.update(kwargs)
        return inspect_answer(prompt, answer, **defaults)

    def test_prompt_echo_is_flagged(self):
        prompt = "Explain photosynthesis in simple terms."
        result = self.inspect(prompt, prompt + " " + prompt)
        self.assertIn("prompt_echo_detected", result["warnings"])

    def test_repeated_lines_are_flagged(self):
        line = "This is a repeated sentence with enough characters."
        result = self.inspect("Question?", line + "\n" + line)
        self.assertIn("repeated_output_lines_detected", result["warnings"])

    def test_empty_answer_is_incomplete(self):
        result = self.inspect("Question?", "")
        self.assertTrue(result["possible_incomplete"])
        self.assertIn("empty_answer", result["warnings"])

    def test_token_cap_is_flagged_as_possible_incomplete(self):
        result = self.inspect("Question?", "partial answer", generated_tokens=1024, max_new_tokens=1024)
        self.assertIn("output_token_limit_reached", result["warnings"])

    def test_wall_clock_limit_is_flagged(self):
        result = self.inspect("Question?", "partial answer", elapsed_seconds=14.5, max_time_seconds=15)
        self.assertIn("likely_wall_clock_limit", result["warnings"])

    def test_unclosed_code_fence_is_flagged(self):
        result = self.inspect("Write code", "```python\nprint('hi')")
        self.assertIn("unclosed_code_fence", result["warnings"])

    def test_trailing_connector_is_flagged(self):
        result = self.inspect("Explain", "The main reason is because")
        self.assertIn("possible_trailing_fragment", result["warnings"])

    def test_clean_answer_is_not_claimed_correct(self):
        result = self.inspect("2+2?", "4")
        self.assertEqual(result["status"], "NO_OBVIOUS_OUTPUT_ISSUE")
        self.assertTrue(result["human_review_required_for_factual_accuracy"])

    def test_unicode_normalization(self):
        self.assertEqual(normalize_for_guard("क्‍या?"), normalize_for_guard("क्या"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
