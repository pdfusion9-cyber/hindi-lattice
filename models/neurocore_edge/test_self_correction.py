import unittest
from unittest.mock import patch

from self_correction import build_self_check_prompt, generate_with_self_correction


class SelfCorrectionTests(unittest.TestCase):
    def completed(self, answer):
        return {
            "status": "ADAPTIVE_INFERENCE_COMPLETED",
            "answer": answer,
            "generated_tokens": 12,
            "elapsed_seconds": 2.0,
            "tokens_per_second": 6.0,
            "quality_guard": {"status": "NO_OBVIOUS_OUTPUT_ISSUE"},
            "adaptive_budget": {"effective_tokens": 2048},
            "training_performed": False,
            "weights_modified": False,
        }

    def test_hindi_self_check_prompt_requests_a_revised_answer_only(self):
        prompt = build_self_check_prompt("पृथ्वी कैसे घूमती है?", "सूर्य पृथ्वी की परिक्रमा करता है।")
        self.assertIn("मूल प्रश्न", prompt)
        self.assertIn("पहला मसौदा", prompt)
        self.assertIn("गलत दावे सुधारें", prompt)
        self.assertIn("केवल संशोधित अंतिम उत्तर", prompt)
        self.assertIn("निजी आंतरिक विचार", prompt)

    def test_english_self_check_prompt_requests_independent_recheck(self):
        prompt = build_self_check_prompt("What is 2 + 2?", "5", "en")
        self.assertIn("Solve the original request independently", prompt)
        self.assertIn("Return only the revised final answer", prompt)

    @patch("self_correction.generate_adaptive")
    def test_two_pass_review_returns_final_answer_and_discloses_limit(self, generate):
        generate.side_effect = [
            self.completed("पहला गलत मसौदा"),
            self.completed("सुधारा हुआ उत्तर"),
        ]
        result = generate_with_self_correction(
            object(), object(), "मूल प्रश्न", language_tag="hi"
        )
        self.assertEqual(generate.call_count, 2)
        second_prompt = generate.call_args_list[1].args[2]
        self.assertIn("मूल प्रश्न", second_prompt)
        self.assertIn("पहला गलत मसौदा", second_prompt)
        self.assertEqual(result["status"], "SELF_REVIEW_COMPLETED")
        self.assertEqual(result["final_answer"], "सुधारा हुआ उत्तर")
        self.assertEqual(result["verification"], "SAME_MODEL_SELF_REVIEW_ONLY")
        self.assertFalse(result["independent_fact_verification"])
        self.assertFalse(result["weights_modified"])

    @patch("self_correction.generate_adaptive")
    def test_incomplete_draft_does_not_run_review_pass(self, generate):
        generate.return_value = {
            "status": "ADAPTIVE_INFERENCE_FAILED",
            "training_performed": False,
            "weights_modified": False,
        }
        result = generate_with_self_correction(object(), object(), "प्रश्न")
        self.assertEqual(generate.call_count, 1)
        self.assertEqual(result["status"], "SELF_CORRECTION_NOT_RUN")
        self.assertIsNone(result["final_answer"])

    @patch("self_correction.generate_adaptive")
    def test_incomplete_review_does_not_silently_return_draft_as_final(self, generate):
        generate.side_effect = [
            self.completed("Draft"),
            {"status": "ADAPTIVE_INFERENCE_FAILED", "training_performed": False, "weights_modified": False},
        ]
        result = generate_with_self_correction(object(), object(), "Question", language_tag="en")
        self.assertEqual(result["status"], "SELF_CORRECTION_NOT_COMPLETED")
        self.assertIsNone(result["final_answer"])
        self.assertEqual(result["draft_answer"], "Draft")

    @patch("self_correction.generate_adaptive")
    def test_default_uses_registered_no_expert_chat_task(self, generate):
        generate.side_effect = [
            self.completed("Draft"),
            self.completed("Reviewed answer"),
        ]
        result = generate_with_self_correction(object(), object(), "Question")
        self.assertEqual(generate.call_args_list[0].kwargs["task"], "chat")
        self.assertEqual(generate.call_args_list[1].kwargs["task"], "chat")
        self.assertEqual(result["status"], "SELF_REVIEW_COMPLETED")

    def test_no_change_is_reported_after_removing_revision_heading(self):
        from self_correction import compare_revision
        result = compare_revision(
            "उत्तर वही है।",
            "संशोधित अंतिम उत्तर:\nउत्तर वही है।",
        )
        self.assertFalse(result["answer_changed"])
        self.assertEqual(result["self_review_effectiveness"], "NO_TEXTUAL_CHANGE")
        self.assertEqual(result["semantic_improvement"], "NOT_ESTABLISHED")

    def test_real_text_change_is_reported_without_claiming_correctness(self):
        from self_correction import compare_revision
        result = compare_revision("गलत उत्तर", "सुधारा हुआ उत्तर")
        self.assertTrue(result["answer_changed"])
        self.assertLess(result["normalized_similarity"], 1.0)
        self.assertEqual(result["self_review_effectiveness"], "TEXT_CHANGED_NOT_VALIDATED")
        self.assertEqual(result["semantic_improvement"], "NOT_ESTABLISHED")

    def test_empty_arguments_are_rejected(self):
        with self.assertRaises(ValueError):
            build_self_check_prompt("", "draft")
        with self.assertRaises(ValueError):
            build_self_check_prompt("question", "  ")


if __name__ == "__main__":
    unittest.main(verbosity=2)
