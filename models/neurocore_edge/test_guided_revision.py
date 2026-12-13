import unittest
from unittest.mock import patch

from guided_revision import build_guided_revision_prompt, generate_with_guided_revision


class GuidedRevisionTests(unittest.TestCase):
    def completed(self, answer):
        return {
            "status": "ADAPTIVE_INFERENCE_COMPLETED",
            "answer": answer,
            "training_performed": False,
            "weights_modified": False,
        }

    def test_known_cases_have_explicit_guidance(self):
        for case in ("HI_SYLLOGISM_01", "HI_EARTH_MOTION_01", "EN_PHOTOSYNTHESIS_01"):
            prompt = build_guided_revision_prompt(case, "Question?", "Draft")
            self.assertIn("Draft", prompt)
            self.assertIn("Question?", prompt)

    def test_earth_guidance_distinguishes_rotation_and_revolution(self):
        prompt = build_guided_revision_prompt("HI_EARTH_MOTION_01", "प्रश्न", "मसौदा")
        self.assertIn("24 घंटे", prompt)
        self.assertIn("365.25 दिन", prompt)
        self.assertIn("धुरी का", prompt)

    def test_photosynthesis_guidance_names_stomata_rubp_and_water(self):
        prompt = build_guided_revision_prompt("EN_PHOTOSYNTHESIS_01", "Question", "Draft")
        self.assertIn("stomata", prompt)
        self.assertIn("RuBP", prompt)
        self.assertIn("water splitting", prompt)

    @patch("guided_revision.generate_adaptive")
    def test_two_pass_guided_revision_uses_registered_chat_task(self, generate):
        generate.side_effect = [self.completed("wrong"), self.completed("corrected")]
        result = generate_with_guided_revision(
            object(), object(), "Question", case_id="HI_SYLLOGISM_01"
        )
        self.assertEqual(generate.call_count, 2)
        self.assertEqual(generate.call_args_list[0].kwargs["task"], "chat")
        self.assertEqual(generate.call_args_list[1].kwargs["task"], "chat")
        self.assertEqual(result["status"], "REFERENCE_GUIDED_REVISION_COMPLETED")
        self.assertEqual(result["final_answer"], "corrected")
        self.assertTrue(result["revision_comparison"]["answer_changed"])
        self.assertFalse(result["independent_fact_verification"])
        self.assertFalse(result["weights_modified"])

    @patch("guided_revision.generate_adaptive")
    def test_incomplete_first_pass_stops(self, generate):
        generate.return_value = {"status": "ERROR", "training_performed": False, "weights_modified": False}
        result = generate_with_guided_revision(
            object(), object(), "Question", case_id="HI_SYLLOGISM_01"
        )
        self.assertEqual(generate.call_count, 1)
        self.assertEqual(result["status"], "GUIDED_REVISION_NOT_RUN")

    def test_unknown_case_is_rejected(self):
        with self.assertRaises(KeyError):
            build_guided_revision_prompt("UNKNOWN", "Q", "D")


if __name__ == "__main__":
    unittest.main(verbosity=2)
