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


    def test_audit_feedback_targets_detected_syllogism_errors(self):
        from guided_revision import build_audit_feedback_prompt
        prompt = build_audit_feedback_prompt(
            "HI_SYLLOGISM_01", "प्रश्न", "गलत मसौदा",
            ["denies_valid_ravi_conclusion",
             "dismisses_stated_premises_as_generalizations"],
        )
        self.assertIn("premises", prompt)
        self.assertIn("रवि अशिक्षित नहीं है", prompt)
        self.assertIn("गलत मसौदा", prompt)

    def test_audit_feedback_targets_earth_motion_errors(self):
        from guided_revision import build_audit_feedback_prompt
        prompt = build_audit_feedback_prompt(
            "HI_EARTH_MOTION_01", "प्रश्न", "गलत उत्तर",
            ["sun_revolves_around_earth", "seasons_caused_by_daily_rotation"],
        )
        self.assertIn("365.25 दिनों", prompt)
        self.assertIn("23.4°", prompt)
        self.assertIn("दैनिक घूर्णन", prompt)

    def test_audit_feedback_targets_photosynthesis_errors(self):
        from guided_revision import build_audit_feedback_prompt
        prompt = build_audit_feedback_prompt(
            "EN_PHOTOSYNTHESIS_01", "Question", "Wrong draft",
            ["roots_absorb_atmospheric_co2_for_photosynthesis",
             "atmospheric_co2_enters_leaf_via_stomata"],
        )
        self.assertIn("diffuses directly into leaves", prompt)
        self.assertIn("stomata", prompt)

    def test_audit_feedback_rejects_unregistered_claim(self):
        from guided_revision import build_audit_feedback_prompt
        with self.assertRaises(ValueError):
            build_audit_feedback_prompt(
                "HI_EARTH_MOTION_01", "Q", "A", ["unknown_claim"]
            )

    def test_audit_feedback_requires_nonempty_findings(self):
        from guided_revision import build_audit_feedback_prompt
        with self.assertRaises(ValueError):
            build_audit_feedback_prompt("HI_SYLLOGISM_01", "Q", "A", [])

    def test_unknown_case_is_rejected(self):
        with self.assertRaises(KeyError):
            build_guided_revision_prompt("UNKNOWN", "Q", "D")


if __name__ == "__main__":
    unittest.main(verbosity=2)
