import unittest

from reasoning_regression import list_regression_cases, screen_regression_answer


class ReasoningRegressionTests(unittest.TestCase):
    def test_case_registry_is_stable_and_nonempty(self):
        cases = list_regression_cases()
        self.assertEqual(
            {item["case_id"] for item in cases},
            {"HI_SYLLOGISM_01", "HI_EARTH_MOTION_01", "EN_PHOTOSYNTHESIS_01"},
        )

    def test_valid_syllogism_answer_passes_screen(self):
        answer = (
            "रवि एक इंजीनियर है, इसलिए वह गणित पढ़ता है। "
            "दूसरे कथन के अनुसार गणित पढ़ने वाला अशिक्षित नहीं होता; "
            "अतः रवि अशिक्षित नहीं है।"
        )
        result = screen_regression_answer("HI_SYLLOGISM_01", answer)
        self.assertEqual(result["status"], "REGRESSION_SCREEN_PASS")
        self.assertEqual(result["semantic_correctness"], "NOT_ESTABLISHED")

    def test_rejected_valid_syllogism_is_flagged(self):
        answer = "दिए गए कथनों से यह निष्कर्ष नहीं निकलता कि रवि अशिक्षित नहीं है।"
        result = screen_regression_answer("HI_SYLLOGISM_01", answer)
        self.assertEqual(result["status"], "REGRESSION_SCREEN_FAIL")
        self.assertIn("explicitly_rejects_valid_conclusion", result["flagged_contradictions"])

    def test_correct_earth_motion_summary_passes_screen(self):
        answer = (
            "पृथ्वी अपने अक्ष पर लगभग 24 घंटे में घूमती है। "
            "पृथ्वी सूर्य की परिक्रमा लगभग 365.25 दिन में करती है। "
            "ऋतुओं का मुख्य कारण पृथ्वी का अक्षीय झुकाव है।"
        )
        result = screen_regression_answer("HI_EARTH_MOTION_01", answer)
        self.assertEqual(result["status"], "REGRESSION_SCREEN_PASS")

    def test_sun_orbits_earth_with_decimal_time_phrase_is_flagged(self):
        answers = [
            "सूर्य पृथ्वी की परिक्रमा लगभग 365.25 दिन में करता है।",
            "सूर्य पृथ्वी के चारों ओर घूमता है।",
        ]
        for answer in answers:
            with self.subTest(answer=answer):
                result = screen_regression_answer("HI_EARTH_MOTION_01", answer)
                self.assertIn("claims_sun_orbits_earth", result["flagged_contradictions"])

    def test_correct_sun_does_not_orbit_earth_negation_is_not_flagged(self):
        answers = [
            "सूर्य पृथ्वी की परिक्रमा नहीं करता।",
            "सूर्य पृथ्वी के चारों ओर नहीं घूमता।",
            "सूर्य पृथ्वी की परिक्रमा नहीं करता; पृथ्वी सूर्य की परिक्रमा करती है।",
            "The Sun does not orbit Earth; Earth orbits the Sun.",
        ]
        for answer in answers:
            with self.subTest(answer=answer):
                result = screen_regression_answer("HI_EARTH_MOTION_01", answer)
                self.assertNotIn("claims_sun_orbits_earth", result["flagged_contradictions"])

    def test_geocentric_claim_is_flagged(self):
        answer = "सूर्य पृथ्वी के चारों ओर घूमता है और एक वर्ष में उसकी परिक्रमा करता है।"
        result = screen_regression_answer("HI_EARTH_MOTION_01", answer)
        self.assertEqual(result["status"], "REGRESSION_SCREEN_FAIL")
        self.assertIn("claims_sun_orbits_earth", result["flagged_contradictions"])

    def test_photosynthesis_core_facts_pass_screen(self):
        answer = (
            "Carbon dioxide enters leaves through stomata. The Calvin cycle "
            "regenerates RuBP. Oxygen released during photosynthesis comes from "
            "water splitting (photolysis) in the light-dependent reactions."
        )
        result = screen_regression_answer("EN_PHOTOSYNTHESIS_01", answer)
        self.assertEqual(result["status"], "REGRESSION_SCREEN_PASS")

    def test_wrong_ruBisCO_claim_is_flagged(self):
        answer = (
            "Carbon dioxide enters through stomata. G3P regenerates RuBisCO. "
            "Oxygen released comes from water splitting."
        )
        result = screen_regression_answer("EN_PHOTOSYNTHESIS_01", answer)
        self.assertEqual(result["status"], "REGRESSION_SCREEN_FAIL")
        self.assertIn("says_g3p_regenerates_rubisco", result["flagged_contradictions"])

    def test_root_absorption_of_atmospheric_co2_is_flagged(self):
        answer = (
            "Carbon dioxide from the air dissolves in water absorbed by the roots "
            "and is transported to the leaves via stomata."
        )
        result = screen_regression_answer("EN_PHOTOSYNTHESIS_01", answer)
        self.assertIn(
            "says_roots_absorb_atmospheric_co2_for_leaves",
            result["flagged_contradictions"],
        )

    def test_oxygen_from_water_photolysis_is_recognized(self):
        answer = (
            "Oxygen is released through the splitting of water molecules "
            "during the light-dependent reactions."
        )
        result = screen_regression_answer("EN_PHOTOSYNTHESIS_01", answer)
        oxygen = next(x for x in result["required_concepts"] if x["concept_id"] == "oxygen_released_from_water")
        self.assertTrue(oxygen["matched"])

    def test_missing_concepts_are_incomplete_not_pass(self):
        result = screen_regression_answer("HI_EARTH_MOTION_01", "पृथ्वी सूर्य की परिक्रमा करती है।")
        self.assertEqual(result["status"], "REGRESSION_SCREEN_INCOMPLETE")
        self.assertTrue(result["missing_concepts"])

    def test_unknown_case_and_non_string_are_rejected(self):
        with self.assertRaises(KeyError):
            screen_regression_answer("UNKNOWN", "answer")
        with self.assertRaises(TypeError):
            screen_regression_answer("HI_SYLLOGISM_01", None)


if __name__ == "__main__":
    unittest.main(verbosity=2)
