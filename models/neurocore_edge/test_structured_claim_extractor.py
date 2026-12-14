import unittest

from structured_claim_extractor import extract_structured_claims


class StructuredClaimExtractorTests(unittest.TestCase):
    def test_syllogism_detects_denied_valid_inference(self):
        answer = (
            "नहीं, इन कथनों से यह निष्कर्ष नहीं निकलता कि रवि अशिक्षित नहीं है। "
            "कथन (3) रवि एक इंजीनियर है।"
        )
        result = extract_structured_claims("HI_SYLLOGISM_01", answer)
        self.assertIn("denies_valid_ravi_conclusion", result["claim_ids"])
        self.assertIn("ravi_is_engineer", result["claim_ids"])
        self.assertNotIn("ravi_is_not_illiterate", result["claim_ids"])
        self.assertTrue(result["human_review_required"])

    def test_real_model_syllogism_generalization_dismissal_is_detected(self):
        answer = (
            "नहीं, इन कथनों से यह निष्कर्ष नहीं निकलता कि रवि अशिक्षित नहीं है। "
            "यह एक सामान्यीकरण है जो सभी इंजीनियरों पर लागू नहीं होता। "
            "कुछ लोग बिना गणित के भी तकनीकी क्षेत्रों में सफल हो सकते हैं।"
        )
        result = extract_structured_claims("HI_SYLLOGISM_01", answer)
        self.assertIn("denies_valid_ravi_conclusion", result["claim_ids"])
        self.assertIn("dismisses_stated_premises_as_generalizations", result["claim_ids"])

    def test_syllogism_detects_valid_conclusion(self):
        answer = "रवि एक इंजीनियर है। अतः रवि अशिक्षित नहीं है।"
        result = extract_structured_claims("HI_SYLLOGISM_01", answer)
        self.assertIn("ravi_is_not_illiterate", result["claim_ids"])

    def test_earth_motion_detects_geocentric_and_seasons_errors(self):
        answer = (
            "पृथ्वी अपनी धुरी पर 24 घंटे में घूमती है। "
            "सूर्य पृथ्वी की परिक्रमा लगभग 365.25 दिन में करता है। "
            "ऋतुएँ पृथ्वी के दैनिक घूर्णन से बनती हैं।"
        )
        result = extract_structured_claims("HI_EARTH_MOTION_01", answer)
        self.assertIn("earth_rotates_on_axis", result["claim_ids"])
        self.assertIn("rotation_period_about_24_hours", result["claim_ids"])
        self.assertIn("sun_revolves_around_earth", result["claim_ids"])
        self.assertIn("seasons_caused_by_daily_rotation", result["claim_ids"])
        self.assertNotIn("earth_revolves_around_sun", result["claim_ids"])

    def test_real_model_earth_motion_sun_orbit_with_long_time_phrase_is_detected(self):
        answer = (
            "सूर्य पृथ्वी के चारों ओर लगभग 365.25 दिन (लगभग एक वर्ष) में घूमता है। "
            "ऋतुएँ पृथ्वी के दैनिक घूर्णन से बनती हैं।"
        )
        result = extract_structured_claims("HI_EARTH_MOTION_01", answer)
        self.assertIn("sun_revolves_around_earth", result["claim_ids"])
        self.assertIn("seasons_caused_by_daily_rotation", result["claim_ids"])
        self.assertNotIn("seasons_due_to_axial_tilt", result["claim_ids"])

    def test_earth_motion_correct_negation_is_not_geocentric_claim(self):
        answer = (
            "सूर्य पृथ्वी की परिक्रमा नहीं करता। "
            "पृथ्वी सूर्य की परिक्रमा 365.25 दिन में करती है। "
            "ऋतुएँ पृथ्वी के अक्षीय झुकाव से बनती हैं।"
        )
        result = extract_structured_claims("HI_EARTH_MOTION_01", answer)
        self.assertNotIn("sun_revolves_around_earth", result["claim_ids"])
        self.assertIn("earth_revolves_around_sun", result["claim_ids"])
        self.assertIn("orbital_period_about_365_25_days", result["claim_ids"])
        self.assertIn("seasons_due_to_axial_tilt", result["claim_ids"])

    def test_photosynthesis_detects_root_co2_misconception(self):
        answer = (
            "Carbon dioxide from the air dissolves in water absorbed by the roots "
            "and is transported to the leaves via tiny pores called stomata. "
            "The Calvin cycle regenerates RuBP. Oxygen is released through the "
            "splitting of water molecules in the light reactions."
        )
        result = extract_structured_claims("EN_PHOTOSYNTHESIS_01", answer)
        self.assertIn("roots_absorb_atmospheric_co2_for_photosynthesis", result["claim_ids"])
        self.assertNotIn("atmospheric_co2_enters_leaf_via_stomata", result["claim_ids"])
        self.assertIn("calvin_cycle_regenerates_rubp", result["claim_ids"])
        self.assertIn("released_oxygen_originates_from_water", result["claim_ids"])
        self.assertIn("water_photolysis_occurs_in_light_reactions", result["claim_ids"])

    def test_real_model_photosynthesis_root_water_transport_misconception_is_detected(self):
        answer = (
            "Carbon dioxide from the air dissolves in water absorbed by the roots "
            "and is transported to the leaves via tiny pores called stomata."
        )
        result = extract_structured_claims("EN_PHOTOSYNTHESIS_01", answer)
        self.assertIn("roots_absorb_atmospheric_co2_for_photosynthesis", result["claim_ids"])
        self.assertNotIn("atmospheric_co2_enters_leaf_via_stomata", result["claim_ids"])

    def test_photosynthesis_detects_correct_co2_entry_and_rubisco(self):
        answer = (
            "Carbon dioxide enters the leaf through stomata. "
            "RuBisCO catalyzes CO2 fixation with RuBP. "
            "The Calvin cycle regenerates RuBP."
        )
        result = extract_structured_claims("EN_PHOTOSYNTHESIS_01", answer)
        self.assertIn("atmospheric_co2_enters_leaf_via_stomata", result["claim_ids"])
        self.assertIn("rubisco_catalyzes_co2_fixation_with_rubp", result["claim_ids"])
        self.assertIn("calvin_cycle_regenerates_rubp", result["claim_ids"])

    def test_bad_inputs_fail_closed(self):
        with self.assertRaises(KeyError):
            extract_structured_claims("UNKNOWN", "text")
        with self.assertRaises(TypeError):
            extract_structured_claims("HI_EARTH_MOTION_01", None)


if __name__ == "__main__":
    unittest.main(verbosity=2)
