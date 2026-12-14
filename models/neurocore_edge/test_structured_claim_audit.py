import unittest

from structured_claim_audit import audit_structured_claims, list_structured_claim_cases


class StructuredClaimAuditTests(unittest.TestCase):
    def test_registry_has_three_known_cases(self):
        self.assertEqual(
            {x["case_id"] for x in list_structured_claim_cases()},
            {"HI_SYLLOGISM_01", "HI_EARTH_MOTION_01", "EN_PHOTOSYNTHESIS_01"},
        )

    def test_syllogism_forward_chains_to_not_illiterate(self):
        result = audit_structured_claims("HI_SYLLOGISM_01", ["ravi_is_not_illiterate"])
        self.assertEqual(result["status"], "STRUCTURED_CLAIM_CONSISTENT")
        self.assertIn("ravi_studies_mathematics", result["inferred_claim_ids"])
        self.assertIn("ravi_is_not_illiterate", result["inferred_claim_ids"])
        self.assertEqual(result["evaluation_scope"], "ANNOTATED_CLAIMS_ONLY")
        self.assertFalse(result["free_text_parsing_performed"])

    def test_syllogism_rejects_contradictory_claim(self):
        result = audit_structured_claims("HI_SYLLOGISM_01", ["ravi_is_illiterate"])
        self.assertEqual(result["status"], "STRUCTURED_CLAIM_FAIL")
        self.assertIn("ravi_is_illiterate", result["forbidden_claim_ids"])

    def test_syllogism_rejects_real_model_premise_dismissal(self):
        result = audit_structured_claims(
            "HI_SYLLOGISM_01",
            ["ravi_is_engineer", "denies_valid_ravi_conclusion",
             "dismisses_stated_premises_as_generalizations"],
        )
        self.assertEqual(result["status"], "STRUCTURED_CLAIM_FAIL")
        self.assertIn(
            "dismisses_stated_premises_as_generalizations",
            result["forbidden_claim_ids"],
        )

    def test_syllogism_missing_conclusion_is_incomplete(self):
        result = audit_structured_claims("HI_SYLLOGISM_01", [])
        self.assertEqual(result["status"], "STRUCTURED_CLAIM_INCOMPLETE")

    def test_earth_motion_consistent_claims_pass(self):
        claims = [
            "earth_rotates_on_axis", "rotation_period_about_24_hours",
            "earth_revolves_around_sun", "orbital_period_about_365_25_days",
            "seasons_due_to_axial_tilt",
        ]
        result = audit_structured_claims("HI_EARTH_MOTION_01", claims)
        self.assertEqual(result["status"], "STRUCTURED_CLAIM_CONSISTENT")

    def test_geocentric_and_wrong_season_claims_fail(self):
        claims = [
            "earth_rotates_on_axis", "rotation_period_about_24_hours",
            "earth_revolves_around_sun", "orbital_period_about_365_25_days",
            "seasons_due_to_axial_tilt", "sun_revolves_around_earth",
            "seasons_caused_by_daily_rotation",
        ]
        result = audit_structured_claims("HI_EARTH_MOTION_01", claims)
        self.assertEqual(result["status"], "STRUCTURED_CLAIM_FAIL")
        self.assertEqual(len(result["forbidden_claim_ids"]), 2)

    def test_photosynthesis_consistent_claims_pass(self):
        claims = [
            "atmospheric_co2_enters_leaf_via_stomata",
            "rubisco_catalyzes_co2_fixation_with_rubp",
            "calvin_cycle_regenerates_rubp",
            "released_oxygen_originates_from_water",
            "water_photolysis_occurs_in_light_reactions",
        ]
        result = audit_structured_claims("EN_PHOTOSYNTHESIS_01", claims)
        self.assertEqual(result["status"], "STRUCTURED_CLAIM_CONSISTENT")

    def test_photosynthesis_false_claims_fail(self):
        claims = [
            "atmospheric_co2_enters_leaf_via_stomata",
            "calvin_cycle_regenerates_rubp",
            "released_oxygen_originates_from_water",
            "water_photolysis_occurs_in_light_reactions",
            "roots_absorb_atmospheric_co2_for_photosynthesis",
        ]
        result = audit_structured_claims("EN_PHOTOSYNTHESIS_01", claims)
        self.assertEqual(result["status"], "STRUCTURED_CLAIM_FAIL")

    def test_unknown_claims_require_review_not_pass(self):
        result = audit_structured_claims("HI_EARTH_MOTION_01", ["unregistered_claim"])
        self.assertEqual(result["status"], "REVIEW_REQUIRED_UNKNOWN_CLAIMS")
        self.assertTrue(result["human_review_required"])

    def test_bad_inputs_fail_closed(self):
        with self.assertRaises(KeyError):
            audit_structured_claims("UNKNOWN", [])
        with self.assertRaises(TypeError):
            audit_structured_claims("HI_EARTH_MOTION_01", "earth_rotates_on_axis")
        with self.assertRaises(TypeError):
            audit_structured_claims("HI_EARTH_MOTION_01", [None])


if __name__ == "__main__":
    unittest.main(verbosity=2)
