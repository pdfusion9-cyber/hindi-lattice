from __future__ import annotations

import unittest

from reasoning_verification import (
    chained_percentage_result,
    expected_heater_state,
    solve_aluminium_chlorine_stoichiometry,
    verify_benchmark_answer,
    verify_heating_thermostat_control,
)


class ReasoningVerificationTests(unittest.TestCase):
    def test_chained_percentage_uses_updated_base(self):
        result = chained_percentage_result(1200, 15, 15)
        self.assertAlmostEqual(result["final_value"], 1173.0)
        self.assertAlmostEqual(result["net_change"], -27.0)
        self.assertAlmostEqual(result["net_change_percent"], -2.25)

    def test_limiting_reagent_calculation(self):
        result = solve_aluminium_chlorine_stoichiometry(5, 6)
        self.assertEqual(result["limiting_reagent"], "Cl2")
        self.assertAlmostEqual(result["product_alcl3_mol"], 4.0)
        self.assertAlmostEqual(result["remaining_al_mol"], 1.0)
        self.assertAlmostEqual(result["remaining_cl2_mol"], 0.0)

    def test_heating_thermostat_direction(self):
        self.assertEqual(expected_heater_state(19, 20), "on")
        self.assertEqual(expected_heater_state(20, 20), "off")
        self.assertEqual(expected_heater_state(22, 20), "off")

    def test_heating_thermostat_rejects_reversed_direction(self):
        wrong = "Temperature rises above 70°C and the heater turns on."
        right = (
            "When temperature rises above the setpoint, the heater turns off; "
            "when temperature falls below the setpoint, the heater turns on."
        )
        self.assertEqual(verify_heating_thermostat_control(wrong)["status"], "FAIL")
        self.assertEqual(verify_heating_thermostat_control(right)["status"], "PASS")

    def test_chemistry_verifier_rejects_wrong_limiting_reagent_product_and_remainder(self):
        wrong = (
            "Neither reactant is the limiting reagent. Product formed: 2 mol AlCl3. "
            "Remaining reactant: 0 mol."
        )
        right = (
            "Cl2 is the limiting reagent. 4 mol AlCl3 are formed and 1 mol Al remains."
        )
        self.assertEqual(verify_benchmark_answer("R02", wrong)["status"], "FAIL")
        checked = verify_benchmark_answer("R02", right)
        self.assertEqual(checked["status"], "PASS")
        self.assertTrue(checked["independent"])

    def test_chemistry_verifier_accepts_subject_first_remaining_reactant_wording(self):
        answer = "Cl2 is the limiting reagent. 4 mol AlCl3 are formed and 1 mol Al remains."
        result = verify_benchmark_answer("R02", answer)
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(result["checks"]["observed_remaining_moles"], [1.0])

    def test_thermostat_verifier_accepts_adjective_only_on_off_wording(self):
        answer = (
            "When temperature is above the setpoint, the heater is off; "
            "when temperature is below the setpoint, the heater is on."
        )
        result = verify_heating_thermostat_control(answer)
        self.assertEqual(result["status"], "PASS")

    def test_thermostat_verifier_rejects_reversed_coordinated_control_wording(self):
        answer = "A thermostat turns the heater on when room temperature rises above setpoint and off when it falls below it."
        result = verify_heating_thermostat_control(answer)
        self.assertEqual(result["status"], "FAIL")
        self.assertTrue(result["checks"]["unsafe_above_to_on_mapping"])
        self.assertTrue(result["checks"]["unsafe_below_to_off_mapping"])

    def test_chemistry_verifier_rejects_conflicting_limiting_reagent_claims(self):
        answer = (
            "Cl2 is the limiting reagent, but later I conclude neither reactant is limiting. "
            "4 mol AlCl3 form and 1 mol Al remains."
        )
        self.assertEqual(verify_benchmark_answer("R02", answer)["status"], "FAIL")

    def test_percentage_verifier_accepts_consistent_final_claim(self):
        answer = (
            "अंतिम मूल्य ₹1173 है। मूल से शुद्ध प्रतिशत परिवर्तन -2.25% है।"
        )
        result = verify_benchmark_answer("R03", answer)
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(result["checks"]["observed_explicit_final_values"], [1173.0])

    def test_percentage_verifier_rejects_first_line_final_value_contradiction(self):
        answer = (
            "अंतिम मूल्य ₹1200 है। फिर गणना से अंतिम मूल्य ₹1173 निकलता है। "
            "शुद्ध प्रतिशत परिवर्तन -2.25% है।"
        )
        result = verify_benchmark_answer("R03", answer)
        self.assertEqual(result["status"], "FAIL")
        self.assertTrue(result["checks"]["conflicting_final_value_claims"])

    def test_percentage_verifier_rejects_wrong_and_incomplete_answers(self):
        wrong = "अंतिम मूल्य ₹1182 है और शुद्ध परिवर्तन -2% है।"
        incomplete = "अंतिम मूल्य ₹1173 है।"
        self.assertEqual(verify_benchmark_answer("R03", wrong)["status"], "FAIL")
        self.assertEqual(verify_benchmark_answer("R03", incomplete)["status"], "FAIL")

    def test_homeostasis_case_checks_the_actual_prompt_and_thermostat_direction(self):
        wrong = (
            "Both systems use negative feedback to reduce deviation from a setpoint. "
            "A thermostat controls room temperature and a heater. Biological homeostasis "
            "controls physiological variables such as blood pH through distributed mechanisms. "
            "The systems are not identical and biological control is more complex. "
            "The heater turns on when temperature rises above 70°C."
        )
        right = (
            "Both systems use negative feedback to reduce deviation from a setpoint. "
            "A thermostat senses room temperature and turns the heater off above setpoint "
            "and on below it. Biological homeostasis regulates physiological variables such "
            "as blood pH through distributed receptors and effectors. The systems are not "
            "identical because biological control is more complex and distributed."
        )
        self.assertEqual(verify_benchmark_answer("R08", wrong)["status"], "FAIL")
        self.assertEqual(verify_benchmark_answer("R08", right)["status"], "PASS")

    def test_algebra_verifier_rejects_7_not_7(self):
        wrong = (
            "The claim is false. x^2 + 1/x^2 = 7, not 7. "
            "Domain restriction: x cannot be 0."
        )
        self.assertEqual(verify_benchmark_answer("R10", wrong)["status"], "FAIL")

    def test_algebra_verifier_accepts_correct_result_and_domain(self):
        right = (
            "x^2 + 1/x^2 = 7. The domain restriction is x cannot be 0."
        )
        self.assertEqual(verify_benchmark_answer("R10", right)["status"], "PASS")

    def test_algebra_verifier_requires_domain_statement(self):
        answer = "x^2 + 1/x^2 = 7."
        self.assertEqual(verify_benchmark_answer("R10", answer)["status"], "INCOMPLETE")

    def test_algebra_verifier_accepts_latex_fraction_and_nonzero_domain(self):
        answer = (
            r"\(x + \frac{1}{x} = 3\). "
            r"\(x^2 + \frac{1}{x^2} = 7\). "
            r"Domain restriction: \(x \neq 0\)."
        )
        self.assertEqual(verify_benchmark_answer("R10", answer)["status"], "PASS")

    def test_algebra_verifier_does_not_treat_intermediate_square_as_final_result(self):
        answer = (
            r"\(\left(x + \frac{1}{x}\right)^2 = 9\). "
            r"\(x^2 + \frac{1}{x^2} = 7\). "
            r"Domain restriction: \(x \neq 0\)."
        )
        self.assertEqual(verify_benchmark_answer("R10", answer)["status"], "PASS")

    def test_unknown_case_is_not_scored_as_independent(self):
        result = verify_benchmark_answer("R99", "text")
        self.assertEqual(result["status"], "NOT_SCOPED")
        self.assertFalse(result["independent"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
