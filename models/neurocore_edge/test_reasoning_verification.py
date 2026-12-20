from __future__ import annotations

import math
import unittest

from reasoning_verification import (
    chained_percentage_result,
    expected_heater_state,
    solve_aluminium_chlorine_stoichiometry,
    verify_benchmark_answer,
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

    def test_benchmark_chemistry_wrong_and_right_answers(self):
        wrong = "उत्पाद के मोल = 12 mol AlCl3."
        right = "Cl2 is the limiting reagent; 4 mol AlCl3 forms and 1 mol Al remains."
        self.assertEqual(verify_benchmark_answer("R02", wrong)["status"], "FAIL")
        self.assertEqual(verify_benchmark_answer("R02", right)["status"], "PASS")

    def test_benchmark_percentage_wrong_and_incomplete_answers(self):
        wrong = "अंतिम मूल्य ₹1200 है। फिर कीमत ₹1182 होती है और शुद्ध परिवर्तन -2% है।"
        incomplete = "अंतिम मूल्य = ₹1173."
        correct = "अंतिम मूल्य = ₹1173; शुद्ध परिवर्तन -2.25% है।"
        self.assertEqual(verify_benchmark_answer("R03", wrong)["status"], "FAIL")
        self.assertEqual(verify_benchmark_answer("R03", incomplete)["status"], "INCOMPLETE")
        self.assertEqual(verify_benchmark_answer("R03", correct)["status"], "PASS")

    def test_benchmark_thermostat_reversed_control_is_rejected(self):
        wrong = "Temperature rises above 70°C and the heater turns on."
        right = "When temperature rises above the setpoint, the heater turns off; when temperature falls below the setpoint, the heater turns on."
        self.assertEqual(verify_benchmark_answer("R08", wrong)["status"], "FAIL")
        self.assertEqual(verify_benchmark_answer("R08", right)["status"], "PASS")

    def test_benchmark_repeated_math_conclusion_is_rejected(self):
        wrong = "The result is 7, not 7. The claim is false."
        right = "The algebra gives x^2 + 1/x^2 = 7."
        self.assertEqual(verify_benchmark_answer("R10", wrong)["status"], "FAIL")
        self.assertEqual(verify_benchmark_answer("R10", right)["status"], "PASS")

    def test_unknown_case_is_not_scored(self):
        self.assertEqual(verify_benchmark_answer("R99", "text")["status"], "NOT_SCOPED")


if __name__ == "__main__":
    unittest.main(verbosity=2)
