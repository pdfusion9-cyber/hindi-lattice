import unittest

from analyze_generation_outputs import extract_candidate, norm


class AnswerAuditTests(unittest.TestCase):
    def test_strict_marker(self):
        result = extract_candidate("working\n#### -3")
        self.assertEqual(result["candidate"], "-3")

    def test_latex_box(self):
        result = extract_candidate(r"Answer: $\boxed{97}$.")
        self.assertEqual(result["candidate"], "97")
        self.assertEqual(result["method"], "latex_boxed")

    def test_plain_language_final_answer(self):
        result = extract_candidate("5 + 5 = 10. Therefore, the weight is 10 pounds.")
        self.assertEqual(result["candidate"], "10")

    def test_final_sentence_not_intermediate_value(self):
        result = extract_candidate("Total = 90 - 10 = 80. Therefore, there are 80 cookies.")
        self.assertEqual(result["candidate"], "80")

    def test_terminal_equation(self):
        result = extract_candidate("x = 24")
        self.assertEqual(result["candidate"], "24")

    def test_question_echo_not_guessed(self):
        result = extract_candidate("2 implants cost $2000 each. How many hours at $15 per hour?")
        self.assertIsNone(result["candidate"])

    def test_no_arbitrary_last_number(self):
        result = extract_candidate("First there were 50. Then 30 left. Question asks how many?")
        self.assertIsNone(result["candidate"])

    def test_repetition_loop_rejected(self):
        result = extract_candidate("There are 348 pets. " + "60 / 60 = " * 200)
        self.assertIsNone(result["candidate"])

    def test_final_needs_statement(self):
        result = extract_candidate("Uncle Ben needs 4 bags of oats for five days.")
        self.assertEqual(result["candidate"], "4")

    def test_number_normalization(self):
        self.assertEqual(norm("1,024"), norm("1024.0"))


if __name__ == "__main__":
    unittest.main()
