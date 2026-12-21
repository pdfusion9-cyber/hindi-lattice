import unittest

from adaptive_token_budget import choose_adaptive_budget, BUDGET_LEVELS


class AdaptiveTokenBudgetTests(unittest.TestCase):
    def test_simple_fact_gets_minimum_budget(self):
        result = choose_adaptive_budget(
            "भारत की राजधानी क्या है?", task="general", prompt_tokens=24
        )
        self.assertEqual(result.effective_tokens, 1024)

    def test_simple_math_reasoning_can_use_minimum_budget(self):
        result = choose_adaptive_budget(
            "What is 1 + 1?",
            task="math_reasoning",
            prompt_tokens=16,
        )
        self.assertEqual(result.effective_tokens, 1024)

    def test_multi_step_math_gets_larger_budget(self):
        result = choose_adaptive_budget(
            "कदम दर कदम गणना और अंतिम उत्तर सत्यापित करें: 20 - 5 + 8 = ?",
            task="math_reasoning",
            prompt_tokens=48,
        )
        self.assertGreaterEqual(result.effective_tokens, 2048)

    def test_long_planning_can_reach_4096(self):
        prompt = (
            "90 दिनों की योजना बनाइए। चरण 1 में लक्ष्य और जिम्मेदारी तय करें। "
            "चरण 2 में जोखिमों का विश्लेषण करें। चरण 3 में विकल्पों की तुलना करें। "
            "हर कदम का कारण, माप और अंतिम परिणाम सत्यापित करें। "
        ) * 3
        result = choose_adaptive_budget(
            prompt, task="multi_step_planning", prompt_tokens=1200
        )
        self.assertEqual(result.effective_tokens, 4096)

    def test_context_headroom_caps_budget_to_available_tier(self):
        result = choose_adaptive_budget(
            "चरण दर चरण योजना और विश्लेषण करें।",
            task="planning",
            prompt_tokens=13000,
            context_limit=16384,
            context_reserve=128,
        )
        self.assertEqual(result.effective_tokens, 3072)
        self.assertLessEqual(
            result.prompt_tokens + result.effective_tokens + result.context_reserve,
            result.context_limit,
        )

    def test_insufficient_context_fails_closed(self):
        with self.assertRaisesRegex(ValueError, "insufficient context headroom"):
            choose_adaptive_budget(
                "उत्तर दीजिए", prompt_tokens=15300,
                context_limit=16384, context_reserve=128
            )

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            choose_adaptive_budget("", prompt_tokens=1)
        with self.assertRaises(ValueError):
            choose_adaptive_budget("test", prompt_tokens=0)

    def test_budget_is_one_of_supported_levels(self):
        result = choose_adaptive_budget(
            "Explain photosynthesis and compare both stages.",
            task="science_reasoning",
            prompt_tokens=100,
        )
        self.assertIn(result.effective_tokens, BUDGET_LEVELS)


if __name__ == "__main__":
    unittest.main()
