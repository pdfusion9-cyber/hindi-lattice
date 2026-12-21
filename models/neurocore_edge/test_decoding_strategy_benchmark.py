import unittest

from decoding_strategy_benchmark import repeated_ngram_ratio, stable_seed, STRATEGIES


class DecodingStrategyTests(unittest.TestCase):
    def test_strategy_set_is_balanced(self):
        self.assertEqual(
            set(STRATEGIES),
            {"greedy", "greedy_rep_penalty_1_10",
             "sample_temp_0_2_top_p_0_9", "sample_temp_0_5_top_p_0_9"},
        )

    def test_greedy_does_not_sample(self):
        self.assertFalse(STRATEGIES["greedy"]["do_sample"])

    def test_sampling_requires_temperature_and_top_p(self):
        for key in ("sample_temp_0_2_top_p_0_9", "sample_temp_0_5_top_p_0_9"):
            self.assertTrue(STRATEGIES[key]["do_sample"])
            self.assertGreater(STRATEGIES[key]["temperature"], 0)
            self.assertEqual(STRATEGIES[key]["top_p"], 0.9)

    def test_ngram_repetition_ratio(self):
        self.assertEqual(repeated_ngram_ratio([1, 2, 3, 4], 3), 0.0)
        self.assertAlmostEqual(repeated_ngram_ratio([1, 2, 3, 1, 2, 3], 3), 0.5)

    def test_ngram_short_sequences(self):
        self.assertEqual(repeated_ngram_ratio([1, 2], 3), 0.0)

    def test_stable_seed(self):
        a = stable_seed(20261221, "row-1", "greedy")
        self.assertEqual(a, stable_seed(20261221, "row-1", "greedy"))
        self.assertNotEqual(a, stable_seed(20261221, "row-2", "greedy"))


if __name__ == "__main__":
    unittest.main()
