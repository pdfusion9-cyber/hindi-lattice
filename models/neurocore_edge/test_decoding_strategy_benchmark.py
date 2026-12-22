import unittest

from decoding_strategy_utils import repeated_ngram_ratio, stable_seed, STRATEGIES


class DecodingStrategyTests(unittest.TestCase):
    def test_strategy_set_is_balanced(self):
        self.assertEqual(
            set(STRATEGIES),
            {
                "greedy", "greedy_rep_penalty_1_10",
                "greedy_no_repeat_3", "greedy_no_repeat_4",
                "greedy_rep_penalty_1_15_no_repeat_3",
                "sample_temp_0_2_top_p_0_9", "sample_temp_0_5_top_p_0_9",
                "sample_temp_0_5_top_p_0_9_no_repeat_3",
            },
        )

    def test_greedy_does_not_sample(self):
        self.assertFalse(STRATEGIES["greedy"]["do_sample"])

    def test_sampling_requires_temperature_and_top_p(self):
        for key in ("sample_temp_0_2_top_p_0_9", "sample_temp_0_5_top_p_0_9"):
            self.assertTrue(STRATEGIES[key]["do_sample"])
            self.assertGreater(STRATEGIES[key]["temperature"], 0)
            self.assertEqual(STRATEGIES[key]["top_p"], 0.9)

    def test_no_repeat_variants_use_valid_ngram_sizes(self):
        variants = [
            config for config in STRATEGIES.values()
            if "no_repeat_ngram_size" in config
        ]
        self.assertEqual(len(variants), 4)
        self.assertTrue(all(
            isinstance(config["no_repeat_ngram_size"], int)
            and config["no_repeat_ngram_size"] >= 2
            for config in variants
        ))

    def test_ngram_repetition_ratio(self):
        self.assertEqual(repeated_ngram_ratio([1, 2, 3, 4], 3), 0.0)
        self.assertAlmostEqual(repeated_ngram_ratio([1, 2, 3, 1, 2, 3], 3), 0.25)

    def test_ngram_short_sequences(self):
        self.assertEqual(repeated_ngram_ratio([1, 2], 3), 0.0)

    def test_stable_seed(self):
        a = stable_seed(20261221, "row-1", "greedy")
        self.assertEqual(a, stable_seed(20261221, "row-1", "greedy"))
        self.assertNotEqual(a, stable_seed(20261221, "row-2", "greedy"))


if __name__ == "__main__":
    unittest.main()
