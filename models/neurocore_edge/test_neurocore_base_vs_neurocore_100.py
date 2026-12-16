import unittest

from neurocore_base_vs_neurocore_100 import (
    BENCHMARK_CASES, build_cases, build_review_template, run_benchmark,
)

class Benchmark100Tests(unittest.TestCase):
    def test_exactly_100_unique_prompts_and_50_pairs(self):
        self.assertEqual(len(BENCHMARK_CASES), 100)
        self.assertEqual(len({x["id"] for x in BENCHMARK_CASES}), 100)
        self.assertEqual(len({x["pair_id"] for x in BENCHMARK_CASES}), 50)

    def test_balanced_language_and_ten_domains(self):
        self.assertEqual(sum(x["language_tag"] == "hi" for x in BENCHMARK_CASES), 50)
        self.assertEqual(sum(x["language_tag"] == "en" for x in BENCHMARK_CASES), 50)
        self.assertEqual(len({x["category"] for x in BENCHMARK_CASES}), 10)

    def test_each_pair_has_both_languages_and_reference(self):
        grouped = {}
        for case in BENCHMARK_CASES:
            grouped.setdefault(case["pair_id"], {})[case["language_tag"]] = case
            self.assertTrue(case["prompt"].strip())
            self.assertTrue(case["reference_points"].strip())
            self.assertGreaterEqual(len(case["rubric"]), 3)
        for pair in grouped.values():
            self.assertEqual(set(pair), {"hi", "en"})

    def test_review_template_does_not_claim_automatic_score(self):
        report = {"results": [{
            "id": "X", "prompt": "p", "reference_points": "r", "rubric": ["x"]
        }]}
        review = build_review_template(report)
        self.assertEqual(review["status"], "PENDING_INDEPENDENT_HUMAN_REVIEW")
        self.assertTrue(review["do_not_collapse_dimensions_into_one_intelligence_score"])

if __name__ == "__main__":
    unittest.main()
