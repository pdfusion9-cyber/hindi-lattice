import unittest

from neurocore_promotion_gate import assess_promotion, REQUIRED_STRATEGIES


def make_reports():
    strategies_base = {}
    strategies_pilot = {}
    for name in REQUIRED_STRATEGIES:
        base_examples = [{"id":"a","prompt_sha256":"p","max_new_tokens":1024}]
        pilot_examples = [{"id":"a","prompt_sha256":"p","max_new_tokens":1024}]
        strategies_base[name] = {
            "flexible_exact_matches": 15, "flexible_parseable":16,
            "mean_repeated_trigram_ratio":0.10,"mean_repeated_fourgram_ratio":0.05,
            "generation_limit_hits":0,"examples":base_examples,
        }
        strategies_pilot[name] = {
            "flexible_exact_matches":15,"flexible_parseable":16,
            "mean_repeated_trigram_ratio":0.11,"mean_repeated_fourgram_ratio":0.06,
            "generation_limit_hits":0,"examples":pilot_examples,
        }
    base = {
        "model":"base","model_label":"base","validation_sha256":"v",
        "evaluated_ids":["a"],"prompt_sha256_by_id":{"a":"p"},"budget_by_id":{"a":1024},
        "examples_evaluated":1,"optimizer_steps":0,"optimizer_created":False,
        "backward_called":False,"all_parameters_frozen":True,"strategies":strategies_base,
    }
    pilot = {**base,"model":"pilot","model_label":"pilot","strategies":strategies_pilot}
    teacher = {
        "status":"READ_ONLY_PAIRED_TEACHER_FORCED_SEQUENCE_LOGIT_AUDIT_COMPLETED",
        "examples_evaluated":1,"optimizer_steps":0,"backward_called":False,
        "metrics_weighted_by_target_token_count":{
            "base_teacher_forced_nll_nats_per_token":2.0,
            "pilot_teacher_forced_nll_nats_per_token":1.5,
            "teacher_forced_nll_delta_pilot_minus_base":-0.5,
        },
    }
    return base,pilot,teacher


class PromotionGateTests(unittest.TestCase):
    def test_candidate_passes_when_all_generation_gates_pass(self):
        result=assess_promotion(*make_reports())
        self.assertTrue(result["promotable"])

    def test_teacher_forced_improvement_cannot_override_generation_regression(self):
        base,pilot,teacher=make_reports()
        pilot["strategies"]["greedy"]["flexible_exact_matches"]=5
        result=assess_promotion(base,pilot,teacher)
        self.assertFalse(result["promotable"])
        self.assertEqual(result["status"],"PILOT_BLOCKED_FROM_DEFAULT_PROMOTION")
        self.assertTrue(result["teacher_forced_likelihood"]["pilot_better_on_teacher_forced_sample"])

    def test_repetition_regression_blocks_promotion(self):
        base,pilot,teacher=make_reports()
        pilot["strategies"]["greedy"]["mean_repeated_trigram_ratio"]=0.30
        result=assess_promotion(base,pilot,teacher)
        self.assertFalse(result["promotable"])
        self.assertIn("greedy:trigram_repetition_within_tolerance",result["failed_checks"])

    def test_prompt_or_budget_mismatch_rejected(self):
        base,pilot,teacher=make_reports()
        pilot["budget_by_id"] = {**pilot["budget_by_id"], "a":2048}
        with self.assertRaisesRegex(ValueError,"pairing mismatch"):
            assess_promotion(base,pilot,teacher)


if __name__=="__main__":
    unittest.main()

# Trigger the fail-closed promotion gate after the paired audit reports were committed.
