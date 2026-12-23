import unittest

import torch

from test_time_compute import select_compute_plan, run_test_time_compute


class FakeTokenizer:
    def __init__(self):
        self.calls = 0

    def encode_with_metadata(self, prompt, **kwargs):
        self.calls += 1
        return {
            "encoding": {"input_ids": torch.tensor([[1, 2, 3]])},
            "control_metadata": {},
            "text_metadata": {},
            "chat_template_applied": True,
        }

    def decode(self, ids, **kwargs):
        # Return the same answer; tests orchestration, not answer quality.
        return "निष्कर्ष: 23"


class FakeModel:
    def __init__(self):
        self.calls = []
        self.backbone = self

    def generate_base(self, input_ids, max_new_tokens, do_sample=False, **kwargs):
        self.calls.append({"tokens": max_new_tokens, "kwargs": kwargs})
        return torch.cat([input_ids, torch.tensor([[7, 8]])], dim=1)


class TestTimeComputeTests(unittest.TestCase):
    def test_auto_simple_is_single_pass(self):
        plan = select_compute_plan("नमस्ते", task="general", effort="auto")
        self.assertEqual(plan.passes, 1)

    def test_auto_reasoning_is_two_passes(self):
        plan = select_compute_plan(
            "कई चरणों में गणना करें और अंतिम उत्तर सत्यापित करें: 20 - 5 + 8 = ?",
            task="math_reasoning",
            effort="auto",
        )
        self.assertEqual(plan.passes, 2)

    def test_deep_is_bounded_three_passes(self):
        plan = select_compute_plan("simple prompt", effort="deep")
        self.assertEqual(plan.passes, 3)

    def test_fast_never_refines(self):
        plan = select_compute_plan(
            "तर्क के साथ गणना करें 12 + 18 + 20",
            task="math_reasoning",
            effort="fast",
        )
        self.assertEqual(plan.passes, 1)

    def test_two_passes_reuse_same_model_without_weight_updates(self):
        model = FakeModel()
        tokenizer = FakeTokenizer()
        result = run_test_time_compute(
            model, tokenizer,
            "कई चरणों में गणना करें और अंतिम उत्तर सत्यापित करें: 20 - 5 + 8 = ?",
            task="math_reasoning",
            effort="auto",
            max_new_tokens=128,
            max_total_time_seconds=30,
            use_human_constitution=False,
        )
        self.assertEqual(result["status"], "TEST_TIME_COMPUTE_COMPLETED")
        self.assertEqual(result["reasoning_passes"], 2)
        self.assertEqual(len(model.calls), 2)
        self.assertTrue(result["same_model_reused"])
        self.assertFalse(result["weights_modified"])
        self.assertFalse(result["training_performed"])

    def test_three_passes_include_separate_critique_and_revision(self):
        model = FakeModel()
        result = run_test_time_compute(
            model, FakeTokenizer(), "deep test", effort="deep",
            max_new_tokens=128, max_total_time_seconds=30,
            use_human_constitution=False,
        )
        self.assertEqual(result["reasoning_passes"], 3)
        self.assertEqual([x["pass"] for x in result["pass_reports"]],
                         ["draft", "critique", "revision"])

    def test_invalid_effort_rejected(self):
        with self.assertRaises(ValueError):
            select_compute_plan("question", effort="unbounded")


if __name__ == "__main__":
    unittest.main(verbosity=2)
