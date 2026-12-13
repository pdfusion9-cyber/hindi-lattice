import types
import unittest
from collections import UserDict

import torch
from torch import nn

from adaptive_generation import generate_adaptive


class FakeTokenizer:
    def encode_with_metadata(self, prompt, **kwargs):
        return {
            # Mirrors Transformers BatchEncoding: a Mapping, not a plain dict.
            "encoding": UserDict({"input_ids": torch.tensor([[1, 2, 3]])}),
            "control_metadata": {},
            "text_metadata": {},
            "chat_template_applied": False,
        }

    def decode(self, ids, **kwargs):
        return "उत्तर"


class FakeBackbone(nn.Module):
    def __init__(self, context=16384):
        super().__init__()
        self.config = types.SimpleNamespace(max_position_embeddings=context)
        self.weight = nn.Parameter(torch.zeros(1), requires_grad=False)
        self.last_kwargs = None

    def generate(self, input_ids, max_new_tokens, do_sample=False, **kwargs):
        self.last_kwargs = {
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            **kwargs,
        }
        return torch.cat((input_ids, torch.tensor([[9]])), dim=1)


class FakeNeuroCore(nn.Module):
    def __init__(self, context=16384):
        super().__init__()
        self.backbone = FakeBackbone(context)
        self.weight = self.backbone.weight

    def generate_base(self, **kwargs):
        return self.backbone.generate(**kwargs)


class AdaptiveGenerationTests(unittest.TestCase):
    def test_neurocore_selects_and_forwards_simple_budget(self):
        model = FakeNeuroCore()
        result = generate_adaptive(
            model, FakeTokenizer(), "भारत की राजधानी क्या है?",
            task="general", language_tag="hi",
        )
        self.assertEqual(model.backbone.last_kwargs["max_new_tokens"], 1024)
        self.assertEqual(result["max_new_tokens"], 1024)
        self.assertTrue(result["context_safe"])
        self.assertFalse(result["weights_modified"])
        self.assertEqual(result["generation_path"], "generate_base")


    def test_human_constitution_is_enabled_by_default(self):
        model = FakeNeuroCore()
        result = generate_adaptive(
            model, FakeTokenizer(), "भारत की राजधानी क्या है?",
            task="general", language_tag="hi",
        )
        charter = result["human_constitution"]
        self.assertTrue(charter["enabled"])
        self.assertEqual(charter["charter_id"], "neurocore-human-constitution")
        self.assertEqual(charter["charter_version"], "1.0.0")
        self.assertEqual(charter["system_prompt_transport"], "prefixed_user_text_fallback")
        self.assertEqual(charter["review"]["status"], "REVIEW_REQUIRED")
        self.assertEqual(charter["review"]["automated_compliance_verdict"], "NOT_AVAILABLE")
        self.assertTrue(result["answer"].strip())

    def test_human_constitution_can_be_disabled_for_ablation(self):
        model = FakeNeuroCore()
        result = generate_adaptive(
            model, FakeTokenizer(), "भारत की राजधानी क्या है?",
            use_human_constitution=False,
        )
        self.assertFalse(result["human_constitution"]["enabled"])
        self.assertIsNone(result["human_constitution"]["review"])

    def test_reasoning_task_gets_higher_budget(self):
        model = FakeNeuroCore()
        result = generate_adaptive(
            model, FakeTokenizer(),
            "कदम दर कदम गणना और अंतिम उत्तर सत्यापित करें: 20 - 5 + 8 = ?",
            task="math_reasoning", language_tag="hi",
        )
        self.assertGreaterEqual(result["max_new_tokens"], 2048)

    def test_context_limit_cannot_exceed_model_context(self):
        with self.assertRaisesRegex(ValueError, "exceeds model limit"):
            generate_adaptive(
                FakeNeuroCore(context=4096), FakeTokenizer(), "सवाल",
                context_limit=8192,
            )

    def test_insufficient_context_fails_closed(self):
        with self.assertRaisesRegex(ValueError, "insufficient context headroom"):
            generate_adaptive(
                FakeNeuroCore(context=1024), FakeTokenizer(), "सवाल",
                context_reserve=128,
            )

    def test_model_without_generate_base_uses_generate(self):
        model = FakeBackbone()
        result = generate_adaptive(
            model, FakeTokenizer(), "भारत की राजधानी क्या है?"
        )
        self.assertEqual(result["generation_path"], "generate")
        self.assertEqual(result["generated_tokens"], 1)

    def test_time_limit_is_forwarded(self):
        model = FakeNeuroCore()
        generate_adaptive(
            model, FakeTokenizer(), "सवाल",
            max_time_seconds=15,
        )
        self.assertEqual(model.backbone.last_kwargs["max_time"], 15.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
