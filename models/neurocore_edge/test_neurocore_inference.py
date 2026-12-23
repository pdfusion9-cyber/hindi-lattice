import unittest
import torch

from neurocore_inference import run_neurocore_inference
from neurocore_tokenizer import NeuroCoreTokenizer
import test_time_compute


class FakeTokenizer:
    def __init__(self, answer="नमस्ते दुनिया"):
        self.answer = answer

    def encode_with_metadata(self, prompt, **kwargs):
        return {
            "encoding": {"input_ids": torch.tensor([[1, 2, 3]])},
            "control_metadata": {
                "suggested_expert_id": 11,
                "suggested_expert_name": "hindi_indic_docs",
            },
            "text_metadata": {"dominant_script": "deva"},
            "tokenizer_name": "neurocore-dhir-compatible",
            "tokenizer_vocab_sha256": "a" * 64,
            "token_ids_unchanged": True,
        }

    def decode(self, ids, **kwargs):
        return self.answer


class FakeModel:
    def __init__(self):
        self.calls = []
        self.backbone = self

    def generate(self, input_ids, max_new_tokens, do_sample, expert_id=None, **kwargs):
        self.calls.append({
            "expert_id": expert_id,
            "max_new_tokens": max_new_tokens,
            "method": "neurocore",
            "forwarded_kwargs": sorted(kwargs),
        })
        extra = torch.tensor([[4, 5]])
        return torch.cat([input_ids, extra], dim=1)

    def generate_base(self, input_ids, max_new_tokens, do_sample, **kwargs):
        self.calls.append({
            "expert_id": None,
            "max_new_tokens": max_new_tokens,
            "method": "base_dhir",
            "forwarded_kwargs": sorted(kwargs),
        })
        extra = torch.tensor([[4, 5]])
        return torch.cat([input_ids, extra], dim=1)


class NeuroCoreInferenceRunnerTests(unittest.TestCase):
    def test_task_metadata_dispatches_fixed_expert(self):
        model = FakeModel()
        result = run_neurocore_inference(
            model, FakeTokenizer(), "नमस्ते",
            task="hindi_indic_docs", language_tag="hi",
            mode="task_expert", max_new_tokens=8,
        )
        self.assertEqual(model.calls[-1]["expert_id"], 11)
        self.assertEqual(result["selected_expert_id"], 11)
        self.assertEqual(result["answer"], "नमस्ते दुनिया")
        self.assertEqual(result["generated_tokens"], 2)
        self.assertTrue(result["token_ids_unchanged"])
        self.assertFalse(result["training_performed"])

    def test_quality_guard_is_returned_for_clean_answer(self):
        result = run_neurocore_inference(
            FakeModel(), FakeTokenizer(), "नमस्ते",
            task="hindi_indic_docs", language_tag="hi",
            mode="base_dhir",
        )
        self.assertIn("quality_guard", result)
        self.assertEqual(result["quality_guard"]["status"], "NO_OBVIOUS_OUTPUT_ISSUE")
        self.assertTrue(result["quality_guard"]["human_review_required_for_factual_accuracy"])

    def test_quality_guard_flags_repeated_hindi_prompt_echo(self):
        prompt = "प्रकाश संश्लेषण की प्रक्रिया को क्रमबद्ध तरीके से समझाइए।"
        echoed = prompt + "\n" + prompt + "\n" + prompt
        result = run_neurocore_inference(
            FakeModel(), FakeTokenizer(answer=echoed), prompt,
            task="science_reasoning", language_tag="hi",
            mode="base_dhir",
        )
        warnings = result["quality_guard"]["warnings"]
        self.assertIn("prompt_echo_detected", warnings)
        self.assertIn("repeated_output_lines_detected", warnings)

    def test_top2_mode_uses_native_router_path(self):
        model = FakeModel()
        result = run_neurocore_inference(
            model, FakeTokenizer(), "नमस्ते",
            task="hindi_indic_docs", language_tag="hi",
            mode="top2",
        )
        self.assertIsNone(model.calls[-1]["expert_id"])
        self.assertIsNone(result["selected_expert_id"])
        self.assertEqual(result["router_status"], "UNTRAINED_NOT_QUALITY_VALIDATED")

    def test_base_dhir_mode_bypasses_neurocore_adapters(self):
        model = FakeModel()
        result = run_neurocore_inference(
            model, FakeTokenizer(), "नमस्ते",
            task="hindi_indic_docs", language_tag="hi",
            mode="base_dhir",
        )
        self.assertIsNone(model.calls[-1]["expert_id"])
        self.assertEqual(model.calls[-1]["method"], "base_dhir")
        self.assertEqual(result["mode"], "base_dhir")


    def test_4096_new_tokens_are_forwarded(self):
        model = FakeModel()
        run_neurocore_inference(
            model, FakeTokenizer(), "नमस्ते",
            task="hindi_indic_docs", language_tag="hi",
            mode="base_dhir", max_new_tokens=4096,
        )
        self.assertEqual(model.calls[-1]["max_new_tokens"], 4096)

    def test_more_than_4096_new_tokens_rejected(self):
        with self.assertRaisesRegex(ValueError, "1 and 4096"):
            run_neurocore_inference(
                FakeModel(), FakeTokenizer(), "नमस्ते",
                task="hindi_indic_docs", language_tag="hi",
                mode="base_dhir", max_new_tokens=4097,
            )

    def test_adaptive_budget_is_applied_and_reported(self):
        model = FakeModel()
        result = run_neurocore_inference(
            model, FakeTokenizer(), "भारत की राजधानी क्या है?",
            task="general", language_tag="hi", mode="base_dhir",
            max_new_tokens=32, adaptive_token_budget=True,
        )
        self.assertEqual(model.calls[-1]["max_new_tokens"], 1024)
        self.assertEqual(result["max_new_tokens"], 1024)
        self.assertTrue(result["adaptive_token_budget"])
        self.assertEqual(result["adaptive_budget"]["effective_tokens"], 1024)

    def test_adaptive_budget_fails_closed_when_context_is_too_full(self):
        with self.assertRaisesRegex(ValueError, "insufficient context headroom"):
            run_neurocore_inference(
                FakeModel(), FakeTokenizer(), "भारत की राजधानी क्या है?",
                task="general", language_tag="hi", mode="base_dhir",
                adaptive_token_budget=True, context_limit=1000,
                context_reserve=128,
            )


    def test_native_chat_template_is_applied_before_generation(self):
        class ChatBase:
            chat_template = "test-template"

            def apply_chat_template(self, messages, **kwargs):
                self.messages = messages
                self.template_kwargs = kwargs
                return {
                    "input_ids": torch.tensor([[1, 2, 3, 4]]),
                    "attention_mask": torch.tensor([[1, 1, 1, 1]]),
                }

            def __call__(self, text, **kwargs):
                raise AssertionError("raw encoding should not be used when a chat template exists")

            def decode(self, ids, **kwargs):
                return "उत्तर"

        base = ChatBase()
        wrapped = NeuroCoreTokenizer(base, {"tokenizer_vocab_sha256": "a" * 64})
        model = FakeModel()
        result = run_neurocore_inference(
            model, wrapped, "नमस्ते",
            task="hindi_indic_docs", language_tag="hi",
            mode="base_dhir", max_new_tokens=8,
        )
        self.assertEqual(base.messages, [{"role": "user", "content": "नमस्ते"}])
        self.assertTrue(base.template_kwargs["add_generation_prompt"])
        self.assertTrue(result["chat_template_applied"])
        self.assertEqual(model.calls[-1]["method"], "base_dhir")

    def test_test_time_compute_routes_base_dhir_through_same_model_controller(self):
        model = FakeModel()
        result = run_neurocore_inference(
            model, FakeTokenizer(), "कई चरणों में गणना करें 20 - 5 + 8",
            task="math_reasoning", language_tag="hi",
            mode="base_dhir", test_time_compute=True,
            reasoning_effort="auto", max_new_tokens=128,
        )
        self.assertEqual(result["reasoning_passes"], 2)
        self.assertTrue(result["test_time_compute"])
        self.assertFalse(result["weights_modified"])

    def test_unknown_mode_rejected(self):
        with self.assertRaises(ValueError):
            run_neurocore_inference(
                FakeModel(), FakeTokenizer(), "नमस्ते",
                task="hindi_indic_docs", language_tag="hi", mode="unknown",
            )

    def test_empty_prompt_rejected(self):
        with self.assertRaises(ValueError):
            run_neurocore_inference(
                FakeModel(), FakeTokenizer(), " ",
                task="hindi_indic_docs", language_tag="hi",
            )


if __name__ == "__main__":
    unittest.main()
