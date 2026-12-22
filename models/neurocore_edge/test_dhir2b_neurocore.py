import types
import unittest
from unittest.mock import patch

import torch
from torch import nn

from dhir2b_neurocore import Dhir2BNeuroCore, validate_dhir_config


class Tok:
    def __len__(self):
        return 32

    def get_vocab(self):
        return {str(i): i for i in range(32)}


class Cfg:
    vocab_size = 32
    hidden_size = 16
    intermediate_size = 32
    num_hidden_layers = 28
    num_attention_heads = 4
    num_key_value_heads = 2
    max_position_embeddings = 16384
    rope_theta = 1_000_000.0
    tie_word_embeddings = True
    hidden_act = "silu"


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(16, 16, bias=False)

    def forward(self, x):
        return (x + self.proj(x),)


class Body(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([Layer() for _ in range(28)])


class Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = Cfg()
        self.model = Body()
        self.embed = nn.Embedding(32, 16)
        self.lm_head = nn.Linear(16, 32, bias=False)
        self.lm_head.weight = self.embed.weight

    def forward(self, input_ids):
        x = self.embed(input_ids)
        for layer in self.model.layers:
            x = layer(x)[0]
        return types.SimpleNamespace(logits=self.lm_head(x))

    def generate(self, input_ids, max_new_tokens=1, **kwargs):
        result = self(input_ids).logits[:, -1, :].argmax(-1, keepdim=True)
        return torch.cat((input_ids, result), dim=1)


class DirectNoExpertsTests(unittest.TestCase):
    def make(self):
        facts = {"hidden_size": 16, "vocab_size": 32, "num_hidden_layers": 28}
        return Dhir2BNeuroCore(Backbone(), "test/dhir", "a" * 40, source_facts=facts)

    def test_imported_backbone_is_the_only_model_runtime(self):
        torch.manual_seed(1)
        model = self.make()
        ids = torch.randint(0, 32, (1, 4))
        reference = model.backbone(input_ids=ids).logits
        direct = model(input_ids=ids).logits
        self.assertTrue(torch.equal(reference, direct))
        self.assertEqual(model.num_decoder_layers, 28)
        self.assertFalse(any("expert" in name or "router" in name for name, _ in model.named_modules()))

    def test_all_pretrained_weights_are_frozen_for_no_training_inference(self):
        model = self.make()
        self.assertTrue(all(not p.requires_grad for p in model.parameters()))
        with self.assertRaisesRegex(RuntimeError, "no Expert training path"):
            model.train(True)

    def test_direct_generation_matches_native_backbone(self):
        model = self.make()
        ids = torch.tensor([[1, 2, 3, 4]])
        expected = model.backbone.generate(input_ids=ids, max_new_tokens=1)
        actual = model.generate(input_ids=ids, max_new_tokens=1)
        self.assertTrue(torch.equal(expected, actual))

    def test_base_compatibility_aliases_are_direct_calls(self):
        model = self.make()
        ids = torch.tensor([[1, 2, 3]])
        self.assertTrue(torch.equal(
            model.forward_base(input_ids=ids).logits,
            model(input_ids=ids).logits,
        ))
        self.assertTrue(torch.equal(
            model.generate_base(input_ids=ids),
            model.generate(input_ids=ids),
        ))

    def test_config_and_tokenizer_vocab_validation(self):
        class RealCfg:
            vocab_size = 32
            hidden_size = 2048
            intermediate_size = 4096
            num_hidden_layers = 28
            num_attention_heads = 16
            num_key_value_heads = 8
            max_position_embeddings = 16384
            rope_theta = 1_000_000.0
            tie_word_embeddings = True
            hidden_act = "silu"

        self.assertEqual(validate_dhir_config(RealCfg(), Tok())["vocab_size"], 32)

    def test_model_exposes_adaptive_generation_entrypoint(self):
        class AdaptiveTok:
            def encode_with_metadata(self, prompt, **kwargs):
                return {
                    "encoding": {"input_ids": torch.tensor([[1, 2, 3]])},
                    "control_metadata": {},
                    "text_metadata": {},
                }

            def decode(self, ids, **kwargs):
                return "ok"

        model = self.make()
        model.backbone.config.max_position_embeddings = 16384
        result = model.generate_adaptive(
            AdaptiveTok(), "भारत की राजधानी क्या है?", task="general"
        )
        self.assertEqual(result["runtime"], "neurocore_noexperts")
        self.assertEqual(result["max_new_tokens"], 1024)
        self.assertFalse(result["weights_modified"])

    def test_generate_response_uses_adaptive_api_by_default(self):
        class AdaptiveTok:
            def encode_with_metadata(self, prompt, **kwargs):
                return {
                    "encoding": {"input_ids": torch.tensor([[1, 2, 3]])},
                    "control_metadata": {},
                    "text_metadata": {},
                }

            def decode(self, ids, **kwargs):
                return "उत्तर"

        model = self.make()
        result = model.generate_response(
            AdaptiveTok(), "भारत की राजधानी क्या है?", task="general"
        )
        self.assertEqual(result["runtime"], "neurocore_noexperts")
        self.assertEqual(result["max_new_tokens"], 1024)
        self.assertIn("quality_guard", result)
        self.assertFalse(result["weights_modified"])

    def test_attached_memory_routes_high_level_response_through_prompt_aware_native_path(self):
        class MemoryStub:
            tenant_id = "tenant-a"

            def recall(self, *args, **kwargs):
                return {}

            def observe(self, *args, **kwargs):
                return {}

        model = self.make()
        attached = model.attach_memory_system(MemoryStub())
        self.assertEqual(attached["status"], "MEMORY_SYSTEM_ATTACHED")
        self.assertEqual(attached["trainable_parameters_added"], 0)
        with patch("prompt_aware_inference.generate_prompt_aware", return_value={"status": "MEMORY_NATIVE_PATH"}) as called:
            result = model.generate_response(object(), "एक प्रश्न", task="general")
        self.assertEqual(result["status"], "MEMORY_NATIVE_PATH")
        self.assertIs(called.call_args.kwargs["memory_system"], model._memory_system)
        self.assertTrue(model.detach_memory_system()["checkpoint_weights_modified"] is False)

    def test_explicit_memory_override_does_not_require_permanent_attachment(self):
        class MemoryStub:
            tenant_id = "tenant-b"

            def recall(self, *args, **kwargs):
                return {}

            def observe(self, *args, **kwargs):
                return {}

        model = self.make()
        with patch("prompt_aware_inference.generate_prompt_aware", return_value={"status": "OVERRIDE"}) as called:
            result = model.generate_response(
                object(), "एक प्रश्न", memory_system=MemoryStub(), task="general"
            )
        self.assertEqual(result["status"], "OVERRIDE")
        self.assertEqual(called.call_args.kwargs["memory_system"].tenant_id, "tenant-b")
        self.assertIsNone(model._memory_system)

    def test_generate_response_routes_knowledge_awareness_without_episodic_memory(self):
        class AwarenessStub:
            def analyze_learning_need(self, *args, **kwargs):
                return {
                    "reference_status": "NO_PRIOR_REFERENCE_NEW_MATERIAL_TO_LEARN",
                    "reference_matches": [],
                    "known_concepts_to_build_on": [],
                    "concepts_to_learn_or_revisit": [],
                    "unseen_word_units": [],
                }

        model = self.make()
        awareness = AwarenessStub()
        with patch(
            "prompt_aware_inference.generate_prompt_aware",
            return_value={"status": "KNOWLEDGE_AWARENESS_NATIVE_PATH"},
        ) as called:
            result = model.generate_response(
                object(), "नया विषय समझाइए",
                knowledge_awareness=awareness,
                knowledge_concepts=["नया विषय"],
                task="science_reasoning",
            )
        self.assertEqual(result["status"], "KNOWLEDGE_AWARENESS_NATIVE_PATH")
        self.assertIs(called.call_args.kwargs["knowledge_awareness"], awareness)
        self.assertIsNone(called.call_args.kwargs["memory_system"])

    def test_generate_response_routes_closed_learning_loop_without_other_memory(self):
        class AwarenessStub:
            tenant_id = "tenant-loop"

            def analyze_learning_need(self, *args, **kwargs):
                return {"reference_status": "NO_PRIOR_REFERENCE_NEW_MATERIAL_TO_LEARN"}

            def due_for_review(self, *args, **kwargs):
                return []

        class LoopStub:
            tenant_id = "tenant-loop"
            memory_system = None

            def __init__(self):
                self.knowledge_awareness = AwarenessStub()

            def prepare_cycle(self, *args, **kwargs):
                return {"knowledge_awareness": {
                    "reference_status": "NO_PRIOR_REFERENCE_NEW_MATERIAL_TO_LEARN",
                    "reference_matches": [],
                    "known_concepts_to_build_on": [],
                    "concepts_to_learn_or_revisit": [],
                    "unseen_word_units": [],
                    "due_for_spaced_recall": [],
                }}

        model = self.make()
        loop = LoopStub()
        with patch(
            "prompt_aware_inference.generate_prompt_aware",
            return_value={"status": "CLOSED_LOOP_NATIVE_PATH"},
        ) as called:
            result = model.generate_response(
                object(), "नई अवधारणा समझाइए",
                learning_loop=loop,
                knowledge_concepts=["नई अवधारणा"],
            )
        self.assertEqual(result["status"], "CLOSED_LOOP_NATIVE_PATH")
        self.assertIs(called.call_args.kwargs["learning_loop"], loop)
        self.assertIsNone(called.call_args.kwargs["memory_system"])

    def test_native_dhir_response_rejects_lora_adapter_controller(self):
        class AdaptiveTok:
            def encode_with_metadata(self, prompt, **kwargs):
                return {
                    "encoding": {"input_ids": torch.tensor([[1, 2, 3]])},
                    "control_metadata": {},
                    "text_metadata": {},
                }

            def decode(self, ids, **kwargs):
                return "उत्तर"

        model = self.make()
        with self.assertRaisesRegex(ValueError, "forbids LoRA/adapter"):
            model.generate_response(
                AdaptiveTok(), "एक प्रश्न", activation_controller=object()
            )

    def test_vocab_mismatch_is_rejected(self):
        class RealCfg:
            vocab_size = 32
            hidden_size = 2048
            intermediate_size = 4096
            num_hidden_layers = 28
            num_attention_heads = 16
            num_key_value_heads = 8
            max_position_embeddings = 16384
            rope_theta = 1_000_000.0
            tie_word_embeddings = True
            hidden_act = "silu"

        class Bad(Tok):
            def __len__(self):
                return 31

        with self.assertRaisesRegex(ValueError, "vocabulary mismatch"):
            validate_dhir_config(RealCfg(), Bad())


if __name__ == "__main__":
    unittest.main(verbosity=2)
