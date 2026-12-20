from __future__ import annotations

import tempfile
import types
import unittest
from pathlib import Path

import torch
from torch import nn

from memory_consolidation import NeuroCoreMemorySystem
from prompt_aware_inference import generate_prompt_aware
from relational_intelligence import KnowledgeGraphStore


class FakeTokenizer:
    def __init__(self):
        self.last_prompt = None
        self.eos_token_id = 2

    def encode_with_metadata(self, prompt, **kwargs):
        self.last_prompt = prompt
        return {
            "encoding": {"input_ids": torch.tensor([[1, 2, 3]])},
            "control_metadata": {},
            "text_metadata": {"dominant_script": "deva"},
            "chat_template_applied": False,
        }

    def decode(self, ids, **kwargs):
        return "यह परीक्षण उत्तर है।"


class FakeBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = types.SimpleNamespace(max_position_embeddings=16384)
        self.weight = nn.Parameter(torch.zeros(1), requires_grad=False)
        self.last_kwargs = None

    def generate(self, input_ids, max_new_tokens, do_sample=False, **kwargs):
        self.last_kwargs = {"max_new_tokens": max_new_tokens, **kwargs}
        return torch.cat((input_ids, torch.tensor([[7, 8]])), dim=1)


class FakeNeuroCore(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = FakeBackbone()

    def generate_base(self, **kwargs):
        return self.backbone.generate(**kwargs)


class PromptAwareMemoryIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.graph = KnowledgeGraphStore(self.root / "graph.sqlite3")
        self.memory = NeuroCoreMemorySystem(
            self.root / "memory", tenant_id="tenant-a", graph=self.graph,
        )
        self.tokenizer = FakeTokenizer()
        self.model = FakeNeuroCore()

    def tearDown(self):
        self.temp.cleanup()

    def seed_episode(self):
        result = self.memory.episodes.record(
            tenant_id="tenant-a",
            content="प्रकाश संश्लेषण में पौधे प्रकाश ऊर्जा का उपयोग करके भोजन बनाते हैं।",
            source_id="biology-textbook",
            source_label="reviewed biology textbook",
            confidence=0.95,
            salience=0.9,
            persistence_consent=True,
        )
        return result["episode"]["episode_id"]

    def test_memory_context_reaches_native_generation_prompt(self):
        self.seed_episode()
        result = generate_prompt_aware(
            self.model, self.tokenizer,
            "प्रकाश संश्लेषण कैसे होता है?",
            memory_system=self.memory,
            task="science_reasoning",
            language_tag="hi",
        )
        self.assertIn("RETRIEVED NEUROCORE MEMORY", self.tokenizer.last_prompt)
        self.assertIn("पौधे प्रकाश ऊर्जा", self.tokenizer.last_prompt)
        self.assertEqual(result["generation_path"], "generate_base")
        self.assertTrue(result["memory"]["enabled"])
        self.assertTrue(result["memory"]["memory_context_injected"])
        self.assertFalse(result["memory"]["model_weights_modified"])
        self.assertFalse(result["memory"]["training_performed"])

    def test_memory_is_not_persisted_without_explicit_consent(self):
        result = generate_prompt_aware(
            self.model, self.tokenizer, "भारत की राजधानी क्या है?",
            memory_system=self.memory,
        )
        self.assertFalse(result["memory"]["persistence_consent"])
        self.assertIsNone(result["memory"]["persistence_result"])
        self.assertEqual(
            self.memory.episodes.search("भारत राजधानी", tenant_id="tenant-a"),
            [],
        )

    def test_explicit_consent_persists_interaction_as_pending_review(self):
        result = generate_prompt_aware(
            self.model, self.tokenizer, "पानी का रासायनिक सूत्र क्या है?",
            memory_system=self.memory,
            memory_persistence_consent=True,
            memory_source_id="conversation-session-001",
        )
        self.assertTrue(result["memory"]["persistence_consent"])
        saved = result["memory"]["persistence_result"]
        self.assertTrue(saved["episodic_persistence"]["created"])
        self.assertFalse(saved["fast_memory"]["model_weights_updated"])
        rows = self.memory.episodes.search("रासायनिक सूत्र", tenant_id="tenant-a")
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["review_status"], "pending")
        self.assertEqual(rows[0]["event_type"], "interaction")

    def test_consent_requires_source_id_before_generation(self):
        with self.assertRaisesRegex(ValueError, "memory_source_id"):
            generate_prompt_aware(
                self.model, self.tokenizer, "एक प्रश्न",
                memory_system=self.memory,
                memory_persistence_consent=True,
            )
        self.assertIsNone(self.tokenizer.last_prompt)

    def test_cross_tenant_recall_is_rejected_before_generation(self):
        with self.assertRaises(PermissionError):
            generate_prompt_aware(
                self.model, self.tokenizer, "निजी प्रश्न",
                memory_system=self.memory, memory_tenant_id="tenant-b",
            )
        self.assertIsNone(self.tokenizer.last_prompt)

    def test_generation_without_memory_preserves_existing_path(self):
        result = generate_prompt_aware(
            self.model, self.tokenizer, "सामान्य प्रश्न",
        )
        self.assertFalse(result["memory"]["enabled"])
        self.assertEqual(result["generation_path"], "generate_base")
        self.assertFalse(result["weights_modified"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
