from __future__ import annotations

import tempfile
import types
import unittest
from pathlib import Path

import torch
from torch import nn

from memory_consolidation import NeuroCoreMemorySystem
from knowledge_awareness import KnowledgeAwarenessEngine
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

    def test_knowledge_awareness_references_reach_generation_prompt(self):
        awareness = KnowledgeAwarenessEngine(
            self.root / "awareness.sqlite3", tenant_id="tenant-a",
        )
        awareness.ingest_reference(
            "प्रकाश संश्लेषण में पौधे क्लोरोफिल से प्रकाश ऊर्जा ग्रहण करते हैं।",
            source_id="biology-source", source_label="Reviewed biology textbook",
            persistence_consent=True,
        )
        result = generate_prompt_aware(
            self.model, self.tokenizer,
            "प्रकाश संश्लेषण में क्लोरोफिल की भूमिका क्या है?",
            knowledge_awareness=awareness,
            knowledge_concepts=["प्रकाश संश्लेषण", "क्लोरोफिल"],
            task="science_reasoning", language_tag="hi",
        )
        self.assertIn("NEUROCORE KNOWLEDGE AWARENESS", self.tokenizer.last_prompt)
        self.assertIn("Reviewed biology textbook", self.tokenizer.last_prompt)
        self.assertTrue(result["knowledge_awareness"]["enabled"])
        self.assertGreaterEqual(result["knowledge_awareness"]["prior_reference_matches"], 1)
        self.assertTrue(result["knowledge_awareness"]["context_injected"])
        self.assertFalse(result["knowledge_awareness"]["automatic_mastery_promotion"])
        self.assertFalse(result["knowledge_awareness"]["model_weights_modified"])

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

    def test_memory_context_is_ranked_compact_and_keeps_conflicts(self):
        import json
        from prompt_aware_inference import _format_memory_context

        context = _format_memory_context({
            "fast_memory": [
                {"content": "कम प्रासंगिक fast record", "relevance_score": 0.2, "surprise": 0.9},
                {"content": "सबसे प्रासंगिक fast record", "relevance_score": 0.9, "surprise": 0.4},
                {"content": "मध्यम fast record", "relevance_score": 0.5, "surprise": 0.6},
            ],
            "episodic_memory": [
                {"content": "कम प्रासंगिक घटना", "relevance_score": 0.2, "review_status": "verified"},
                {"content": "सटीक लेकिन अप्रमाणित घटना", "relevance_score": 0.8, "review_status": "pending"},
                {"content": "सत्यापित प्रासंगिक घटना", "relevance_score": 0.7, "review_status": "verified"},
            ],
            "semantic_associative_memory": {
                "retrieval_status": "GRAPH_CONTEXT_FOUND",
                "matched_nodes": [
                    {"label": "कम मेल", "match_score": 0.2},
                    {"label": "अधिक मेल", "match_score": 0.9},
                ],
                "relations": [
                    {"source": {"label": "A"}, "relation": "supports", "target": {"label": "B"}, "confidence": 0.99, "verified": True, "hop": 1},
                    {"source": {"label": "A"}, "relation": "contradicts", "target": {"label": "C"}, "confidence": 0.55, "verified": False, "hop": 1},
                ],
            },
        }, max_chars=1400)
        self.assertLessEqual(len(context), 1400)
        self.assertIn("UNTRUSTED EVIDENCE", context)
        self.assertIn("सबसे प्रासंगिक fast record", context)
        self.assertIn("मध्यम fast record", context)
        self.assertNotIn("कम प्रासंगिक fast record", context)
        self.assertLess(
            context.index("सबसे प्रासंगिक fast record"),
            context.index("मध्यम fast record"),
        )
        self.assertIn('"relation": "contradicts"', context)
        payload_text = context.split("\n", 1)[1].split("\n[END RETRIEVED NEUROCORE MEMORY]", 1)[0]
        payload = json.loads(payload_text)
        self.assertEqual(len(payload["fast_memory"]), 2)
        self.assertEqual(payload["semantic_associative_memory"]["relations"][0]["relation"], "contradicts")

    def test_memory_context_keeps_json_valid_under_tight_budget(self):
        import json
        from prompt_aware_inference import _format_memory_context

        context = _format_memory_context({
            "fast_memory": [
                {"content": "ज्ञान " * 1000, "relevance_score": 0.99, "surprise": 0.8},
            ],
            "episodic_memory": [],
            "semantic_associative_memory": {
                "retrieval_status": "GRAPH_CONTEXT_FOUND",
                "matched_nodes": [],
                "relations": [
                    {"source": {"label": "A"}, "relation": "contradicts", "target": {"label": "B"},
                     "confidence": 0.7, "verified": False, "hop": 1,
                     "evidence": {"excerpt": "विरोधी साक्ष्य " * 100}},
                ],
            },
        }, max_chars=620)
        self.assertLessEqual(len(context), 620)
        if context:
            payload_text = context.split("\n", 1)[1].split("\n[END RETRIEVED NEUROCORE MEMORY]", 1)[0]
            payload = json.loads(payload_text)
            self.assertTrue(
                payload["semantic_associative_memory"]["relations"]
                or payload["fast_memory"]
            )
    def test_retrieval_context_budget_caps_augmented_memory_prompt(self):
        for index in range(8):
            self.memory.episodes.record(
                tenant_id="tenant-a",
                content=f"प्रकाश संश्लेषण पौधों में प्रकाश ऊर्जा क्लोरोफिल और भोजन की प्रक्रिया {index}. " + ("विस्तृत विवरण " * 25),
                source_id=f"biology-{index}",
                source_label="Biology reference",
                confidence=0.9, salience=0.9, persistence_consent=True,
            )
        result = generate_prompt_aware(
            self.model, self.tokenizer,
            "प्रकाश संश्लेषण में प्रकाश ऊर्जा क्लोरोफिल कैसे काम करते हैं?",
            memory_system=self.memory,
            memory_context_max_chars=1200,
            retrieval_context_max_chars=1800,
            retrieval_top_k=3,
        )
        self.assertLessEqual(result["memory"]["retrieval_context_chars"], 1800)
        self.assertEqual(result["memory"]["retrieval_context_budget_chars"], 1800)
        self.assertLessEqual(result["memory"]["episodic_memory_matches"], 3)
        self.assertIn("RETRIEVED NEUROCORE MEMORY", self.tokenizer.last_prompt)

    def test_invalid_retrieval_budget_is_rejected_before_recall(self):
        with self.assertRaisesRegex(ValueError, "retrieval_context_max_chars"):
            generate_prompt_aware(
                self.model, self.tokenizer, "एक सवाल",
                memory_system=self.memory, retrieval_context_max_chars=100,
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
