from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from memory_consolidation import NeuroCoreMemorySystem, ReplayConsolidator
from relational_intelligence import KnowledgeGraphStore


class EmptyDocumentIndex:
    def search(self, query: str, *, top_k: int = 5):
        return []


class MemoryConsolidationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.graph = KnowledgeGraphStore(self.root / "graph.sqlite3")
        self.memory = NeuroCoreMemorySystem(
            self.root / "memory", tenant_id="tenant-a", graph=self.graph,
            document_index=EmptyDocumentIndex(),
            fast_max_entries=4, fast_ttl_seconds=60,
        )

    def tearDown(self):
        self.temp.cleanup()

    def record(self, content="सूर्य से पृथ्वी को ऊर्जा मिलती है।", tenant="tenant-a", source="source-a"):
        return self.memory.episodes.record(
            tenant_id=tenant, content=content, source_id=source,
            source_label="reviewed local source", event_type="observation",
            confidence=0.95, salience=0.9, surprise=0.8,
            persistence_consent=True,
        )

    def test_persistence_requires_explicit_consent(self):
        with self.assertRaises(PermissionError):
            self.memory.episodes.record(
                tenant_id="tenant-a", content="private observation",
                source_id="conversation-1", source_label="conversation",
            )

    def test_dedup_and_tenant_isolation(self):
        first, second = self.record(), self.record()
        self.assertTrue(first["created"])
        self.assertFalse(second["created"])
        self.assertEqual(len(self.memory.episodes.search("सूर्य पृथ्वी ऊर्जा", tenant_id="tenant-a")), 1)
        self.assertEqual(self.memory.episodes.search("सूर्य पृथ्वी ऊर्जा", tenant_id="tenant-b"), [])

    def test_reviewed_only_replay_and_no_automatic_training(self):
        episode_id = self.record()["episode"]["episode_id"]
        self.assertEqual(self.memory.prepare_replay_manifest(tenant_id="tenant-a")["record_count"], 0)
        self.memory.episodes.review(
            episode_id, tenant_id="tenant-a", status="verified",
            reviewer="human-review", note="Source and factual accuracy checked.",
        )
        manifest = self.memory.prepare_replay_manifest(tenant_id="tenant-a")
        self.assertEqual(manifest["record_count"], 1)
        self.assertFalse(manifest["raw_episode_text_in_manifest"])
        self.assertFalse(manifest["training_performed"])
        self.assertFalse(manifest["training_authorized"])
        self.assertFalse(manifest["base_weights_modified"])

    def test_rejected_episode_never_enters_replay(self):
        episode_id = self.record()["episode"]["episode_id"]
        self.memory.episodes.review(
            episode_id, tenant_id="tenant-a", status="rejected",
            reviewer="human-review", note="Evidence not reliable.",
        )
        self.assertEqual(self.memory.prepare_replay_manifest(tenant_id="tenant-a")["record_count"], 0)

    def test_forgetting_is_tenant_scoped(self):
        episode_id = self.record()["episode"]["episode_id"]
        self.assertFalse(self.memory.episodes.forget_episode(episode_id, tenant_id="tenant-b"))
        self.assertTrue(self.memory.episodes.forget_episode(episode_id, tenant_id="tenant-a"))
        self.assertEqual(self.memory.episodes.search("सूर्य", tenant_id="tenant-a"), [])

    def test_forget_source_only_deletes_that_tenant_source(self):
        self.record(source="source-shared", tenant="tenant-a")
        self.record(
            content="चंद्रमा पृथ्वी का प्राकृतिक उपग्रह है।",
            source="source-shared", tenant="tenant-b",
        )
        self.assertEqual(self.memory.episodes.forget_source("source-shared", tenant_id="tenant-a"), 1)
        self.assertEqual(len(self.memory.episodes.search("चंद्रमा पृथ्वी", tenant_id="tenant-b")), 1)

    def test_fast_memory_is_bounded_and_not_semantic_promotion(self):
        observation = self.memory.fast.observe(
            "नई खोज से संबंधित अनोखी वैज्ञानिक जानकारी।",
            tenant_id="tenant-a", confidence=0.9, salience=0.9,
        )
        self.assertGreaterEqual(observation.surprise, 0.0)
        self.assertLessEqual(observation.surprise, 1.0)
        self.assertEqual(self.memory.fast.stats()["entries"], 1)
        recalled = self.memory.recall("वैज्ञानिक जानकारी", tenant_id="tenant-a")
        self.assertEqual(recalled["semantic_associative_memory"]["retrieval_status"], "NO_GRAPH_MATCH")
        self.assertEqual(len(recalled["fast_memory"]), 1)

    def test_observe_does_not_persist_without_consent_or_update_weights(self):
        result = self.memory.observe(
            "पानी का रासायनिक सूत्र H2O है।",
            tenant_id="tenant-a", source_id="source-h2o",
            source_label="local note", persistence_consent=False,
        )
        self.assertIsNone(result["episodic_persistence"])
        self.assertFalse(result["fast_memory"]["semantic_fact_created"])
        self.assertFalse(result["fast_memory"]["model_weights_updated"])
        self.assertEqual(self.memory.episodes.search("पानी H2O", tenant_id="tenant-a"), [])

    def test_explicit_consent_persists_but_does_not_assert_fact(self):
        result = self.memory.observe(
            "पानी का रासायनिक सूत्र H2O है।",
            tenant_id="tenant-a", source_id="source-h2o",
            source_label="reviewed note", persistence_consent=True,
        )
        self.assertTrue(result["episodic_persistence"]["created"])
        self.assertFalse(result["fast_memory"]["semantic_fact_created"])
        self.assertEqual(self.graph.stats()["edges"], 0)

    def test_memory_system_rejects_cross_tenant_graph_and_index_access(self):
        with self.assertRaises(PermissionError):
            self.memory.recall("private", tenant_id="tenant-b")
        with self.assertRaises(PermissionError):
            self.memory.observe(
                "private event", tenant_id="tenant-b", source_id="other",
                source_label="other tenant",
            )

    def test_forgetting_episode_also_clears_linked_fast_memory(self):
        result = self.memory.observe(
            "एक उपयोगी घटना सुरक्षित रखी गई।",
            tenant_id="tenant-a", source_id="episode-source",
            source_label="local notes", persistence_consent=True,
        )
        fast_id = result["fast_memory"]["memory_id"]
        episode_id = result["episodic_persistence"]["episode"]["episode_id"]
        self.assertGreaterEqual(len(self.memory.fast.search("उपयोगी घटना", tenant_id="tenant-a")), 1)
        forgotten = self.memory.forget_episode(episode_id, tenant_id="tenant-a")
        self.assertTrue(forgotten["episode_removed"])
        self.assertTrue(forgotten["fast_item_removed"])
        self.assertFalse(self.memory.fast.forget(fast_id, tenant_id="tenant-a"))

    def test_forget_source_clears_fast_and_episodic_records(self):
        self.memory.observe(
            "स्रोत से मिली उपयोगी जानकारी।",
            tenant_id="tenant-a", source_id="source-delete",
            source_label="local notes", persistence_consent=True,
        )
        result = self.memory.forget_source_episodes("source-delete", tenant_id="tenant-a")
        self.assertEqual(result["episodes_removed"], 1)
        self.assertEqual(result["fast_items_removed"], 1)

    def test_graph_retrieval_remains_existing_semantic_memory(self):
        self.graph.add_relation(
            "जल", "similar_to", "पानी",
            evidence_text="जल और पानी समानार्थी हैं。",
            source_id="approved-dictionary", source_label="reviewed dictionary",
            extraction_method="human_reviewed", confidence=0.99, verified=True,
        )
        recalled = self.memory.recall("जल", tenant_id="tenant-a")
        self.assertEqual(
            recalled["semantic_associative_memory"]["retrieval_status"],
            "GRAPH_CONTEXT_FOUND",
        )

    def test_episodic_ranking_prefers_query_coverage_over_recent_weak_match(self):
        import time

        query = "प्रकाश संश्लेषण क्लोरोफिल ऊर्जा"
        self.memory.episodes.record(
            tenant_id="tenant-a", content="ऊर्जा पर एक सामान्य नोट।",
            source_id="recent-weak", source_label="recent note",
            event_time=time.time() - 10, confidence=0.95, salience=0.9,
            persistence_consent=True,
        )
        self.memory.episodes.record(
            tenant_id="tenant-a",
            content="प्रकाश संश्लेषण में क्लोरोफिल प्रकाश ऊर्जा को अवशोषित करता है।",
            source_id="older-exact", source_label="biology reference",
            event_time=time.time() - 86400 * 30, confidence=0.8, salience=0.8,
            persistence_consent=True,
        )
        matches = self.memory.episodes.search(query, tenant_id="tenant-a", limit=4)
        self.assertEqual(matches[0]["source_id"], "older-exact")
        self.assertGreater(matches[0]["relevance_score"], matches[1]["relevance_score"])

    def test_fast_memory_search_exposes_relevance_ranking(self):
        self.memory.fast.observe(
            "ऊर्जा पर सामान्य टिप्पणी।", tenant_id="tenant-a",
            confidence=0.9, salience=0.8,
        )
        self.memory.fast.observe(
            "प्रकाश संश्लेषण में क्लोरोफिल प्रकाश ऊर्जा ग्रहण करता है।",
            tenant_id="tenant-a", confidence=0.8, salience=0.8,
        )
        matches = self.memory.fast.search(
            "प्रकाश संश्लेषण क्लोरोफिल ऊर्जा", tenant_id="tenant-a", limit=4
        )
        self.assertEqual(len(matches), 2)
        self.assertGreater(matches[0]["relevance_score"], matches[1]["relevance_score"])

    def test_memory_recall_uses_bounded_graph_and_retrieval_limits(self):
        class RecordingGraph:
            def __init__(self, wrapped):
                self.wrapped = wrapped
                self.last_bounds = None

            def retrieve_related(self, query, **kwargs):
                self.last_bounds = dict(kwargs)
                return self.wrapped.retrieve_related(query, **kwargs)

        recorder = RecordingGraph(self.graph)
        self.memory.graph = recorder
        self.memory.fast.graph = recorder
        result = self.memory.recall("जल ऊर्जा", tenant_id="tenant-a", limit=10)
        self.assertEqual(recorder.last_bounds["max_hops"], 1)
        self.assertEqual(recorder.last_bounds["max_nodes"], 8)
        self.assertEqual(recorder.last_bounds["max_edges"], 12)
        self.assertLessEqual(len(result["fast_memory"]), 3)
        self.assertLessEqual(len(result["episodic_memory"]), 4)
        self.assertLessEqual(result["retrieval_budget"]["document_limit"], 3)

    def test_replay_manifest_file_has_no_raw_episode_text(self):
        record = self.record()
        self.memory.episodes.review(
            record["episode"]["episode_id"], tenant_id="tenant-a",
            status="verified", reviewer="human-review", note="checked",
        )
        output = self.root / "replay" / "manifest.json"
        manifest = ReplayConsolidator(self.memory.episodes).prepare_manifest(
            tenant_id="tenant-a", output_path=output,
        )
        raw = output.read_text(encoding="utf-8")
        self.assertTrue(output.is_file())
        self.assertNotIn("सूर्य से पृथ्वी", raw)
        self.assertEqual(json.loads(raw)["record_count"], 1)
        self.assertTrue(manifest["manifest_sha256"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
