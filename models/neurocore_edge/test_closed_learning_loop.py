from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from closed_learning_loop import NeuroCoreClosedLearningLoop
from knowledge_awareness import KnowledgeAwarenessEngine
from memory_consolidation import NeuroCoreMemorySystem
from relational_intelligence import KnowledgeGraphStore


class EmptyDocumentIndex:
    def search(self, query: str, *, top_k: int = 5):
        return []


class ClosedLearningLoopTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.awareness = KnowledgeAwarenessEngine(
            self.root / "awareness.sqlite3", tenant_id="tenant-a"
        )
        graph = KnowledgeGraphStore(self.root / "graph.sqlite3")
        self.memory = NeuroCoreMemorySystem(
            self.root / "memory", tenant_id="tenant-a",
            graph=graph, document_index=EmptyDocumentIndex(),
        )
        self.loop = NeuroCoreClosedLearningLoop(
            self.awareness, tenant_id="tenant-a", memory_system=self.memory
        )

    def tearDown(self):
        self.temp.cleanup()

    def test_prepare_cycle_includes_reference_and_due_recall_without_scoring(self):
        self.awareness.ingest_reference(
            "प्रकाश संश्लेषण में क्लोरोफिल प्रकाश ऊर्जा ग्रहण करता है।",
            source_id="biology-source", source_label="Biology",
            persistence_consent=True,
        )
        self.awareness.record_learning_outcome(
            "प्रकाश संश्लेषण", outcome="incorrect", assessor="independent-checker",
            evidence_source_id="quiz-a", observed_at=1_800_000_000,
        )
        cycle = self.loop.prepare_cycle(
            "प्रकाश संश्लेषण में क्लोरोफिल प्रकाश ऊर्जा ग्रहण करता है।",
            concepts=["प्रकाश संश्लेषण", "नया शब्द"],
            now=1_800_000_000 + 86_401,
        )
        self.assertTrue(cycle["knowledge_awareness"]["reference_matches"])
        self.assertEqual(len(cycle["due_for_spaced_recall"]), 1)
        state = self.awareness.knowledge_state(
            "नया शब्द", now=1_800_000_000 + 86_401
        )
        self.assertEqual(state["exposure_count"], 0)
        self.assertEqual(state["assessed_count"], 0)
        self.assertTrue(cycle["independent_validator_required"])
        self.assertFalse(cycle["model_self_report_counts_as_evidence"])

    def test_failed_answer_requires_independent_check_and_revision(self):
        with self.assertRaises(PermissionError):
            self.loop.assess_attempt(
                "stoichiometry", "Incorrect draft", {"status": "FAIL"},
                assessor="deterministic-checker", evidence_source_id="case-R02",
            )
        result = self.loop.assess_attempt(
            "stoichiometry", "Incorrect draft",
            {"status": "FAIL", "independent": True,
             "feedback": "Limiting reagent and product amount are wrong.",
             "checks": {"limiting_reagent": False}},
            assessor="deterministic-checker", evidence_source_id="case-R02",
            now=1_800_000_000,
        )
        self.assertEqual(result["status"], "REVISION_REQUIRED")
        self.assertTrue(result["revision_required"])
        self.assertIn("fresh independent validation", result["revision_instruction"])
        self.assertEqual(result["concept_state"]["status"], "needs_relearning")
        self.assertFalse(result["model_weights_modified"])

    def test_successful_assessments_need_multiple_attempts_and_sources_for_mastery(self):
        for index in range(4):
            self.loop.assess_attempt(
                "algebra", "A verified derivation.",
                {"status": "PASS", "independent": True},
                assessor="external-math-checker",
                evidence_source_id="math-source-a",
                now=1_800_000_000 + index,
            )
        self.assertNotEqual(
            self.awareness.knowledge_state("algebra")["status"],
            "demonstrated_mastery",
        )
        result = self.loop.assess_attempt(
            "algebra", "A verified derivation.",
            {"status": "PASS", "independent": True},
            assessor="external-math-checker",
            evidence_source_id="math-source-b",
            now=1_800_000_100,
        )
        self.assertEqual(result["concept_state"]["status"], "demonstrated_mastery")

    def test_not_scoped_does_not_count_as_assessed(self):
        result = self.loop.assess_attempt(
            "unscoped topic", "An answer", {"status": "NOT_SCOPED"},
            assessor="scope-checker",
        )
        self.assertEqual(result["status"], "ASSESSMENT_NOT_SCOPED")
        self.assertEqual(result["concept_state"]["assessed_count"], 0)
        self.assertFalse(result["revision_required"])

    def test_due_review_query_is_read_only_and_tenant_bound(self):
        self.awareness.record_learning_outcome(
            "fractions", outcome="incorrect", assessor="reviewer",
            evidence_source_id="quiz-a", observed_at=1_800_000_000,
        )
        self.assertEqual(
            self.awareness.due_for_review(now=1_800_000_000 + 86_399), []
        )
        due = self.awareness.due_for_review(now=1_800_000_000 + 86_400)
        self.assertEqual([item["concept"] for item in due], ["fractions"])
        self.assertEqual(due[0]["assessed_count"], 1)
        with self.assertRaises(PermissionError):
            self.awareness.due_for_review(tenant_id="tenant-b")

    def test_consolidation_uses_verified_only_manifest_without_training(self):
        record = self.memory.episodes.record(
            tenant_id="tenant-a", content="A fact for review.",
            source_id="reviewed-source", source_label="local note",
            persistence_consent=True,
        )
        self.memory.episodes.review(
            record["episode"]["episode_id"], tenant_id="tenant-a",
            status="verified", reviewer="human-reviewer",
            note="Checked against source.",
        )
        manifest = self.loop.prepare_consolidation()
        self.assertEqual(manifest["record_count"], 1)
        self.assertFalse(manifest["raw_episode_text_in_manifest"])
        self.assertFalse(manifest["training_performed"])
        self.assertFalse(manifest["training_authorized"])
        self.assertFalse(manifest["base_weights_modified"])

    def test_new_material_requires_consent_and_is_not_mastery(self):
        with self.assertRaises(PermissionError):
            self.loop.learn_new_material(
                "नया वैज्ञानिक सिद्धांत।", source_id="new-source",
                source_label="local note", persistence_consent=False,
                concepts=["नया सिद्धांत"],
            )
        result = self.loop.learn_new_material(
            "नया वैज्ञानिक सिद्धांत।", source_id="new-source",
            source_label="local note", persistence_consent=True,
            concepts=["नया सिद्धांत"],
        )
        self.assertEqual(
            result["status"], "NEW_MATERIAL_STORED_AS_RETRIEVABLE_REFERENCE"
        )
        self.assertFalse(result["concept_mastery_changed"])
        self.assertFalse(result["model_weights_modified"])

    def test_loop_rejects_cross_tenant_storage(self):
        other = KnowledgeAwarenessEngine(
            self.root / "other.sqlite3", tenant_id="tenant-b"
        )
        with self.assertRaises(PermissionError):
            NeuroCoreClosedLearningLoop(
                other, tenant_id="tenant-a", memory_system=self.memory
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
