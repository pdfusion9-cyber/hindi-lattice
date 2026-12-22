import tempfile
import unittest
from pathlib import Path

from knowledge_awareness import KnowledgeAwarenessEngine


class KnowledgeAwarenessTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.engine = KnowledgeAwarenessEngine(self.root / "knowledge.sqlite3", tenant_id="tenant-a")

    def tearDown(self):
        self.tmp.cleanup()

    def test_exposure_is_not_mastery(self):
        state = self.engine.record_learning_outcome(
            "प्रकाश संश्लेषण", outcome="unassessed", assessor="exposure"
        )
        self.assertEqual(state["status"], "exposed_not_assessed")
        self.assertEqual(state["assessed_count"], 0)
        self.assertTrue(state["needs_learning"])

    def test_mastery_requires_repeated_success_and_multiple_sources(self):
        for _ in range(4):
            state = self.engine.record_learning_outcome(
                "algebra", outcome="demonstrated_correct",
                assessor="independent-check", evidence_source_id="quiz-source-a",
            )
        self.assertNotEqual(state["status"], "demonstrated_mastery")
        state = self.engine.record_learning_outcome(
            "algebra", outcome="demonstrated_correct",
            assessor="independent-check", evidence_source_id="quiz-source-b",
        )
        self.assertEqual(state["status"], "demonstrated_mastery")

    def test_wrong_answer_schedules_relearning(self):
        state = self.engine.record_learning_outcome(
            "fractions", outcome="incorrect", assessor="human-review",
            evidence_source_id="exam-paper", observed_at=1800000000,
        )
        self.assertEqual(state["status"], "needs_relearning")
        self.assertFalse(state["due_for_review"])
        self.assertGreater(state["next_review_at"], 1800000000)
        due = self.engine.knowledge_state(
            "fractions", now=1800000000 + 86401,
        )
        self.assertTrue(due["due_for_review"])

    def test_assessment_requires_provenance(self):
        with self.assertRaises(ValueError):
            self.engine.record_learning_outcome(
                "chemistry", outcome="demonstrated_correct", assessor="reviewer"
            )

    def test_reference_reuse_works_at_word_phrase_sentence_and_character_levels(self):
        text = "प्रकाश संश्लेषण में पौधे क्लोरोफिल से प्रकाश ऊर्जा ग्रहण करते हैं।"
        self.engine.ingest_reference(
            text, source_id="biology-book", source_label="Biology textbook",
            persistence_consent=True,
        )
        result = self.engine.search_references(
            "प्रकाश संश्लेषण में पौधे क्लोरोफिल से प्रकाश ऊर्जा ग्रहण करते हैं।"
        )
        self.assertTrue(result)
        self.assertIn("sentence", result[0]["matched_reference_levels"])
        self.assertIn("phrase", result[0]["matched_reference_levels"])
        self.assertIn("word", result[0]["matched_reference_levels"])
        self.assertIn("character", result[0]["matched_reference_levels"])

    def test_new_material_becomes_retrievable_not_mastered(self):
        result = self.engine.learn_material(
            "क्वांटम उलझाव में दो कणों की अवस्थाएँ परस्पर सहसंबद्ध होती हैं।",
            source_id="new-physics-note", source_label="Physics notes",
            persistence_consent=True, concepts=["क्वांटम उलझाव"],
        )
        self.assertEqual(
            result["before_learning"]["reference_status"],
            "NO_PRIOR_REFERENCE_NEW_MATERIAL_TO_LEARN",
        )
        self.assertEqual(
            result["after_learning"]["reference_status"],
            "PRIOR_REFERENCE_FOUND_REUSE_AND_EXTEND",
        )
        self.assertFalse(result["concept_mastery_changed"])
        self.assertFalse(result["model_weights_modified"])

    def test_references_are_tenant_isolated(self):
        self.engine.ingest_reference(
            "ध्वनि तरंगों के रूप में संचरित होती है।",
            source_id="physics-book", source_label="Physics", persistence_consent=True,
        )
        other = KnowledgeAwarenessEngine(self.root / "knowledge.sqlite3", tenant_id="tenant-b")
        self.assertEqual(other.search_references("ध्वनि तरंग"), [])
        with self.assertRaises(PermissionError):
            self.engine.search_references("ध्वनि", tenant_id="tenant-b")

    def test_persistence_needs_explicit_consent(self):
        with self.assertRaises(PermissionError):
            self.engine.ingest_reference(
                "new material", source_id="src", source_label="note"
            )

    def test_wrong_answer_reduces_mastery_and_correct_answer_builds_it(self):
        self.engine.record_learning_outcome(
            "logic", outcome="incorrect", assessor="reviewer",
            evidence_source_id="test-1",
        )
        low = self.engine.knowledge_state("logic")
        high = self.engine.record_learning_outcome(
            "logic", outcome="demonstrated_correct", assessor="reviewer",
            evidence_source_id="test-2",
        )
        self.assertGreater(high["mastery_estimate"], low["mastery_estimate"])

if __name__ == "__main__":
    unittest.main(verbosity=2)
