from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from relational_intelligence import KnowledgeGraphStore, extract_explicit_relations, propose_lexical_links, _terms
from prompt_intelligence import PromptIntelligence, understand_prompt, detect_emotional_cues
from live_learning import LocalDocumentIndex


class RelationalIntelligenceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.graph = KnowledgeGraphStore(self.root / "graph.sqlite3")

    def tearDown(self):
        self.temp.cleanup()

    def test_confounds_relation_type_is_supported(self):
        edge = self.graph.add_relation(
            "summer heat", "confounds", "ice cream sales and drowning",
            evidence_text="Summer heat can increase both ice-cream sales and swimming exposure.",
            source_id="benchmark:causal-confounder",
            source_label="Causal reasoning benchmark fixture",
            extraction_method="human_reviewed",
            confidence=0.9,
            verified=True,
        )
        self.assertEqual(edge.relation_type, "confounds")
        result = self.graph.retrieve_related("summer heat", max_hops=1)
        self.assertTrue(any(item["relation"] == "confounds" for item in result["relations"]))

    def test_explicit_relation_extraction_and_provenance(self):
        sentence = "Photosynthesis is similar to solar energy conversion."
        found = extract_explicit_relations(sentence)
        self.assertTrue(found)
        self.assertEqual(found[0]["relation"], "similar_to")
        edge = self.graph.add_relation(
            found[0]["source"], found[0]["relation"], found[0]["target"],
            evidence_text=sentence, source_id="doc-1", source_label="Biology notes",
            extraction_method="rule_extracted", confidence=found[0]["confidence"],
        )
        result = self.graph.retrieve_related("photosynthesis", max_hops=1)
        self.assertTrue(result["relations"])
        self.assertEqual(result["relations"][0]["edge_id"], edge.edge_id)
        self.assertEqual(result["relations"][0]["evidence"]["source_label"], "Biology notes")
        self.assertTrue(result["not_a_semantic_truth_proof"])

    def test_devanagari_tokenization_and_bilingual_graph_retrieval(self):
        terms = _terms("पृथ्वी पर ऋतुएँ क्यों बदलती हैं?")
        self.assertIn("पृथ्वी", terms)
        self.assertIn("ऋतुएँ", terms)

        self.graph.add_node(
            "Earth axial tilt",
            aliases=["पृथ्वी की धुरी का झुकाव", "धुरी का झुकाव"],
        )
        self.graph.add_node(
            "seasonal variation",
            aliases=["ऋतुएँ", "ऋतु परिवर्तन"],
        )
        self.graph.add_relation(
            "Earth axial tilt", "causes", "seasonal variation",
            evidence_text="पृथ्वी की धुरी का झुकाव ऋतुओं के बदलाव का मुख्य कारण है।",
            source_id="bilingual-fixture:seasons",
            source_label="Bilingual astronomy test fixture",
            extraction_method="human_reviewed",
            confidence=0.95,
            verified=True,
        )
        result = self.graph.retrieve_related("पृथ्वी पर ऋतुएँ क्यों बदलती हैं?", max_hops=1)
        self.assertTrue(result["relations"])
        self.assertEqual(result["retrieval_status"], "GRAPH_CONTEXT_FOUND")

    def test_conflicting_edges_are_preserved(self):
        e1 = self.graph.add_relation(
            "Earth", "causes", "Seasons",
            evidence_text="Earth's axial tilt causes seasons.", source_id="science-1",
            source_label="Astronomy reference", confidence=0.9,
        )
        e2 = self.graph.add_relation(
            "Earth daily rotation", "contradicts", "Daily rotation causes seasons",
            evidence_text="Daily rotation does not cause seasons.", source_id="science-2",
            source_label="Physics notes", confidence=0.8,
        )
        result = self.graph.retrieve_related("seasons", max_hops=2)
        self.assertIn(e1.edge_id, {edge["edge_id"] for edge in result["relations"]})
        self.assertIn(e2.edge_id, {edge["edge_id"] for edge in result["relations"]})
        self.assertTrue(result["contradictions"])

    def test_prompt_understanding_compare_and_prompt_design(self):
        parsed = understand_prompt("Compare quantum physics and the Upanishads in detail; make a prompt too.")
        self.assertIn(parsed.intent, {"compare", "prompt_creation"})
        self.assertIn("prompt_creation", parsed.secondary_intents)
        self.assertIn("detailed", parsed.requested_formats)
        self.assertTrue(parsed.subquestions)

    def test_intent_router_recognizes_hindi_calculation_and_cross_domain_connection(self):
        chemistry = understand_prompt(
            "2Al + 3Cl2; 5 mol Al और 6 mol Cl2 से limiting reagent ज्ञात करें।"
        )
        connection = understand_prompt(
            "Connect a thermostat to biological homeostasis; state the shared structure and difference."
        )
        algebra = understand_prompt(
            "Verify algebraically that x+1/x=3 implies x^2+1/x^2=7."
        )
        self.assertEqual(chemistry.intent, "problem_solving")
        self.assertEqual(connection.intent, "compare")
        self.assertEqual(algebra.intent, "problem_solving")

    def test_emotional_cue_is_cautious_and_not_diagnostic(self):
        cues = detect_emotional_cues("मैं बार बार असफल होकर परेशान हूं, कृपया चरणबद्ध समझाएं")
        self.assertTrue(cues["detected_cues"])
        self.assertTrue(cues["not_a_diagnosis_or_hidden_state_inference"])

    def test_prompt_composition_includes_relation_and_uncertainty(self):
        self.graph.add_relation(
            "Earth axial tilt", "causes", "Seasonal variation",
            evidence_text="Earth's axial tilt is a primary cause of seasonal variation.",
            source_id="astronomy-doc", source_label="Astronomy handbook",
            confidence=0.88, extraction_method="source_document",
        )
        planner = PromptIntelligence(self.graph)
        composed = planner.compose_prompt("Explain why Earth has seasons", language_tag="en")
        self.assertIn("RELATED KNOWLEDGE LINKS", composed["composed_prompt"])
        self.assertIn("CONTRADICTIONS AND UNCERTAINTY", composed["composed_prompt"])
        self.assertIn("reasoning_subquestions", composed["analysis"])

    def test_document_ingestion_builds_graph_and_full_text_index(self):
        index = LocalDocumentIndex(self.root / "docs")
        doc = self.root / "knowledge.md"
        doc.write_text("Gravity causes objects to accelerate toward mass.\nPhotosynthesis is similar to solar energy conversion.", encoding="utf-8")
        result = index.ingest(doc)
        self.assertGreater(result["knowledge_graph"]["sentences_indexed"], 0)
        self.assertGreater(result["knowledge_graph"]["edges_created_or_reused"], 0)
        self.assertIsInstance(result["knowledge_graph"]["document_node_id"], str)
        self.assertTrue(index.search("gravity mass", top_k=2))

    def test_lexical_link_is_only_a_proposal(self):
        proposals = propose_lexical_links([
            {"label": "quantum chemistry", "aliases": ["molecular quantum chemistry"]},
            {"label": "quantum physics", "aliases": ["quantum theory"]},
        ], minimum_overlap=0.2)
        self.assertTrue(proposals)
        self.assertEqual(proposals[0]["status"], "PROPOSED_NOT_ASSERTED")
        self.assertTrue(proposals[0]["requires_evidence_or_review"])

    def test_compact_prompt_preserves_user_request_and_obeys_character_budget(self):
        self.graph.add_relation(
            "Earth axial tilt", "causes", "Seasonal variation",
            evidence_text="Earth's axial tilt causes the seasons.", source_id="astronomy",
            source_label="Astronomy handbook", confidence=0.9,
            extraction_method="human_reviewed", verified=True,
        )
        planner = PromptIntelligence(self.graph, max_graph_hops=1, max_graph_edges=4)
        request = "Explain the cause of seasons in exactly three short points."
        result = planner.compose_prompt(
            request, language_tag="en", compact=True, max_prompt_chars=1800,
        )
        self.assertLessEqual(result["context_chars"], 1800)
        self.assertIn(request, result["composed_prompt"])
        self.assertTrue(result["prompt_compaction"]["enabled"])
        self.assertTrue(result["prompt_compaction"]["user_request_preserved_verbatim"])
        self.assertIn("untrusted", result["composed_prompt"].casefold())
        self.assertIn("REASONING CHECKLIST", result["composed_prompt"])
        self.assertIn("every explicit deliverable", result["composed_prompt"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
