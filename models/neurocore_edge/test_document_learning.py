from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from document_learning import (
    build_document_training_corpus,
    _split_documents,
    sha256_bytes,
)


class DocumentLearningCorpusTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.documents = self.root / "documents"
        self.documents.mkdir()
        self.output = self.root / "corpus"

    def tearDown(self):
        self.temp.cleanup()

    def write_document(self, name: str, text: str):
        doc_id = hashlib.sha256(name.encode()).hexdigest()[:24]
        directory = self.documents / doc_id
        directory.mkdir()
        text_sha = sha256_bytes(text.encode("utf-8"))
        source_sha = hashlib.sha256(("source:" + name).encode()).hexdigest()
        (directory / "extracted.txt").write_text(text, encoding="utf-8")
        manifest = {
            "document_id": doc_id,
            "source_label": name,
            "source_sha256": source_sha,
            "extracted_text_sha256": text_sha,
            "extracted_text_file": "extracted.txt",
            "status": "INGESTED_LOCAL_ONLY",
            "license_id": "CC-BY-4.0",
            "license_terms_url": "https://creativecommons.org/licenses/by/4.0/",
            "training_rights_confirmed": True,
            "personal_data_reviewed": True,
        }
        (directory / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False), encoding="utf-8"
        )

    def long_text(self, marker: str) -> str:
        return "\n".join(
            f"{marker} section {i}. This paragraph contains verified reference text "
            "for model learning. It states that the document is a local source and "
            "that no unreviewed claims should be added to the generated answer."
            for i in range(12)
        )

    def test_requires_three_explicit_consent_checks_and_local_only(self):
        self.write_document("notes.txt", self.long_text("A"))
        args = dict(
            documents_dir=self.documents, output_dir=self.output,
            training_consent=False, rights_confirmed=True,
            personal_data_reviewed=True, local_only=True,
        )
        with self.assertRaises(PermissionError):
            build_document_training_corpus(**args)
        args["training_consent"] = True
        args["rights_confirmed"] = False
        with self.assertRaises(PermissionError):
            build_document_training_corpus(**args)
        args["rights_confirmed"] = True
        args["personal_data_reviewed"] = False
        with self.assertRaises(PermissionError):
            build_document_training_corpus(**args)
        args["personal_data_reviewed"] = True
        args["local_only"] = False
        with self.assertRaises(PermissionError):
            build_document_training_corpus(**args)

    def test_builds_causal_text_corpus_with_provenance_and_no_upload(self):
        self.write_document("book-a.txt", self.long_text("A"))
        self.write_document("book-b.txt", self.long_text("B"))
        result = build_document_training_corpus(
            self.documents, self.output,
            training_consent=True, rights_confirmed=True,
            personal_data_reviewed=True, local_only=True,
            max_optimizer_steps=3,
        )
        self.assertEqual(result["objective"], "causal_language_model_next_token_prediction")
        self.assertFalse(result["training_performed"])
        self.assertFalse(result["model_weights_updated"])
        self.assertFalse(result["raw_documents_uploaded"])
        self.assertEqual(result["network_requests_made"], 0)
        train = [json.loads(line) for line in (self.output / "train.jsonl").read_text().splitlines()]
        validation = [json.loads(line) for line in (self.output / "validation.jsonl").read_text().splitlines()]
        self.assertTrue(train and validation)
        self.assertFalse({row["document_id"] for row in train} & {row["document_id"] for row in validation})
        approval = json.loads((self.output / "training_approval.json").read_text())
        self.assertTrue(approval["internal_training_allowed"])
        self.assertFalse(approval["commercial_training_allowed"])
        self.assertFalse(approval["public_redistribution_allowed"])
        self.assertEqual(approval["maximum_optimizer_steps"], 3)
        self.assertTrue(all("source_sha256" in row for row in train + validation))


    def test_rejects_document_without_per_source_rights(self):
        self.write_document("notes.txt", self.long_text("A"))
        manifest = next(self.documents.glob("*/manifest.json"))
        row = json.loads(manifest.read_text())
        row["training_rights_confirmed"] = False
        manifest.write_text(json.dumps(row), encoding="utf-8")
        with self.assertRaises(PermissionError):
            build_document_training_corpus(
                self.documents, self.output,
                training_consent=True, rights_confirmed=True,
                personal_data_reviewed=True, local_only=True,
            )

    def test_rows_include_fixed_instruction_and_response(self):
        self.write_document("book-a.txt", self.long_text("A"))
        self.write_document("book-b.txt", self.long_text("B"))
        build_document_training_corpus(
            self.documents, self.output, training_consent=True,
            rights_confirmed=True, personal_data_reviewed=True, local_only=True,
        )
        rows = [json.loads(line) for line in (self.output / "train.jsonl").read_text().splitlines()]
        self.assertTrue(all(row["prompt"] and row["response"] == row["text"] for row in rows))

    def test_single_document_uses_disjoint_chunks(self):
        docs = [{
            "document_id": "single",
            "source_sha256": "a" * 64,
            "text_sha256": "b" * 64,
            "source_label": "single.txt",
            "text": self.long_text("ONE"),
        }]
        train, validation, audit = _split_documents(
            docs, validation_fraction=0.2, chunk_chars=512
        )
        self.assertTrue(train and validation)
        self.assertEqual(audit["strategy"], "single_document_disjoint_chunk_holdout")
        self.assertFalse({row["id"] for row in train} & {row["id"] for row in validation})

    def test_corrupt_extracted_text_hash_is_rejected(self):
        self.write_document("book-a.txt", self.long_text("A"))
        manifest = next(self.documents.glob("*/manifest.json"))
        row = json.loads(manifest.read_text())
        row["extracted_text_sha256"] = "0" * 64
        manifest.write_text(json.dumps(row), encoding="utf-8")
        with self.assertRaises(ValueError):
            build_document_training_corpus(
                self.documents, self.output,
                training_consent=True, rights_confirmed=True,
                personal_data_reviewed=True, local_only=True,
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
