from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import torch

from disk_kv_cache import DiskKVCache
from live_learning import LocalDocumentIndex, SnapshotRegistry, LiveLearningCoordinator


class FakePast:
    def __init__(self, layers):
        self.layers = layers

    def to_legacy_cache(self):
        return self.layers


class LiveLearningAndDiskKVTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.identity = {
            "model_id": "test/dhir-neurocore",
            "base_model_revision": "a" * 40,
            "tokenizer_vocab_sha256": "b" * 64,
            "adapter_sha256": None,
            "dtype": "torch.float32",
            "attention_implementation": "eager",
        }

    def tearDown(self):
        self.temp.cleanup()

    def make_kv(self, seq=4):
        key = torch.arange(seq * 8, dtype=torch.float32).reshape(1, 2, seq, 4)
        value = key + 0.5
        logits = torch.tensor([[0.1, 0.2, 0.7, 0.0]], dtype=torch.float32)
        return FakePast(((key, value),)), logits

    def test_disk_kv_roundtrip_exact_prompt_identity(self):
        cache = DiskKVCache(self.root / "kv")
        ids = torch.tensor([[1, 2, 3, 4]])
        mask = torch.ones_like(ids)
        past, logits = self.make_kv()
        key = cache.put(ids, past, logits, identity=self.identity, attention_mask=mask)
        entry = cache.get(ids, identity=self.identity, attention_mask=mask)
        self.assertIsNotNone(entry)
        self.assertEqual(entry.cache_key, key)
        self.assertEqual(entry.prompt_tokens, 4)
        self.assertTrue(torch.equal(entry.next_token_logits, logits))
        self.assertTrue(torch.equal(entry.past_key_values[0][0], past.layers[0][0]))
        self.assertTrue(torch.equal(entry.past_key_values[0][1], past.layers[0][1]))

    def test_disk_kv_miss_on_adapter_identity_change(self):
        cache = DiskKVCache(self.root / "kv")
        ids = [10, 20, 30, 40]
        past, logits = self.make_kv()
        cache.put(ids, past, logits, identity=self.identity)
        changed = {**self.identity, "adapter_sha256": "c" * 64}
        self.assertIsNone(cache.get(ids, identity=changed))

    def test_disk_kv_miss_on_token_or_mask_change(self):
        cache = DiskKVCache(self.root / "kv")
        ids = torch.tensor([[1, 2, 3, 4]])
        mask = torch.ones_like(ids)
        past, logits = self.make_kv()
        cache.put(ids, past, logits, identity=self.identity, attention_mask=mask)
        self.assertIsNone(cache.get(torch.tensor([[1, 2, 3, 5]]), identity=self.identity, attention_mask=mask))
        changed_mask = torch.tensor([[1, 1, 1, 0]])
        self.assertIsNone(cache.get(ids, identity=self.identity, attention_mask=changed_mask))

    def test_document_ingest_and_search(self):
        index = LocalDocumentIndex(self.root / "index")
        doc = self.root / "science.txt"
        doc.write_text("Quantum chemistry studies electrons and molecular energy levels.", encoding="utf-8")
        result = index.ingest(doc)
        self.assertEqual(result["status"], "INGESTED_LOCAL_ONLY")
        hits = index.search("quantum chemistry electrons", top_k=2)
        self.assertGreaterEqual(len(hits), 1)
        self.assertEqual(hits[0]["document_id"], result["document_id"])
        self.assertFalse(result["model_weights_updated"])

    def test_request_snapshot_is_immutable_until_next_request(self):
        registry = SnapshotRegistry(self.root / "snapshots")
        base = registry.register_base(
            base_model_id=self.identity["model_id"],
            base_model_revision=self.identity["base_model_revision"],
            tokenizer_vocab_sha256=self.identity["tokenizer_vocab_sha256"],
        )
        registry.promote(base)
        with registry.pin_request() as pinned:
            self.assertEqual(pinned.version, base.version)
            self.assertEqual(registry.pinned_counts()[base.version], 1)
        self.assertEqual(registry.pinned_counts(), {})
        self.assertEqual(registry.current().version, base.version)

    def test_background_ingestion_does_not_modify_weights(self):
        index = LocalDocumentIndex(self.root / "index")
        registry = SnapshotRegistry(self.root / "snapshots")
        registry.register_base(
            base_model_id=self.identity["model_id"],
            base_model_revision=self.identity["base_model_revision"],
            tokenizer_vocab_sha256=self.identity["tokenizer_vocab_sha256"],
        )
        coordinator = LiveLearningCoordinator(
            document_index=index, snapshot_registry=registry, max_workers=1
        )
        try:
            doc = self.root / "notes.md"
            doc.write_text("NeuroCore uses a frozen base and separate approved adapters.", encoding="utf-8")
            job = coordinator.submit_document(doc)
            future = coordinator._pending[job]
            result = future.result(timeout=10)
            status = coordinator.status(job)
            self.assertEqual(status["status"], "INGESTED_RETRIEVAL_READY")
            self.assertFalse(status["model_weights_updated"])
            self.assertGreater(result["chunk_count"], 0)
        finally:
            coordinator.shutdown()

    def test_training_rejected_without_explicit_approval(self):
        index = LocalDocumentIndex(self.root / "index")
        registry = SnapshotRegistry(self.root / "snapshots")
        coordinator = LiveLearningCoordinator(document_index=index, snapshot_registry=registry)
        try:
            rows = self.root / "rows.jsonl"
            rows.write_text('{"text":"sample"}\n', encoding="utf-8")
            approval = self.root / "approval.json"
            approval.write_text(json.dumps({"permissions": {"internal_training_allowed": False}}))
            with self.assertRaises(PermissionError):
                coordinator.train_adapter_async(
                    training_rows_path=rows,
                    approval_manifest_path=approval,
                    trainer=lambda **kwargs: {"ok": True},
                )
        finally:
            coordinator.shutdown()


if __name__ == "__main__":
    unittest.main(verbosity=2)
