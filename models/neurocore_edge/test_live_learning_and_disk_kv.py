from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import torch

from disk_kv_cache import DiskKVCache
from live_learning import LocalDocumentIndex, SnapshotRegistry, LiveLearningCoordinator
from prompt_aware_inference import generate_prompt_aware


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

    def test_prompt_aware_inference_exposes_disk_cache_and_live_retrieval(self):
        index = LocalDocumentIndex(self.root / "index")
        doc = self.root / "notes.txt"
        doc.write_text("NeuroCore retrieval should cite local notes when relevant.", encoding="utf-8")
        index.ingest(doc)
        registry = SnapshotRegistry(self.root / "snapshots")
        base = registry.register_base(
            base_model_id=self.identity["model_id"],
            base_model_revision=self.identity["base_model_revision"],
            tokenizer_vocab_sha256=self.identity["tokenizer_vocab_sha256"],
        )
        registry.promote(base)

        class FakeTokenizer:
            eos_token_id = 3
            def __call__(self, text, return_tensors="pt", truncation=True, max_length=None):
                return {"input_ids": torch.tensor([[1, 2, 3, 4]]), "attention_mask": torch.ones((1, 4), dtype=torch.long)}
            def decode(self, ids, skip_special_tokens=True):
                return "test generated response"

        class FakeBackbone(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.zeros(1))
                self.calls = 0
            def forward(self, input_ids, attention_mask=None, use_cache=True, past_key_values=None):
                self.calls += 1
                seq = int(input_ids.shape[-1]) if past_key_values is None else int(input_ids.shape[-1]) + int(past_key_values[0][0].shape[-2])
                key = torch.zeros((1, 1, seq, 2), dtype=torch.float32)
                value = torch.ones_like(key)
                logits = torch.tensor([[[0.0, 0.0, 1.0, 0.0]]], dtype=torch.float32)
                return type("Output", (), {"past_key_values": ((key, value),), "logits": logits})()

        model = FakeBackbone()
        cache = DiskKVCache(self.root / "kv")
        first = generate_prompt_aware(
            model, FakeTokenizer(), "NeuroCore retrieval notes",
            disk_kv_cache=cache, cache_identity=self.identity,
            live_document_index=index, snapshot_registry=registry,
            disk_cache_max_new_tokens=1,
        )
        second = generate_prompt_aware(
            model, FakeTokenizer(), "NeuroCore retrieval notes",
            disk_kv_cache=cache, cache_identity=self.identity,
            live_document_index=index, snapshot_registry=registry,
            disk_cache_max_new_tokens=1,
        )
        self.assertEqual(first["disk_kv_cache"]["cache_status"], "MISS_PREFILL_STORED")
        self.assertEqual(second["disk_kv_cache"]["cache_status"], "HIT_PREFILL_REUSED")
        self.assertTrue(first["disk_kv_cache"]["final_kv_state_persisted"])
        self.assertEqual(first["disk_kv_cache"]["persisted_tokens"], 5)
        self.assertEqual(first["disk_kv_cache"]["fed_generated_tokens"], 1)
        # Prompt-aware inference pins a snapshot identity for the request;
        # the final KV entry must be looked up with that exact returned identity,
        # not the unpinned base identity passed by the caller.
        final_entry = cache.get(
            torch.tensor([[1, 2, 3, 4, 2]]),
            identity=first["disk_kv_cache"]["cache_identity_snapshot"],
            attention_mask=torch.ones((1, 5), dtype=torch.long),
        )
        self.assertIsNotNone(final_entry)
        self.assertEqual(final_entry.prompt_tokens, 5)
        self.assertTrue(second["live_learning"]["new_document_data_used_for_retrieval"])
        self.assertEqual(second["live_learning"]["snapshot_version_pinned"], base.version)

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
