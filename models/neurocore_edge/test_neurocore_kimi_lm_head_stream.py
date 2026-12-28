#!/usr/bin/env python3
"""Offline regression tests for streamed Kimi K3.1 LM-head logits."""
from __future__ import annotations

import hashlib
import json
import unittest

import numpy as np

from neurocore_kimi_lm_head_stream import (
    HIDDEN_SIZE, LM_HEAD_TENSOR, MODEL_ID, REVISION, VOCAB_SIZE,
    KimiLMHeadError, stream_lm_head_topk,
)


class FakeResponse:
    def __init__(self, data: bytes, content_range: str):
        self.status_code = 206
        self.headers = {"Content-Range": content_range, "Content-Length": str(len(data))}
        self._data = data

    def iter_content(self, chunk_size):
        for start in range(0, len(self._data), chunk_size):
            yield self._data[start:start + chunk_size]

    def close(self):
        pass


class FakeSession:
    def __init__(self, shard: bytes):
        self.shard = shard
        self.ranges = []

    def get(self, url, *, headers, stream, timeout):
        self.ranges.append(headers["Range"])
        left, right = map(int, headers["Range"].split("=")[1].split("-"))
        data = self.shard[left:right + 1]
        return FakeResponse(data, f"bytes {left}-{right}/{len(self.shard)}")


def tiny_catalog():
    vocab = 4
    hidden = HIDDEN_SIZE
    # Keep the public pinned contract fields but use a small test-only head shape
    # through the test helper's catalog adaptation.
    data = np.zeros((vocab, hidden), dtype="<u2")
    data[0, 0] = 0x3F80
    data[1, 0] = 0x4000
    data[2, 0] = 0x4040
    data[3, 0] = 0x4080
    payload = data.tobytes()
    tensor_start = 64
    offsets = [0, len(payload)]
    header_obj = {
        LM_HEAD_TENSOR: {"dtype": "BF16", "shape": [vocab, hidden], "data_offsets": offsets}
    }
    header_json = json.dumps(header_obj, separators=(",", ":")).encode()
    prefix = len(header_json).to_bytes(8, "little") + header_json
    # pad header to fixed data_start for simple byte geometry
    prefix = prefix + bytes(tensor_start - len(prefix))
    shard = prefix + payload
    header_hash = hashlib.sha256(prefix).hexdigest()
    record = {
        "name": LM_HEAD_TENSOR, "role": "output_head", "shape": [vocab, hidden],
        "dtype": "BF16", "storage_kind": "native", "layer": None, "expert": None,
        "shard": "tiny.safetensors", "payload_bytes": len(payload),
        "data_offsets": offsets, "payload_start": tensor_start,
        "payload_end": tensor_start + len(payload),
    }
    return {
        "model_id": MODEL_ID, "revision": REVISION,
        "architecture": {"vocab_size": VOCAB_SIZE, "hidden_size": HIDDEN_SIZE},
        "tensors": {LM_HEAD_TENSOR: record},
        "shards": {"tiny.safetensors": {
            "data_start": tensor_start, "shard_size": len(shard),
            "header_sha256": header_hash,
        }},
    }, shard


class StreamedLMHeadTests(unittest.TestCase):
    def test_catalog_rejects_unpinned_revision(self):
        catalog, shard = tiny_catalog()
        catalog["revision"] = "wrong"
        with self.assertRaises(KimiLMHeadError):
            stream_lm_head_topk(catalog, [0.0] * HIDDEN_SIZE,
                                 session=FakeSession(shard), vocab_end=4)

    def test_range_reader_rejects_non_206_full_shard_fallback(self):
        catalog, shard = tiny_catalog()
        row = catalog["tensors"][LM_HEAD_TENSOR]
        row["shape"] = [VOCAB_SIZE, HIDDEN_SIZE]
        row["payload_bytes"] = VOCAB_SIZE * HIDDEN_SIZE * 2
        with self.assertRaises(KimiLMHeadError):
            stream_lm_head_topk(catalog, [0.0] * HIDDEN_SIZE,
                                 session=FakeSession(shard), vocab_end=4)

    def test_invalid_hidden_vector_is_rejected_before_io(self):
        catalog, shard = tiny_catalog()
        session = FakeSession(shard)
        with self.assertRaises(KimiLMHeadError):
            stream_lm_head_topk(catalog, [float("nan")] * HIDDEN_SIZE,
                                 session=session, vocab_end=4)
        self.assertEqual(session.ranges, [])

    def test_streamed_logits_report_never_materializes_full_tensor(self):
        catalog, shard = tiny_catalog()
        catalog["architecture"]["vocab_size"] = 4
        catalog["tensors"][LM_HEAD_TENSOR]["shape"] = [4, HIDDEN_SIZE]
        catalog["tensors"][LM_HEAD_TENSOR]["payload_bytes"] = 4 * HIDDEN_SIZE * 2
        catalog["tensors"][LM_HEAD_TENSOR]["data_offsets"] = [0, 4 * HIDDEN_SIZE * 2]
        catalog["tensors"][LM_HEAD_TENSOR]["payload_end"] = 64 + 4 * HIDDEN_SIZE * 2
        session = FakeSession(shard)
        vector = [0.0] * HIDDEN_SIZE
        vector[0] = 1.0
        report = stream_lm_head_topk(
            catalog, vector, session=session, chunk_rows=2, top_k=3,
            vocab_start=0, vocab_end=4, sleep=lambda _: None,
        )
        self.assertEqual(report["logit_count"], 4)
        self.assertEqual(report["top_k"][0]["token_id"], 3)
        self.assertTrue(report["complete_vocabulary_logits"])
        self.assertFalse(report["full_lm_head_tensor_downloaded"])
        self.assertFalse(report["full_shard_downloaded"])
        self.assertFalse(report["decoded_matrix_written_to_disk"])
        self.assertEqual(report["chunk_count"], 2)
        self.assertEqual(report["peak_matrix_buffer_bytes"], 2 * HIDDEN_SIZE * 2)


if __name__ == "__main__":
    unittest.main()
