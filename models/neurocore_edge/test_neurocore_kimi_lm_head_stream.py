#!/usr/bin/env python3
"""Offline regression tests for streamed Kimi K3.1 LM-head logits."""
from __future__ import annotations

import hashlib
import json
import unittest
from unittest import mock

import numpy as np

import neurocore_kimi_lm_head_stream as lm
from neurocore_kimi_lm_head_stream import (
    HIDDEN_SIZE, LM_HEAD_TENSOR, MODEL_ID, REVISION,
    KimiLMHeadError, stream_lm_head_topk,
)


class FakeResponse:
    def __init__(self, data: bytes, content_range: str, *, status_code: int = 206):
        self.status_code = status_code
        self.headers = {
            "Content-Range": content_range,
            "Content-Length": str(len(data)),
        }
        self._data = data

    def iter_content(self, chunk_size):
        for start in range(0, len(self._data), chunk_size):
            yield self._data[start:start + chunk_size]

    def close(self):
        pass


class FakeSession:
    def __init__(self, shard: bytes, *, status_code: int = 206,
                 wrong_content_range: bool = False):
        self.shard = shard
        self.status_code = status_code
        self.wrong_content_range = wrong_content_range
        self.ranges: list[str] = []

    def get(self, url, *, headers, stream, timeout):
        requested = headers["Range"]
        self.ranges.append(requested)
        left, right = map(int, requested.split("=")[1].split("-"))
        data = self.shard[left:right + 1]
        total = len(self.shard)
        actual_range = f"bytes {left}-{right}/{total}"
        if self.wrong_content_range:
            actual_range = f"bytes {left + 1}-{right}/{total}"
        return FakeResponse(data, actual_range, status_code=self.status_code)


def tiny_catalog(vocab: int = 4):
    """Build a tiny, valid Safetensors BF16 head for offline tests."""
    data = np.zeros((vocab, HIDDEN_SIZE), dtype="<u2")
    data[0, 0] = 0x3F80  # 1.0
    data[1, 0] = 0x4000  # 2.0
    data[2, 0] = 0x4040  # 3.0
    data[3, 0] = 0x4080  # 4.0
    payload = data.tobytes()
    data_start = 4096
    offsets = [0, len(payload)]
    header_obj = {
        LM_HEAD_TENSOR: {
            "dtype": "BF16",
            "shape": [vocab, HIDDEN_SIZE],
            "data_offsets": offsets,
        }
    }
    header_json = json.dumps(header_obj, separators=(",", ":")).encode()
    # Safetensors' 8-byte prefix stores the complete padded header length,
    # not merely the unpadded JSON byte length.
    header_length = data_start - 8
    prefix = header_length.to_bytes(8, "little") + header_json
    if len(prefix) > data_start:
        raise AssertionError("test header exceeds reserved header area")
    # Safetensors permits JSON whitespace padding before the data section.
    prefix += b" " * (data_start - len(prefix))
    shard = prefix + payload
    record = {
        "name": LM_HEAD_TENSOR,
        "role": "output_head",
        "shape": [vocab, HIDDEN_SIZE],
        "dtype": "BF16",
        "storage_kind": "native",
        "layer": None,
        "expert": None,
        "shard": "tiny.safetensors",
        "payload_bytes": len(payload),
        "data_offsets": offsets,
        "payload_start": data_start,
        "payload_end": data_start + len(payload),
    }
    catalog = {
        "model_id": MODEL_ID,
        "revision": REVISION,
        "architecture": {"vocab_size": vocab, "hidden_size": HIDDEN_SIZE},
        "tensors": {LM_HEAD_TENSOR: record},
        "shards": {
            "tiny.safetensors": {
                "data_start": data_start,
                "shard_size": len(shard),
                "header_sha256": hashlib.sha256(prefix).hexdigest(),
            }
        },
    }
    return catalog, shard


class DecoderVectorArtifactTests(unittest.TestCase):
    def _write_json(self, payload):
        import tempfile
        from pathlib import Path
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        path = Path(temp.name) / "decoder-vector.json"
        path.write_text(json.dumps(payload, allow_nan=False) + "\\n", encoding="utf-8")
        return path

    def test_accepts_incremental_two_token_93_layer_artifact(self):
        from neurocore_kimi_lm_head_real_vector import read_decoder_vector
        vectors = [[float(i) for i in range(HIDDEN_SIZE)], [float(i + 1) for i in range(HIDDEN_SIZE)]]
        hashes = [
            hashlib.sha256(json.dumps(v, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
            for v in vectors
        ]
        payload = {
            "status": "PASS_REAL_KIMI_93_LAYER_INCREMENTAL_DECODER_VECTORS",
            "model_id": MODEL_ID, "revision": REVISION,
            "sequence_length": 2, "dimensions": [2, HIDDEN_SIZE],
            "token_ids": [56213, 30], "vectors": vectors,
            "decoder_vector_sha256s": hashes,
            "full_prompt_context_processed": False, "autoregressive_generation": False,
        }
        report, vector = read_decoder_vector(self._write_json(payload))
        self.assertEqual(report["sequence_length"], 2)
        self.assertEqual(vector, vectors[-1])

    def test_rejects_incremental_vector_hash_mismatch(self):
        from neurocore_kimi_lm_head_real_vector import read_decoder_vector
        vectors = [[0.0] * HIDDEN_SIZE, [1.0] * HIDDEN_SIZE]
        payload = {
            "status": "PASS_REAL_KIMI_93_LAYER_INCREMENTAL_DECODER_VECTORS",
            "model_id": MODEL_ID, "revision": REVISION,
            "sequence_length": 2, "dimensions": [2, HIDDEN_SIZE],
            "token_ids": [56213, 30], "vectors": vectors,
            "decoder_vector_sha256s": ["0" * 64, "0" * 64],
            "full_prompt_context_processed": False, "autoregressive_generation": False,
        }
        with self.assertRaisesRegex(RuntimeError, "SHA-256 mismatch"):
            read_decoder_vector(self._write_json(payload))


class StreamedLMHeadTests(unittest.TestCase):
    def _run_small_vocab(self, *args, **kwargs):
        with mock.patch.object(lm, "VOCAB_SIZE", 4):
            return stream_lm_head_topk(*args, **kwargs)

    def test_catalog_rejects_unpinned_revision(self):
        catalog, shard = tiny_catalog()
        catalog["revision"] = "wrong"
        with self.assertRaises(KimiLMHeadError):
            self._run_small_vocab(
                catalog, [0.0] * HIDDEN_SIZE,
                session=FakeSession(shard), vocab_end=4,
            )

    def test_range_reader_rejects_http_200_full_shard_fallback(self):
        catalog, shard = tiny_catalog()
        session = FakeSession(shard, status_code=200)
        with self.assertRaisesRegex(KimiLMHeadError, "full-shard fallback refused"):
            self._run_small_vocab(
                catalog, [0.0] * HIDDEN_SIZE,
                session=session, vocab_end=4,
            )
        self.assertEqual(len(session.ranges), 1)

    def test_range_reader_rejects_wrong_content_range(self):
        catalog, shard = tiny_catalog()
        session = FakeSession(shard, wrong_content_range=True)
        with self.assertRaisesRegex(KimiLMHeadError, "Content-Range mismatch"):
            self._run_small_vocab(
                catalog, [0.0] * HIDDEN_SIZE,
                session=session, vocab_end=4,
            )

    def test_invalid_chunk_geometry_is_rejected_before_io(self):
        catalog, shard = tiny_catalog()
        session = FakeSession(shard)
        with self.assertRaises(KimiLMHeadError):
            self._run_small_vocab(
                catalog, [0.0] * HIDDEN_SIZE,
                session=session, chunk_rows=0, vocab_end=4,
            )
        self.assertEqual(session.ranges, [])

    def test_invalid_hidden_vector_is_rejected_before_io(self):
        catalog, shard = tiny_catalog()
        session = FakeSession(shard)
        with self.assertRaises(KimiLMHeadError):
            self._run_small_vocab(
                catalog, [float("nan")] * HIDDEN_SIZE,
                session=session, vocab_end=4,
            )
        self.assertEqual(session.ranges, [])

    def test_streamed_logits_are_exact_and_matrix_is_not_materialized(self):
        catalog, shard = tiny_catalog()
        session = FakeSession(shard)
        vector = [0.0] * HIDDEN_SIZE
        vector[0] = 1.0
        report = self._run_small_vocab(
            catalog, vector, session=session, chunk_rows=2, top_k=3,
            vocab_start=0, vocab_end=4, sleep=lambda _: None,
        )
        self.assertEqual(report["status"], "PASS_KIMI_K31_STREAMED_LM_HEAD_LOGITS")
        self.assertEqual(report["logit_count"], 4)
        self.assertEqual(report["top_k"][0]["token_id"], 3)
        self.assertEqual(report["top_k"][0]["logit"], 4.0)
        self.assertEqual(report["top_k"][1]["token_id"], 2)
        self.assertTrue(report["complete_vocabulary_logits"])
        self.assertFalse(report["full_lm_head_tensor_downloaded"])
        self.assertFalse(report["full_shard_downloaded"])
        self.assertFalse(report["decoded_matrix_written_to_disk"])
        self.assertEqual(report["chunk_count"], 2)
        self.assertEqual(report["peak_bf16_chunk_bytes"], 2 * HIDDEN_SIZE * 2)
        self.assertEqual(report["peak_matrix_buffer_bytes"], 2 * HIDDEN_SIZE * 4)
        self.assertEqual(
            report["peak_numpy_chunk_working_bytes_estimate"],
            2 * (HIDDEN_SIZE * 10 + 4),
        )
        self.assertEqual(len(session.ranges), 3)  # Header plus two row chunks.


if __name__ == "__main__":
    unittest.main()
