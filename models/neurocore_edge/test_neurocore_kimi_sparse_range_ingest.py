#!/usr/bin/env python3
"""Unit tests for retry-safe and resumable sparse Kimi tensor range downloads."""
from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from neurocore_kimi_local_weight_runtime import (
    MODEL_ID, REVISION, INDEX_SHA256,
)
from neurocore_kimi_sparse_range_ingest import (
    SparseTensorRangeIngestor, LocalWeightError, LocalWeightUnavailable,
)


PAYLOAD = b"pinned tensor test bytes"
START = 64
END = START + len(PAYLOAD)
TOTAL = 1024
TENSOR = "model.layers.4.mlp.experts.7.gate_proj.weight_packed"
SHARD = "model-00001-of-00002.safetensors"


def catalog() -> dict:
    return {
        "model_id": MODEL_ID,
        "revision": REVISION,
        "index_sha256": INDEX_SHA256,
        "shards": {SHARD: {"shard_size": TOTAL}},
        "tensors": {
            TENSOR: {
                "name": TENSOR,
                "shard": SHARD,
                "payload_start": START,
                "payload_end": END,
                "payload_bytes": len(PAYLOAD),
            }
        },
    }


class Raw:
    def __init__(self, data: bytes):
        self.data = data
        self.position = 0

    def read(self, count: int = -1) -> bytes:
        if count < 0:
            count = len(self.data) - self.position
        value = self.data[self.position:self.position + count]
        self.position += len(value)
        return value


class Response:
    def __init__(self, status: int = 206, body: bytes = PAYLOAD,
                 content_range: str | None = None):
        self.status_code = status
        self.headers = {
            "Content-Range": content_range or f"bytes {START}-{END - 1}/{TOTAL}",
            "Content-Length": str(len(body)),
        }
        self.raw = Raw(body)
        self.closed = False

    def close(self) -> None:
        self.closed = True


class Session:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def get(self, url, headers, timeout, stream):
        self.calls.append((url, headers, timeout, stream))
        item = self.responses.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


class SparseRangeIngestTests(unittest.TestCase):
    def test_retry_after_connection_reset_then_cache_verified_payload(self):
        session = Session([
            ConnectionResetError("temporary reset"),
            Response(),
        ])
        sleeps = []
        with tempfile.TemporaryDirectory() as tmp:
            ingest = SparseTensorRangeIngestor(
                catalog(), tmp, session=session, max_attempts=3,
                backoff_base_seconds=0.01, sleep=sleeps.append,
            )
            result = ingest.fetch_tensor(TENSOR)
            self.assertEqual(result["bytes"], len(PAYLOAD))
            self.assertEqual(result["sha256"], hashlib.sha256(PAYLOAD).hexdigest())
            self.assertFalse(result["cache_hit"])
            self.assertEqual(len(session.calls), 2)
            self.assertEqual(len(sleeps), 1)

            # No network call for a verified cached range on a later pass.
            second = SparseTensorRangeIngestor(
                catalog(), tmp, session=Session([]), max_attempts=2,
                sleep=lambda _: None,
            ).fetch_tensor(TENSOR)
            self.assertTrue(second["cache_hit"])
            self.assertEqual(second["sha256"], result["sha256"])

    def test_transient_http_status_retries(self):
        session = Session([Response(status=503), Response()])
        with tempfile.TemporaryDirectory() as tmp:
            result = SparseTensorRangeIngestor(
                catalog(), tmp, session=session, max_attempts=2,
                backoff_base_seconds=0, sleep=lambda _: None,
            ).fetch_tensor(TENSOR)
            self.assertEqual(len(session.calls), 2)
            self.assertEqual(result["bytes"], len(PAYLOAD))

    def test_wrong_content_range_is_fatal_without_retry(self):
        session = Session([Response(content_range="bytes 0-10/1024"), Response()])
        with tempfile.TemporaryDirectory() as tmp:
            ingest = SparseTensorRangeIngestor(
                catalog(), tmp, session=session, max_attempts=3,
                sleep=lambda _: None,
            )
            with self.assertRaises(LocalWeightError):
                ingest.fetch_tensor(TENSOR)
            self.assertEqual(len(session.calls), 1)

    def test_truncated_body_retries_and_never_caches_partial(self):
        truncated = Response(body=PAYLOAD[:-3])
        # The server declares the full range length, then closes the stream early.
        truncated.headers["Content-Length"] = str(len(PAYLOAD))
        session = Session([truncated, Response()])
        with tempfile.TemporaryDirectory() as tmp:
            result = SparseTensorRangeIngestor(
                catalog(), tmp, session=session, max_attempts=2,
                backoff_base_seconds=0, sleep=lambda _: None,
            ).fetch_tensor(TENSOR)
            self.assertEqual(len(session.calls), 2)
            self.assertEqual(result["bytes"], len(PAYLOAD))
            self.assertEqual(result["sha256"], hashlib.sha256(PAYLOAD).hexdigest())

    def test_full_shard_response_is_refused(self):
        session = Session([Response(status=200)])
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(LocalWeightUnavailable):
                SparseTensorRangeIngestor(
                    catalog(), tmp, session=session, max_attempts=3,
                    sleep=lambda _: None,
                ).fetch_tensor(TENSOR)
            self.assertEqual(len(session.calls), 1)

    def test_corrupt_cache_is_removed_and_refetched(self):
        session = Session([Response()])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "payloads"
            root.mkdir()
            safe = hashlib.sha256(TENSOR.encode()).hexdigest()[:32] + ".bin"
            (root / safe).write_bytes(b"wrong cache")
            (root / safe).with_suffix(".json").write_text(json.dumps({
                "tensor_key": TENSOR,
                "source_shard": SHARD,
                "source_range": [START, END],
                "source_revision": REVISION,
                "index_sha256": INDEX_SHA256,
                "bytes": len(PAYLOAD),
                "sha256": hashlib.sha256(b"wrong cache").hexdigest(),
            }))
            result = SparseTensorRangeIngestor(
                catalog(), tmp, session=session, max_attempts=2,
                sleep=lambda _: None,
            ).fetch_tensor(TENSOR)
            self.assertFalse(result["cache_hit"])
            self.assertEqual(result["sha256"], hashlib.sha256(PAYLOAD).hexdigest())
            self.assertEqual(len(session.calls), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
