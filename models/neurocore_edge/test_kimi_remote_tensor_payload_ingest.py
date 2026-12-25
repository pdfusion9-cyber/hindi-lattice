"""Tests for bounded remote Kimi payload range ingestion."""
from __future__ import annotations

import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from kimi_remote_tensor_payload_ingest import (
    DEFAULT_REVISION, _download_range, ingest_remote_payload,
)


class FakeResponse:
    def __init__(self, status_code, headers, body):
        self.status_code = status_code
        self.headers = headers
        self.raw = io.BytesIO(body)
        self.closed = False

    def close(self):
        self.closed = True


class KimiRemoteTensorPayloadTests(unittest.TestCase):
    def make_manifests(self, root):
        atom = "a" * 32
        shard = "model-00001-of-00096.safetensors"
        tensor = {
            "source_model": "moonshotai/Kimi-K3.1-Pro",
            "source_revision": DEFAULT_REVISION,
            "index_sha256": "b" * 64,
            "source_shard": shard,
            "tensor_key": "model.layers.0.test.weight",
            "shape": [7],
            "stored_dtype": "U8",
            "data_offsets": [2, 9],
            "stored_bytes": 7,
            "atlas_atom_id": atom,
        }
        tensor_path = root / "kimi-all-tensors.jsonl"
        tensor_path.write_text(json.dumps(tensor) + "\n", encoding="utf-8")
        shard_path = root / "kimi-all-shards.json"
        shard_path.write_text(json.dumps([{
            "source_shard": shard, "shard_size_bytes": 109, "header_bytes": 100,
        }]), encoding="utf-8")
        return tensor_path, shard_path, atom

    def test_one_chunk_probe_is_bounded_and_resumable(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            tensor_manifest, shard_manifest, atom = self.make_manifests(root)
            calls = []

            def fake_range(url, start, end, token, total):
                calls.append((start, end, total))
                source = b"0123456789abcdef"
                if total != 109 or start < 100 or end >= 116:
                    raise AssertionError("unexpected fake shard byte range")
                return source[start - 100:end - 99]

            output = root / "store"
            state = root / "state.sqlite3"
            first = ingest_remote_payload(
                tensor_manifest, shard_manifest, state, output,
                revision=DEFAULT_REVISION, chunk_bytes=4, max_new_chunks=1,
                range_get=fake_range,
            )
            self.assertEqual(first["status"], "PAUSED_RESUMABLE")
            self.assertEqual(first["payload_bytes_downloaded_this_run"], 4)
            self.assertEqual(calls, [(102, 105, 109)])
            chunk_file = output / "blobs" / atom / "00000000.bin"
            self.assertEqual(chunk_file.read_bytes(), b"2345")

            second = ingest_remote_payload(
                tensor_manifest, shard_manifest, state, output,
                revision=DEFAULT_REVISION, chunk_bytes=4, max_new_chunks=1,
                range_get=fake_range,
            )
            self.assertEqual(second["payload_bytes_downloaded_this_run"], 3)
            self.assertEqual(second["previous_payload_bytes_verified"], 4)
            self.assertEqual(second["persisted_payload_bytes"], 7)
            self.assertEqual(calls[-1], (106, 108, 109))
            self.assertEqual((output / "blobs" / atom / "00000001.bin").read_bytes(), b"678")

    def test_rejects_resume_with_different_source_index(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            tensor_manifest, shard_manifest, _ = self.make_manifests(root)
            output = root / "store"
            state = root / "state.sqlite3"
            def fake_range(url, start, end, token, total):
                return b"x" * (end - start + 1)
            ingest_remote_payload(tensor_manifest, shard_manifest, state, output,
                                  chunk_bytes=4, max_new_chunks=1, range_get=fake_range)
            row = json.loads(tensor_manifest.read_text())
            row["index_sha256"] = "c" * 64
            tensor_manifest.write_text(json.dumps(row) + "\n")
            with self.assertRaisesRegex(ValueError, "resume DB identity mismatch"):
                ingest_remote_payload(tensor_manifest, shard_manifest, state, output,
                                      chunk_bytes=4, max_new_chunks=1, range_get=fake_range)


    def test_resume_db_rejects_different_worker_index(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            tensor_manifest, shard_manifest, _ = self.make_manifests(root)
            output = root / "store"
            state = root / "state.sqlite3"
            def fake_range(url, start, end, token, total):
                return b"x" * (end - start + 1)
            ingest_remote_payload(tensor_manifest, shard_manifest, state, output,
                                  worker_count=2, worker_index=0, chunk_bytes=4,
                                  max_new_chunks=1, range_get=fake_range)
            with self.assertRaisesRegex(ValueError, "resume DB identity mismatch"):
                ingest_remote_payload(tensor_manifest, shard_manifest, state, output,
                                      worker_count=2, worker_index=1, chunk_bytes=4,
                                      max_new_chunks=1, range_get=fake_range)

    def test_rejects_server_that_ignores_range(self):
        fake = FakeResponse(200, {"Content-Length": "4"}, b"data")
        with patch("kimi_remote_tensor_payload_ingest.requests.get", return_value=fake) as get:
            with self.assertRaisesRegex(RuntimeError, "refusing a full-shard response"):
                _download_range("https://example.invalid/model.safetensors", 10, 13, None, 100)
        self.assertTrue(fake.closed)
        self.assertEqual(get.call_args.kwargs["headers"]["Range"], "bytes=10-13")

    def test_rejects_content_range_from_another_revision_or_size(self):
        fake = FakeResponse(206, {
            "Content-Range": "bytes 10-13/101", "Content-Length": "4",
        }, b"data")
        with patch("kimi_remote_tensor_payload_ingest.requests.get", return_value=fake):
            with self.assertRaisesRegex(RuntimeError, "Content-Range mismatch"):
                _download_range("https://example.invalid/model.safetensors", 10, 13, None, 100)

    def test_manifest_rejects_tensor_past_shard_end(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            tensor_manifest, shard_manifest, _ = self.make_manifests(root)
            row = json.loads(tensor_manifest.read_text())
            row["data_offsets"] = [2, 20]
            row["stored_bytes"] = 18
            tensor_manifest.write_text(json.dumps(row) + "\n")
            with self.assertRaisesRegex(ValueError, "extends beyond shard"):
                ingest_remote_payload(
                    tensor_manifest, shard_manifest, root / "state.sqlite3", root / "store",
                    range_get=lambda url, start, end, token, total: b"x" * (end - start + 1),
                )


if __name__ == "__main__":
    unittest.main()
