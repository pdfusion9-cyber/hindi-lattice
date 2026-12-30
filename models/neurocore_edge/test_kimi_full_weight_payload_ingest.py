#!/usr/bin/env python3
"""Offline synthetic tests for NCPAY2 writer, reader and merge checks."""
from __future__ import annotations
import hashlib
import json
import tempfile
import unittest
import zlib
from pathlib import Path
import kimi_full_weight_payload_ingest as ingest


def write_part(path: Path, worker_id: int, tensor_name: str, payload: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        stream.write(ingest.MAGIC)
        chunks = []
        chunks.append(ingest.write_record(stream, tensor_name, 0, 128, payload, 6))
    return {
        "schema": ingest.SCHEMA,
        "status": "PASS_SELF_CONTAINED_WEIGHT_PAYLOAD_WORKER",
        "model_id": ingest.MODEL_ID,
        "source_revision": ingest.REVISION,
        "index_sha256": ingest.EXPECTED_INDEX_SHA256,
        "worker_count": 20,
        "worker_id": worker_id,
        "assigned_tensor_count": 1,
        "tensor_count_ingested": 1,
        "raw_weight_payload_bytes": len(payload),
        "zlib_payload_bytes": chunks[0]["compressed_bytes"],
        "archive_part_bytes": path.stat().st_size,
        "archive_part_sha256": ingest.sha256_file(path),
        "tensor_records": [{
            "tensor": tensor_name, "worker_id": worker_id,
            "source_shard": "test-shard.safetensors", "dtype": "U8", "shape": [len(payload)],
            "source_payload_start": 128, "source_payload_bytes": len(payload),
            "source_payload_sha256": hashlib.sha256(payload).hexdigest(), "chunks": chunks,
        }],
    }


class PayloadIngestTests(unittest.TestCase):
    def test_chunk_roundtrip_zlib_and_hash(self):
        raw = b"NeuroCore tensor sample " * 3000
        with tempfile.TemporaryDirectory() as d:
            part = Path(d) / "part"
            with part.open("wb") as stream:
                stream.write(ingest.MAGIC)
                record = ingest.write_record(stream, "tensor.x", 0, 128, raw, 6)
            self.assertEqual(record["raw_sha256"], hashlib.sha256(raw).hexdigest())
            self.assertEqual(record["archive_offset"], len(ingest.MAGIC))
            with part.open("rb") as stream:
                stream.seek(record["archive_offset"])
                hlen = int.from_bytes(stream.read(4), "little")
                header = json.loads(stream.read(hlen))
                clen = int.from_bytes(stream.read(8), "little")
                packed = stream.read(clen)
            self.assertEqual(header["tensor"], "tensor.x")
            self.assertEqual(zlib.decompress(packed), raw)

    def test_merge_rejects_missing_workers(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ingest.PayloadIngestError):
                ingest.merge(Path(d), Path(d) / "out.ncpay", expected_tensor_count=20)

    def test_pinned_model_constants(self):
        self.assertEqual(ingest.MODEL_ID, "moonshotai/Kimi-K3.1-Pro")
        self.assertEqual(len(ingest.REVISION), 40)
        self.assertEqual(len(ingest.EXPECTED_INDEX_SHA256), 64)

    def test_synthetic_archive_random_access_extract_exact_bytes(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            payloads = [b"tensor0/" + bytes(range(256)) * 128, b"tensor1/" + b"Q" * 19000]
            for i in range(20):
                payload = payloads[i] if i < 2 else (f"worker-{i}-".encode() * 700)
                name = f"tensor.{i}"
                part = root / f"kimi-payload-worker-{i:02d}.ncpay.part"
                report = write_part(part, i, name, payload)
                (root / f"kimi-payload-worker-{i:02d}.json").write_text(json.dumps(report))
            archive = root / "merged.ncpay"
            ingest.merge(root, archive, expected_tensor_count=20)
            with ingest.KimiSelfContainedPayloadArchive(archive) as reader:
                self.assertEqual(len(reader.list_tensors()), 20)
                for i in range(20):
                    out = root / "extract" / f"tensor-{i}.bin"
                    report = reader.extract_tensor(f"tensor.{i}", out)
                    self.assertEqual(out.read_bytes(), (payloads[i] if i < 2 else f"worker-{i}-".encode() * 700))
                    self.assertTrue(report["bit_exact"])
                    self.assertFalse(report["source_fetch_required"])

    def test_reader_detects_compressed_payload_corruption(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for i in range(20):
                payload = (f"corrupt-test-worker-{i}-".encode() * 1000)
                part = root / f"kimi-payload-worker-{i:02d}.ncpay.part"
                report = write_part(part, i, f"tensor.{i}", payload)
                (root / f"kimi-payload-worker-{i:02d}.json").write_text(json.dumps(report))
            archive = root / "merged.ncpay"
            ingest.merge(root, archive, expected_tensor_count=20)
            with ingest.KimiSelfContainedPayloadArchive(archive) as reader:
                tensor = reader.tensors["tensor.0"]
                part = reader.parts[0]
                absolute = reader.data_start + int(part["data_offset"]) + int(tensor["chunks"][0]["archive_offset"])
                with archive.open("r+b") as stream:
                    stream.seek(absolute + int(tensor["chunks"][0]["record_bytes"]) - 1)
                    b = stream.read(1)
                    stream.seek(-1, 1)
                    stream.write(bytes([b[0] ^ 0xFF]))
            with ingest.KimiSelfContainedPayloadArchive(archive) as reader:
                with self.assertRaises(ingest.PayloadIngestError):
                    list(reader.iter_tensor_bytes("tensor.0"))


if __name__ == "__main__":
    unittest.main()
