#!/usr/bin/env python3
"""Synthetic archive tests for the portable NCPAY2 reader.

The fixture builder is intentionally standard-library-only. It does not import
the network-backed full-weight ingestion path.
"""
import hashlib
import json
import struct
import tempfile
import unittest
import zlib
from pathlib import Path

import neurocore_ncpay2_mobile as mobile

MAGIC = bytes((78, 67, 80, 65, 89, 50, 0, 0))
SCHEMA = "neurocore.kimi.self_contained_weight_payload.v2"
MODEL_ID = "moonshotai/Kimi-K3.1-Pro"
REVISION = "c51ef0766d2cef8b78c972f97710245f9866c939"
INDEX_SHA256 = "6500b553254ae3955e19bbf93d8cf3eee17101df4430493b33ce44d8ea1e2925"


def make_record(tensor_name, chunk_index, source_offset, raw):
    compressed = zlib.compress(raw, 6)
    raw_hash = hashlib.sha256(raw).hexdigest()
    header = json.dumps({
        "tensor": tensor_name,
        "chunk": chunk_index,
        "source_offset": source_offset,
        "raw_bytes": len(raw),
        "compressed_bytes": len(compressed),
        "raw_sha256": raw_hash,
        "codec": "zlib",
    }, sort_keys=True, separators=(",", ":")).encode("utf-8")
    record = (
        struct.pack("<I", len(header))
        + header
        + struct.pack("<Q", len(compressed))
        + compressed
    )
    return record, {
        "chunk_index": chunk_index,
        "source_offset": source_offset,
        "raw_bytes": len(raw),
        "compressed_bytes": len(compressed),
        "raw_sha256": raw_hash,
        "chunk_header_sha256": hashlib.sha256(header).hexdigest(),
        "archive_offset": 0,
        "record_bytes": len(record),
    }


def create_fixture(root: Path, corrupt=False):
    payloads = {}
    worker_parts = []
    tensor_records = []
    part_blobs = []

    for worker in range(20):
        name = f"tensor.layer{worker}.weight"
        payload = (f"layer-{worker}-exact-payload-".encode("utf-8") * (170 + worker))
        payloads[name] = payload
        part = bytearray(MAGIC)
        chunks = []
        for chunk_index, start in enumerate(range(0, len(payload), 1024)):
            block = payload[start:start + 1024]
            record, chunk = make_record(name, chunk_index, 256 + start, block)
            chunk["archive_offset"] = len(part)
            part.extend(record)
            chunks.append(chunk)

        part_blob = bytes(part)
        worker_parts.append({
            "worker_id": worker,
            "file": f"worker-{worker:02d}.ncpay.part",
            "bytes": len(part_blob),
            "sha256": hashlib.sha256(part_blob).hexdigest(),
            "data_offset": sum(len(x) for x in part_blobs),
        })
        part_blobs.append(part_blob)
        tensor_records.append({
            "tensor": name,
            "worker_id": worker,
            "source_shard": "synthetic.safetensors",
            "dtype": "U8",
            "shape": [len(payload)],
            "source_payload_start": 256,
            "source_payload_bytes": len(payload),
            "source_payload_sha256": hashlib.sha256(payload).hexdigest(),
            "chunks": chunks,
        })

    manifest = {
        "schema": SCHEMA,
        "status": "PASS_SELF_CONTAINED_FULL_WEIGHT_PAYLOAD_ARCHIVE",
        "model_id": MODEL_ID,
        "source_revision": REVISION,
        "index_sha256": INDEX_SHA256,
        "worker_count": 20,
        "tensor_count": len(tensor_records),
        "raw_weight_payload_bytes": sum(len(x) for x in payloads.values()),
        "worker_parts": worker_parts,
        "tensor_records": tensor_records,
    }
    manifest_bytes = json.dumps(
        manifest, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    archive = root / "synthetic.ncpay"
    with archive.open("wb") as stream:
        stream.write(MAGIC)
        stream.write(struct.pack("<Q", len(manifest_bytes)))
        stream.write(manifest_bytes)
        for part_blob in part_blobs:
            stream.write(part_blob)

    if corrupt:
        with mobile.NCPAY2Reader(archive) as reader:
            tensor = reader.tensors["tensor.layer0.weight"]
            part = reader.parts[0]
            absolute = (
                reader.data_start
                + part["data_offset"]
                + tensor["chunks"][0]["archive_offset"]
            )
            record_bytes = tensor["chunks"][0]["record_bytes"]
        with archive.open("r+b") as stream:
            stream.seek(absolute + record_bytes - 1)
            value = stream.read(1)
            stream.seek(-1, 1)
            stream.write(bytes([value[0] ^ 0x80]))
    return archive, payloads


class MobileReaderTests(unittest.TestCase):
    def test_offline_extract_exact_all_20_tensors(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            archive, payloads = create_fixture(root)
            with mobile.NCPAY2Reader(archive) as reader:
                self.assertEqual(len(reader.list_tensors()), 20)
                result = reader.verify()
                self.assertEqual(result["tensor_count_verified"], 20)
                self.assertEqual(
                    result["payload_bytes_verified"],
                    sum(len(payload) for payload in payloads.values()),
                )
                for name, expected in payloads.items():
                    output = root / "extract" / (name.replace(".", "_") + ".bin")
                    report = reader.extract_tensor(name, output)
                    self.assertEqual(output.read_bytes(), expected)
                    self.assertEqual(report["sha256"], hashlib.sha256(expected).hexdigest())
                    self.assertTrue(report["bit_exact"])
                    self.assertFalse(report["network_required"])

    def test_rejects_corrupt_compressed_chunk(self):
        with tempfile.TemporaryDirectory() as temp:
            archive, _ = create_fixture(Path(temp), corrupt=True)
            with mobile.NCPAY2Reader(archive) as reader:
                with self.assertRaises(mobile.NCPAY2Error):
                    list(reader.iter_tensor("tensor.layer0.weight"))

    def test_rejects_truncated_archive(self):
        with tempfile.TemporaryDirectory() as temp:
            archive, _ = create_fixture(Path(temp))
            short = Path(temp) / "truncated.ncpay"
            short.write_bytes(archive.read_bytes()[:40])
            with self.assertRaises(mobile.NCPAY2Error):
                mobile.NCPAY2Reader(short)


if __name__ == "__main__":
    unittest.main()
