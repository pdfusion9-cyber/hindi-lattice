#!/usr/bin/env python3
"""Synthetic archive tests for the portable NCPAY2 reader."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
import kimi_full_weight_payload_ingest as writer
import neurocore_ncpay2_mobile as mobile


def create_fixture(root: Path, corrupt=False):
    payloads = {}
    reports = []
    for worker in range(20):
        name = f"tensor.layer{worker}.weight"
        payload = (f"layer-{worker}-exact-payload-".encode() * (600 + worker))
        payloads[name] = payload
        part = root / f"kimi-payload-worker-{worker:02d}.ncpay.part"
        with part.open("wb") as out:
            out.write(writer.MAGIC)
            chunk = writer.write_record(out, name, 0, 256, payload, 6)
        report = {
            "schema": writer.SCHEMA,
            "status": "PASS_SELF_CONTAINED_WEIGHT_PAYLOAD_WORKER",
            "model_id": writer.MODEL_ID,
            "source_revision": writer.REVISION,
            "index_sha256": writer.EXPECTED_INDEX_SHA256,
            "worker_count": 20,
            "worker_id": worker,
            "assigned_tensor_count": 1,
            "raw_weight_payload_bytes": len(payload),
            "zlib_payload_bytes": chunk["compressed_bytes"],
            "archive_part_bytes": part.stat().st_size,
            "archive_part_sha256": writer.sha256_file(part),
            "tensor_records": [{
                "tensor": name, "worker_id": worker,
                "source_shard": "synthetic.safetensors", "dtype": "U8",
                "shape": [len(payload)], "source_payload_start": 256,
                "source_payload_bytes": len(payload),
                "source_payload_sha256": hashlib.sha256(payload).hexdigest(),
                "chunks": [chunk],
            }],
        }
        (root / f"kimi-payload-worker-{worker:02d}.json").write_text(json.dumps(report))
    archive = root / "synthetic.ncpay"
    writer.merge(root, archive, expected_tensor_count=20)
    if corrupt:
        with mobile.NCPAY2Reader(archive) as reader:
            tensor = reader.tensors["tensor.layer0.weight"]
            part = reader.parts[0]
            absolute = reader.data_start + part["data_offset"] + tensor["chunks"][0]["archive_offset"]
        with archive.open("r+b") as stream:
            stream.seek(absolute + tensor["chunks"][0]["record_bytes"] - 1)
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
