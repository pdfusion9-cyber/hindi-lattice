"""Tests for real sampled-weight shards and 20-worker global pyramid merging."""
from __future__ import annotations

import hashlib
import json
import struct
import tempfile
import unittest
import zipfile
from pathlib import Path

from canonical_pyramid_sample_shards import (
    SamplePyramidError, build_worker_pyramid, merge_worker_pyramids,
)


def _write_sample_zip(path: Path, worker_id: int, worker_count: int = 20) -> None:
    values = []
    records = []
    cursor = 0
    # Repeated exact 32-value rows exercise global atom reuse between workers.
    for task_index in range(2):
        row = [float((i + worker_id + task_index) % 7) for i in range(32)]
        raw = struct.pack("<32f", *row)
        values.append(raw)
        records.append({
            "task_id": f"w{worker_id}-task{task_index}",
            "layer": task_index,
            "expert": worker_id,
            "projection": "W1",
            "row_start": 0,
            "rows": 1,
            "values": 32,
            "decoded_offset": cursor,
            "decoded_bytes": len(raw),
            "decoded_sha256": hashlib.sha256(raw).hexdigest(),
        })
        cursor += len(raw)
    decoded = b"".join(values)
    manifest = {
        "schema": "neurocore.kimi.decoded_weight_sample_shard.v1",
        "status": "REAL_MXFP4_WEIGHT_SAMPLES_DECODED",
        "model_id": "test-model",
        "revision": "pinned-test-revision",
        "plan_sha256": "test-plan-hash",
        "worker_id": worker_id,
        "worker_count": worker_count,
        "task_count": len(records),
        "decoded_fp32_bytes": len(decoded),
        "records": records,
        "safety": {"source_checkpoint_modified": False},
    }
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("decoded_samples.f32", decoded)
        archive.writestr("manifest.json", json.dumps(manifest))


class CanonicalPyramidSampleShardTests(unittest.TestCase):
    def test_build_and_merge_all_twenty_unique_workers(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            samples = root / "samples"
            outputs = root / "pyramids"
            samples.mkdir()
            outputs.mkdir()
            for worker_id in range(20):
                sample = samples / f"sample-{worker_id}.zip"
                pyramid = outputs / f"pyramid-worker-{worker_id}.zip"
                _write_sample_zip(sample, worker_id)
                report = build_worker_pyramid(sample, pyramid, worker_id)
                self.assertEqual(report["status"], "VALID_WORKER_PYRAMID")
                self.assertEqual(report["random_access_reconstruction"], "PASS")
            merged = merge_worker_pyramids(outputs, root / "global.zip", expected_workers=20)
            self.assertEqual(merged["status"], "VALID_GLOBAL_CANONICAL_ID_PYRAMID")
            self.assertEqual(merged["worker_count_received"], 20)
            self.assertEqual(merged["worker_ids"], list(range(20)))
            self.assertTrue(merged["all_nodes_reachable"])
            self.assertEqual(merged["duplicate_node_records"], 0)
            self.assertEqual(merged["duplicate_edges"], 0)
            self.assertGreater(merged["duplicate_node_records_eliminated"], 0)
            self.assertTrue((root / "global.zip").exists())

    def test_missing_worker_fails_closed(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for worker_id in range(19):
                sample = root / f"sample-{worker_id}.zip"
                pyramid = root / f"pyramid-worker-{worker_id}.zip"
                _write_sample_zip(sample, worker_id)
                build_worker_pyramid(sample, pyramid, worker_id)
            with self.assertRaises(SamplePyramidError):
                merge_worker_pyramids(root, root / "global.zip", expected_workers=20)

    def test_worker_id_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            sample = root / "sample.zip"
            _write_sample_zip(sample, 2)
            with self.assertRaises(SamplePyramidError):
                build_worker_pyramid(sample, root / "out.zip", expected_worker_id=1)

    def test_tampered_decoded_sample_digest_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            sample = root / "sample.zip"
            _write_sample_zip(sample, 0)
            with zipfile.ZipFile(sample) as archive:
                decoded = archive.read("decoded_samples.f32")
                manifest = json.loads(archive.read("manifest.json"))
            manifest["records"][0]["decoded_sha256"] = "0" * 64
            with zipfile.ZipFile(sample, "w") as archive:
                archive.writestr("decoded_samples.f32", decoded)
                archive.writestr("manifest.json", json.dumps(manifest))
            with self.assertRaises(SamplePyramidError):
                build_worker_pyramid(sample, root / "out.zip", expected_worker_id=0)


if __name__ == "__main__":
    unittest.main()
