"""Tests for the ranged MXFP4 sample decoder worker."""
from __future__ import annotations

import hashlib
import json
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from kimi_mxfp4_sample_worker import WeightSampleError, decode_sample_rows, _validate_plan, run_worker


class MXFP4SampleWorkerTests(unittest.TestCase):
    def test_decode_one_row_of_zero_nibbles_with_scale_zero(self):
        packed = bytes(16)
        scales = bytes([127])
        decoded = decode_sample_rows(packed, scales, 16, 1)
        self.assertEqual(len(decoded), 128)
        values = struct.unpack("<32f", decoded)
        self.assertEqual(values, (0.0,) * 32)

    def test_rejects_mismatched_packed_scale_rows(self):
        with self.assertRaisesRegex(WeightSampleError, "row counts differ"):
            decode_sample_rows(bytes(32), bytes(1), 16, 1)

    def test_rejects_partial_packed_row(self):
        with self.assertRaisesRegex(WeightSampleError, "partial row"):
            decode_sample_rows(bytes(17), bytes(1), 16, 1)

    def test_rejects_invalid_row_width(self):
        with self.assertRaisesRegex(WeightSampleError, "same MXFP4 row"):
            decode_sample_rows(bytes(16), bytes(2), 16, 2)

    def test_validates_pinned_plan_digest_and_worker(self):
        task = {
            "task_id": "L0-E0-w1",
            "source_sample_bytes": 17,
            "packed_row_bytes": 16,
            "scale_row_bytes": 1,
        }
        plan = {
            "schema": "neurocore.kimi.full_weight_sampling_plan.v1",
            "status": "SAMPLE_PLAN_ONLY_NO_WEIGHT_COMPRESSION",
            "model_id": "moonshotai/Kimi-K3.1-Pro",
            "revision": "c51ef0766d2cef8b78c972f97710245f9866c939",
            "sampling": {
                "worker_assignments": [{"task_ids": ["L0-E0-w1"]}],
                "tasks": [task],
            },
        }
        import hashlib
        plan["plan_sha256"] = hashlib.sha256(
            json.dumps(plan, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        # The digest is defined over the report before plan_sha256 is added.
        canonical = dict(plan)
        canonical.pop("plan_sha256")
        plan["plan_sha256"] = hashlib.sha256(
            json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        self.assertEqual(_validate_plan(plan, 0), [task])
        with self.assertRaisesRegex(WeightSampleError, "worker assignment/task inventory"):
            _validate_plan(plan, 1)

    def test_rejects_tampered_plan_digest(self):
        plan = {
            "schema": "neurocore.kimi.full_weight_sampling_plan.v1",
            "status": "SAMPLE_PLAN_ONLY_NO_WEIGHT_COMPRESSION",
            "model_id": "moonshotai/Kimi-K3.1-Pro",
            "revision": "c51ef0766d2cef8b78c972f97710245f9866c939",
            "sampling": {"worker_assignments": [{"task_ids": []}], "tasks": []},
            "plan_sha256": "bad",
        }
        with self.assertRaisesRegex(WeightSampleError, "SHA-256 mismatch"):
            _validate_plan(plan, 0)



    def test_worker_uses_pinned_plan_without_per_worker_model_info_call(self):
        task = {
            "task_id": "L000-E000-w1",
            "layer": 0,
            "expert": 0,
            "projection": "w1",
            "packed_key": "model.layers.0.experts.0.w1.weight_packed",
            "scale_key": "model.layers.0.experts.0.w1.weight_scale",
            "packed_shard": "model-00001-of-00096.safetensors",
            "scale_shard": "model-00001-of-00096.safetensors",
            "packed_range_start": 100,
            "packed_range_end": 115,
            "scale_range_start": 200,
            "scale_range_end": 200,
            "packed_row_bytes": 16,
            "scale_row_bytes": 1,
            "row_start": 0,
            "sample_rows": 1,
        }
        plan = {
            "schema": "neurocore.kimi.full_weight_sampling_plan.v1",
            "status": "SAMPLE_PLAN_ONLY_NO_WEIGHT_COMPRESSION",
            "model_id": "moonshotai/Kimi-K3.1-Pro",
            "revision": "c51ef0766d2cef8b78c972f97710245f9866c939",
            "sampling": {
                "worker_assignments": [{"worker_id": 0, "task_ids": [task["task_id"]]}],
                "tasks": [task],
            },
        }
        plan["plan_sha256"] = hashlib.sha256(
            json.dumps(plan, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            plan_path = root / "plan.json"
            output_path = root / "sample.zip"
            plan_path.write_text(json.dumps(plan), encoding="utf-8")
            with patch(
                "kimi_mxfp4_sample_worker.request_range",
                side_effect=[(bytes(16), 1024), (bytes([127]), 1024)],
            ) as range_fetch:
                report = run_worker(plan_path, output_path, 0)

            self.assertEqual(report["status"], "REAL_MXFP4_WEIGHT_SAMPLES_DECODED")
            self.assertEqual(report["task_count"], 1)
            self.assertEqual(range_fetch.call_count, 2)
            for call in range_fetch.call_args_list:
                self.assertIn(plan["revision"], call.args[0])
            with ZipFile(output_path) as archive:
                manifest = json.loads(archive.read("manifest.json"))
                decoded = archive.read("decoded_samples.f32")
            self.assertEqual(manifest["revision"], plan["revision"])
            self.assertEqual(manifest["plan_sha256"], plan["plan_sha256"])
            self.assertEqual(manifest["task_count"], 1)
            self.assertEqual(decoded, bytes(128))

if __name__ == "__main__":
    unittest.main()
