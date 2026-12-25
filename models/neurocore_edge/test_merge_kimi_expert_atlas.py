import json
import struct
import tempfile
import unittest
from pathlib import Path

from merge_kimi_expert_atlas import merge_worker_reports


def report_for_expert(expert: int, blob: bytes) -> dict:
    import hashlib
    digest = hashlib.sha256(blob).hexdigest()
    return {
        "status": "REAL_KIMI_MXFP4_GROUP_READ_AND_DECODED",
        "source_model": "moonshotai/Kimi-K3.1-Pro",
        "source_revision": "c51ef0766d2cef8b78c972f97710245f9866c939",
        "config": {"layers": 93, "experts": 896, "quantization": "mxfp4-pack-quantized"},
        "tensor_pair": {
            "packed_key": f"language_model.model.layers.1.block_sparse_moe.experts.{expert}.w1.weight_packed",
            "scale_key": f"language_model.model.layers.1.block_sparse_moe.experts.{expert}.w1.weight_scale",
            "packed_shard": "model-00002-of-000096.safetensors",
            "packed_shape": [2, 16],
            "scale_shape": [2, 1],
            "stored_dtype": "U8",
            "group_size": 32,
            "full_tensor_decode": {
                "decoded_shape": [2, 32],
                "decoded_dtype": "little-endian-float32",
                "decoded_bytes": len(blob),
                "values_decoded": len(blob) // 4,
                "decoded_tensor_sha256": digest,
                "packed_payload_sha256": hashlib.sha256(bytes(32)).hexdigest(),
                "scale_payload_sha256": hashlib.sha256(bytes(2)).hexdigest(),
            },
        },
    }


class MergeKimiExpertAtlasTests(unittest.TestCase):
    def test_merges_complete_distinct_expert_set_and_refuses_transfer(self):
        blob = struct.pack("<64f", *[float(i) for i in range(64)])
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "workers"
            for expert in (7, 8):
                worker = root / f"worker-{expert}"
                worker.mkdir(parents=True)
                (worker / "probe.json").write_text(json.dumps(report_for_expert(expert, blob)))
                (worker / "decoded.f32").write_bytes(blob)
            summary_path = Path(temp) / "summary.json"
            summary = merge_worker_reports(
                root, Path(temp) / "atlas", summary_path,
                expected_expert_ids=[7, 8],
            )
            self.assertEqual(summary["registered_expert_count"], 2)
            self.assertEqual(summary["unique_atom_count"], 2)
            self.assertEqual(summary["total_decoded_values"], 128)
            self.assertFalse(summary["weight_transfer_performed"])
            self.assertEqual(json.loads(summary_path.read_text())["status"],
                             "VERIFIED_MULTI_EXPERT_KIMI_TENSOR_ATLAS")

    def test_rejects_duplicate_expert(self):
        blob = bytes(256)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "workers"
            for index in range(2):
                worker = root / f"worker-{index}"
                worker.mkdir(parents=True)
                (worker / "probe.json").write_text(json.dumps(report_for_expert(7, blob)))
                (worker / "decoded.f32").write_bytes(blob)
            with self.assertRaisesRegex(ValueError, "duplicate worker"):
                merge_worker_reports(root, Path(temp) / "atlas", Path(temp) / "summary.json",
                                     expected_expert_ids=[7, 8])


if __name__ == "__main__":
    unittest.main()
