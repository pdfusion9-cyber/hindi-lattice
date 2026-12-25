import hashlib
import json
import struct
import tempfile
import unittest
from pathlib import Path

from neurocore_shared_tensor_atlas import (
    assess_neurocore_mapping,
    register_decoded_tensor,
)


def make_report(blob: bytes, expert: int = 0):
    decoded_hash = hashlib.sha256(blob).hexdigest()
    packed = bytes(range(16))
    scales = bytes([121])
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
                "values_decoded": 64,
                "decoded_tensor_sha256": decoded_hash,
                "packed_payload_sha256": hashlib.sha256(packed).hexdigest(),
                "scale_payload_sha256": hashlib.sha256(scales).hexdigest(),
            },
        },
    }


class SharedTensorAtlasTests(unittest.TestCase):
    def test_mapping_refuses_kimi_direct_copy_to_neurocore(self):
        report = make_report(bytes(64 * 4))
        mapping = assess_neurocore_mapping(report)
        self.assertEqual(mapping["status"], "DISTILLATION_REQUIRED_NO_DIRECT_COPY")
        self.assertFalse(mapping["raw_tensor_transfer_allowed"])
        self.assertIn("layer_topology_mismatch", mapping["incompatibilities"])
        self.assertIn("no_exact_target_tensor_shape", mapping["incompatibilities"])

    def test_registers_verified_blob_and_persists_record(self):
        blob = struct.pack("<64f", *[float(i) / 64 for i in range(64)])
        report = make_report(blob)
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "decoded.f32"
            source.write_bytes(blob)
            atlas = Path(temp) / "atlas"
            result = register_decoded_tensor(report, source, atlas)
            self.assertEqual(result["status"], "SOURCE_ATOM_REGISTERED_MAPPING_REQUIRES_DISTILLATION")
            self.assertEqual(result["blob_bytes"], len(blob))
            self.assertEqual(result["decoded_sha256"], hashlib.sha256(blob).hexdigest())
            self.assertFalse(result["neurocore_parameters_modified"])
            self.assertTrue(Path(result["record_path"]).is_file())
            self.assertTrue(Path(result["database_path"]).is_file())
            self.assertTrue(Path(result["blob_path"]).is_file())
            saved = json.loads(Path(result["record_path"]).read_text())
            self.assertEqual(saved["source_revision"], report["source_revision"])
            self.assertEqual(saved["source_layer"], 1)
            self.assertEqual(saved["source_expert"], 0)
            self.assertEqual(saved["mapping"]["status"], "DISTILLATION_REQUIRED_NO_DIRECT_COPY")


    def test_records_true_nonzero_source_expert_id(self):
        blob = struct.pack("<64f", *[float(i) / 64 for i in range(64)])
        report = make_report(blob, expert=7)
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "decoded.f32"
            source.write_bytes(blob)
            result = register_decoded_tensor(report, source, Path(temp) / "atlas")
            record = json.loads(Path(result["record_path"]).read_text())
            self.assertEqual(record["source_expert"], 7)
            self.assertEqual(record["source_layer"], 1)

    def test_refuses_corrupted_decoded_blob(self):
        blob = bytes(64 * 4)
        report = make_report(blob)
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "decoded.f32"
            source.write_bytes(b"x" * len(blob))
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                register_decoded_tensor(report, source, Path(temp) / "atlas")

    def test_refuses_synthetic_or_failed_probe_status(self):
        report = make_report(bytes(64 * 4))
        report["status"] = "SYNTHETIC_TEST_PASS"
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "decoded.f32"
            source.write_bytes(bytes(64 * 4))
            with self.assertRaisesRegex(ValueError, "successful real-checkpoint"):
                register_decoded_tensor(report, source, Path(temp) / "atlas")


if __name__ == "__main__":
    unittest.main()
