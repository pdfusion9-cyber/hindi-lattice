import tempfile
import unittest
from pathlib import Path

from kimi_checkpoint_inventory import validate_shard_header, merge_workers, atlas_group


class KimiCheckpointInventoryTests(unittest.TestCase):
    def test_validates_tensor_header_and_provenance(self):
        header = {
            "language_model.model.layers.1.experts.0.w1.weight": {
                "dtype": "F16", "shape": [2, 3], "data_offsets": [0, 12]
            }
        }
        tensors, summary = validate_shard_header(
            model_id="moonshotai/Kimi-K3.1-Pro",
            revision="c51ef0766d2cef8b78c972f97710245f9866c939",
            index_sha256="a" * 64,
            shard="model-00001-of-00096.safetensors",
            expected_keys=set(header), header=header, data_start=64, shard_size=76,
        )
        self.assertEqual(summary["tensor_count"], 1)
        self.assertEqual(summary["tensor_payload_bytes"], 12)
        self.assertEqual(tensors[0]["stored_bytes"], 12)
        self.assertEqual(tensors[0]["layer_index"], 1)
        self.assertEqual(tensors[0]["expert_index"], 0)

    def test_rejects_index_header_mismatch(self):
        with self.assertRaisesRegex(ValueError, "index/header mismatch"):
            validate_shard_header(
                model_id="m", revision="a" * 40, index_sha256="b" * 64,
                shard="x.safetensors", expected_keys={"wanted"},
                header={"other": {"dtype": "U8", "shape": [1], "data_offsets": [0, 1]}},
                data_start=8, shard_size=9,
            )

    def test_rejects_overlapping_ranges(self):
        header = {
            "x": {"dtype": "U8", "shape": [4], "data_offsets": [0, 4]},
            "y": {"dtype": "U8", "shape": [4], "data_offsets": [2, 6]},
        }
        with self.assertRaisesRegex(ValueError, "overlapping tensors"):
            validate_shard_header(
                model_id="m", revision="a" * 40, index_sha256="b" * 64,
                shard="x.safetensors", expected_keys=set(header),
                header=header, data_start=8, shard_size=16,
            )

    def test_rejects_dtype_byte_count_mismatch(self):
        bad = {
            "packed": {"dtype": "U8", "shape": [8], "data_offsets": [0, 7]}
        }
        with self.assertRaisesRegex(ValueError, "shape/dtype/offset size mismatch"):
            validate_shard_header(
                model_id="m", revision="a" * 40, index_sha256="b" * 64,
                shard="bad.safetensors", expected_keys=set(bad),
                header=bad, data_start=8, shard_size=16,
            )

    def test_classifies_atlas_groups(self):
        group, layer, expert = atlas_group("model.layers.9.experts.3.gate.weight")
        self.assertEqual(group, "layer-009/router/expert-0003")
        self.assertEqual(layer, 9)
        self.assertEqual(expert, 3)

    def test_merge_refuses_missing_worker_outputs(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with self.assertRaises(FileNotFoundError):
                merge_workers(root, root / "out", worker_count=1)


if __name__ == "__main__":
    unittest.main()
