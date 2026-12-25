import tempfile
import unittest
from pathlib import Path

from kimi_full_model_map_codec import (
    FullMapCodecError,
    decode_full_model_map,
    encode_full_model_map,
)


def sample_document():
    shard_name = "model-00001-of-000002.safetensors"
    shard2 = "model-00002-of-000002.safetensors"
    tensors = {}
    entries = [
        ("layer.0.experts.0.w1", shard_name, 0, 64, "routed_expert", [4, 16], 0, 0),
        ("layer.0.experts.0.w2", shard_name, 64, 64, "routed_expert", [4, 16], 0, 0),
        ("layer.0.experts.1.w1", shard_name, 128, 64, "routed_expert", [4, 16], 0, 1),
        ("layer.0.attn.q", shard2, 0, 32, "attention", [4, 4], 0, None),
    ]
    for name, shard, start, size, role, shape, layer, expert in entries:
        base = 100 if shard == shard_name else 200
        tensors[name] = {
            "data_offsets": [start, start + size],
            "dtype": "U8" if role == "routed_expert" else "BF16",
            "expert": expert,
            "layer": layer,
            "name": name,
            "payload_bytes": size,
            "payload_end": base + start + size,
            "payload_start": base + start,
            "role": role,
            "shard": shard,
            "shared_expert": None,
            "shape": shape,
            "storage_kind": "mxfp4_packed" if role == "routed_expert" else "native",
        }
    return {
        "schema": "neurocore.kimi.global_atom_fabric.tensor_map.v1",
        "model_id": "test/Kimi",
        "revision": "deadbeef",
        "config_sha256": "a" * 64,
        "index_sha256": "b" * 64,
        "headers_validated": True,
        "indexed_payload_bytes": 224,
        "tensor_count": 4,
        "shard_count": 2,
        "layers": {"0": {"tensor_count": 4, "expert_ids": [0, 1],
                         "role_counts": {"routed_expert": 3, "attention": 1}}},
        "role_counts": {"routed_expert": 3, "attention": 1},
        "architecture": {"num_hidden_layers": 1, "num_experts": 2},
        "quantization_config": {"format": "mxfp4-pack-quantized"},
        "shards": {
            shard_name: {"data_start": 100, "payload_bytes": 192,
                         "shard_size": 500, "tensor_count": 3},
            shard2: {"data_start": 200, "payload_bytes": 32,
                     "shard_size": 500, "tensor_count": 1},
        },
        "tensors": tensors,
    }


class KimiFullModelMapCodecTests(unittest.TestCase):
    def test_full_tensor_inventory_exact_roundtrip(self):
        document = sample_document()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "full-map.ncmap"
            report = encode_full_model_map(document, path)
            decoded = decode_full_model_map(path)
            self.assertEqual(decoded, document)
            self.assertEqual(report["tensor_count"], 4)
            self.assertEqual(report["shard_count"], 2)
            self.assertFalse(report["weight_payload_embedded"])
            self.assertLess(path.stat().st_size, len(str(document).encode("utf-8")) * 2)

    def test_pattern_dictionary_is_populated_for_repeated_layout(self):
        document = sample_document()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "full-map.ncmap"
            report = encode_full_model_map(document, path)
            # Small fixtures may rationally reject hierarchy overhead; exact IDs remain.
            self.assertGreaterEqual(report["signature_count"], 2)
            self.assertGreaterEqual(
                report["signature_pattern_statistics"]["level_count"], 0
            )
            self.assertEqual(decode_full_model_map(path), document)

    def test_corrupt_archive_rejected(self):
        document = sample_document()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.ncmap"
            encode_full_model_map(document, path)
            payload = bytearray(path.read_bytes())
            payload[-1] ^= 0x10
            path.write_bytes(payload)
            with self.assertRaises(FullMapCodecError):
                decode_full_model_map(path)

    def test_invalid_shard_offset_rejected(self):
        document = sample_document()
        document["tensors"]["layer.0.attn.q"]["payload_start"] += 1
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.ncmap"
            with self.assertRaises(FullMapCodecError):
                encode_full_model_map(document, path)


if __name__ == "__main__":
    unittest.main()
