"""Unit tests for safe native Kimi tensor decoding from verified chunks."""
from __future__ import annotations

import hashlib
import json
import struct
import tempfile
import unittest
from pathlib import Path

from kimi_tensor_payload_decode import decode_complete_tensors, DEFAULT_REVISION


class KimiNativeTensorDecodeTests(unittest.TestCase):
    def _fixture(self, root: Path, *, dtype="BF16", shape=None, raw=None, stored_bytes=None,
                 source_key="language_model.model.layers.0.input_layernorm.weight"):
        shape = shape or [2]
        if raw is None:
            raw = struct.pack("<HH", 0x3F80, 0xC000) if dtype == "BF16" else b"abcd"
        stored_bytes = len(raw) if stored_bytes is None else stored_bytes
        atom = "a" * 32
        shard = "model-00001-of-00096.safetensors"
        tensor_manifest = root / "tensors.jsonl"
        tensor = {
            "atlas_atom_id": atom, "source_model": "moonshotai/Kimi-K3.1-Pro",
            "source_revision": DEFAULT_REVISION, "index_sha256": "b" * 64,
            "source_shard": shard, "tensor_key": source_key, "shape": shape,
            "stored_dtype": dtype, "data_offsets": [10, 10 + stored_bytes],
            "stored_bytes": stored_bytes,
        }
        tensor_manifest.write_text(json.dumps(tensor) + "\n", encoding="utf-8")
        shard_manifest = root / "shards.json"
        shard_manifest.write_text(json.dumps([{
            "source_shard": shard, "shard_size_bytes": 4096, "header_bytes": 100,
        }]), encoding="utf-8")
        payload_root = root / "payload"
        blob = payload_root / "blobs" / atom / "00000000.bin"
        blob.parent.mkdir(parents=True)
        blob.write_bytes(raw)
        row = {
            "atom_id": atom, "tensor_key": source_key, "source_shard": shard,
            "chunk_index": 0, "relative_offset": 0, "source_start": 110,
            "nbytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest(),
            "blob_relpath": f"blobs/{atom}/00000000.bin",
        }
        chunks_manifest = root / "chunks.jsonl"
        chunks_manifest.write_text(json.dumps(row) + "\n", encoding="utf-8")
        return tensor_manifest, chunks_manifest, shard_manifest, payload_root, atom, row

    def test_decodes_complete_bf16_to_exact_fp32_values(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            tm, cm, sm, payload, atom, _ = self._fixture(root)
            summary = decode_complete_tensors(tm, cm, sm, payload, root / "out", target_hidden_size=2)
            self.assertEqual(summary["status"], "COMPLETE_NATIVE_TENSOR_DECODE_PASS")
            self.assertEqual(summary["decoded_complete_tensor_count"], 1)
            self.assertFalse(summary["neurocore_parameters_modified"])
            decoded = (root / "out" / "decoded" / f"{atom}.f32").read_bytes()
            self.assertEqual(struct.unpack("<2f", decoded), (1.0, -2.0))
            record = json.loads((root / "out" / "records" / f"{atom}.json").read_text())
            self.assertEqual(record["mapping_status"], "SHAPE_MATCH_REVIEW_REQUIRED_NO_DIRECT_COPY")
            self.assertFalse(record["direct_weight_copy_allowed"])

    def test_incomplete_tensor_is_skipped_not_decoded(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            raw = struct.pack("<HH", 0x3F80, 0xC000)
            tm, cm, sm, payload, atom, _ = self._fixture(
                root, dtype="BF16", shape=[3], raw=raw, stored_bytes=6
            )
            summary = decode_complete_tensors(tm, cm, sm, payload, root / "out")
            self.assertEqual(summary["decoded_complete_tensor_count"], 0)
            self.assertEqual(summary["incomplete_tensor_count"], 1)
            self.assertFalse((root / "out" / "decoded" / f"{atom}.f32").exists())

    def test_complete_u8_packed_tensor_is_not_treated_as_float(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            tm, cm, sm, payload, atom, _ = self._fixture(
                root, dtype="U8", shape=[4], raw=b"abcd"
            )
            summary = decode_complete_tensors(tm, cm, sm, payload, root / "out")
            self.assertEqual(summary["unsupported_tensor_count"], 1)
            record = json.loads((root / "out" / "kimi-native-tensor-decode-records.jsonl").read_text())
            self.assertEqual(record["status"], "SKIPPED_UNSUPPORTED_PACKED_DTYPE")
            self.assertFalse((root / "out" / "decoded" / f"{atom}.f32").exists())

    def test_rejects_modified_blob_hash(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            tm, cm, sm, payload, atom, row = self._fixture(root)
            blob = payload / row["blob_relpath"]
            blob.write_bytes(b"zzzz")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                decode_complete_tensors(tm, cm, sm, payload, root / "out")

    def test_rejects_chunk_start_that_does_not_match_header_and_offset(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            tm, cm, sm, payload, atom, row = self._fixture(root)
            row["source_start"] = 111
            cm.write_text(json.dumps(row) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "source byte offset"):
                decode_complete_tensors(tm, cm, sm, payload, root / "out")


if __name__ == "__main__":
    unittest.main()
