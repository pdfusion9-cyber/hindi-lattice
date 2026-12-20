"""Unit tests for the inspection-only open-model weight reader."""
from __future__ import annotations
import hashlib
import json
import struct
import tempfile
import unittest
from pathlib import Path
from open_model_weight_reader import compare_models, load_vocab, read_safetensors_shard


def make_safetensors(path: Path) -> bytes:
    payload = bytes(range(12)) + bytes([1, 0])
    header = {
        "model.embed_tokens.weight": {"dtype": "F16", "shape": [3, 2], "data_offsets": [0, 12]},
        "model.norm.weight": {"dtype": "BF16", "shape": [1], "data_offsets": [12, 14]},
    }
    raw = json.dumps(header, separators=(",", ":")).encode("utf-8")
    raw += b" " * ((8 - (len(raw) % 8)) % 8)
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + payload)
    return payload


class OpenModelWeightReaderTests(unittest.TestCase):
    def test_reads_tensor_payload_in_bounded_chunks(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "model.safetensors"
            payload = make_safetensors(path)
            report = read_safetensors_shard(path, chunk_bytes=5)
        self.assertEqual(report["tensor_count"], 2)
        first = next(item for item in report["tensors"] if item["name"] == "model.embed_tokens.weight")
        self.assertEqual(first["shape"], [3, 2])
        self.assertEqual([item["bytes"] for item in first["chunks"]], [5, 5, 2])
        self.assertEqual(first["sha256"], hashlib.sha256(payload[:12]).hexdigest())
        self.assertEqual(report["data_bytes"], len(payload))

    def test_reads_vocab_and_added_tokens(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "tokenizer.json"
            path.write_text(json.dumps({
                "model": {"vocab": {"hello": 0, "world": 1}},
                "added_tokens": [{"id": 2, "content": "<extra>"}],
            }), encoding="utf-8")
            vocab = load_vocab(path)
        self.assertEqual(vocab, {0: "hello", 1: "world", 2: "<extra>"})

    def test_vocab_conflict_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "tokenizer.json"
            path.write_text(json.dumps({
                "model": {"vocab": {"hello": 0}},
                "added_tokens": [{"id": 0, "content": "<conflict>"}],
            }), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_vocab(path)

    def test_equal_shapes_do_not_authorize_cross_model_copy(self):
        base = {
            "architecture_signature": {
                "model_type": "llama", "hidden_size": 2048,
                "num_hidden_layers": 28, "num_attention_heads": 16,
                "vocab_size": 131072,
            },
            "tokenizer_sha256": "same",
        }
        result = compare_models(base, base, "teacher/model", "a" * 40, "student/model", "b" * 40)
        self.assertEqual(result["classification"], "STRUCTURAL_MATCH_ONLY_NOT_PROOF_OF_WEIGHT_ALIGNMENT")
        self.assertFalse(result["direct_weight_copy_allowed"])

    def test_same_pinned_checkpoint_is_identified(self):
        base = {
            "architecture_signature": {
                "model_type": "dhir", "hidden_size": 2048,
                "num_hidden_layers": 28, "num_attention_heads": 16,
                "vocab_size": 131072,
            },
            "tokenizer_sha256": "same",
        }
        result = compare_models(base, base, "zenteiq-ai/Dhir-2B", "a" * 40,
                                "zenteiq-ai/Dhir-2B", "a" * 40)
        self.assertTrue(result["direct_weight_copy_allowed"])


if __name__ == "__main__":
    unittest.main()
