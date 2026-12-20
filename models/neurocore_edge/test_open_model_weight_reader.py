"""Unit tests for NOWR tokenizer ingestion, Safetensors chunking and report merge."""
from __future__ import annotations
import base64
import hashlib
import json
import struct
import tempfile
import unittest
from pathlib import Path
from open_model_weight_reader import compare_models, load_vocab, load_model_vocab, read_safetensors_shard
from merge_open_weight_reports import merge_worker_reports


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

    def test_reads_json_tokenizer_and_added_tokens(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "tokenizer.json").write_text(json.dumps({
                "model": {"vocab": {"hello": 0, "world": 1}},
                "added_tokens": [{"id": 2, "content": "<extra>"}],
            }), encoding="utf-8")
            vocab, hashes, fmt = load_model_vocab(root)
        self.assertEqual(vocab, {0: "hello", 1: "world", 2: "<extra>"})
        self.assertIn("tokenizer.json", hashes)
        self.assertEqual(fmt, "huggingface_tokenizer_json")

    def test_reads_tiktoken_bpe_and_special_tokens_without_remote_code(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            bpe = root / "tiktoken.model"
            rows = [
                base64.b64encode(b"a").decode("ascii") + " 0",
                base64.b64encode(b"b").decode("ascii") + " 1",
                base64.b64encode(b"ab").decode("ascii") + " 2",
            ]
            bpe.write_text("\n".join(rows) + "\n", encoding="utf-8")
            (root / "tokenizer_config.json").write_text(json.dumps({
                "added_tokens_decoder": {
                    "3": {"content": "<|eot|>", "special": True}
                }
            }), encoding="utf-8")
            (root / "config.json").write_text(json.dumps({"vocab_size": 4}), encoding="utf-8")
            vocab, hashes, fmt = load_model_vocab(root)
        self.assertEqual(vocab[0], "bytes:61")
        self.assertEqual(vocab[2], "bytes:6162")
        self.assertEqual(vocab[3], "special:<|eot|>")
        self.assertIn("tiktoken.model", hashes)
        self.assertEqual(fmt, "tiktoken_bpe_plus_named_and_reserved_special_tokens")

    def test_tiktoken_vocab_fills_all_reserved_slots_to_config_vocab_size(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rows = [
                base64.b64encode(b"a").decode("ascii") + " 0",
                base64.b64encode(b"b").decode("ascii") + " 1",
                base64.b64encode(b"ab").decode("ascii") + " 2",
            ]
            (root / "tiktoken.model").write_text("\n".join(rows) + "\n", encoding="utf-8")
            (root / "tokenizer_config.json").write_text(json.dumps({
                "added_tokens_decoder": {"3": {"content": "<|named|>", "special": True}}
            }), encoding="utf-8")
            (root / "config.json").write_text(json.dumps({"vocab_size": 7}), encoding="utf-8")
            vocab, _, _ = load_model_vocab(root)
        self.assertEqual(len(vocab), 7)
        self.assertEqual(vocab[3], "special:<|named|>")
        self.assertEqual(vocab[4], "reserved:<|reserved_token_4|>")
        self.assertEqual(vocab[6], "reserved:<|reserved_token_6|>")

    def test_rejects_conflicting_added_token_id(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "tiktoken.model").write_text(
                base64.b64encode(b"a").decode("ascii") + " 0\n", encoding="utf-8"
            )
            (root / "tokenizer_config.json").write_text(json.dumps({
                "added_tokens_decoder": {"0": {"content": "<conflict>"}}
            }), encoding="utf-8")
            (root / "config.json").write_text(json.dumps({"vocab_size": 1}), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_model_vocab(root)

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

    def test_merge_verifies_all_shards_are_read_exactly_once(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            reports = root / "reports"
            for worker, assigned in [(0, ["a.safetensors"]), (1, ["b.safetensors"])]:
                folder = reports / f"worker-{worker}"
                folder.mkdir(parents=True)
                shard = assigned[0]
                report = {
                    "mode": "INSPECTION_ONLY_NO_MODEL_MUTATION",
                    "source": {"model_id": "test/teacher", "revision": "a"*40, "vocab_sha256": "v"*64},
                    "target": {"model_id": "test/student", "revision": "b"*40},
                    "compatibility": {"classification": "READ_ONLY_ANALYSIS_ONLY"},
                    "parallel_assignment": {
                        "worker_index": worker, "worker_count": 2,
                        "expected_shards": ["a.safetensors", "b.safetensors"],
                        "assigned_shards": assigned,
                    },
                    "shards": [{"file": shard, "tensor_count": 1, "data_bytes": 4, "tensors": [
                        {"name": f"weight.{worker}", "chunks": [{"sha256": "x"}]}
                    ]}],
                }
                (folder / f"worker-{worker:02d}.json").write_text(json.dumps(report), encoding="utf-8")
            result = merge_worker_reports(reports, root / "out")
        self.assertTrue(result["parallel_read"]["all_shards_read_exactly_once"])
        self.assertEqual(result["weight_summary"]["shards_read"], 2)

    def test_merge_rejects_duplicate_worker_shard_assignment(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            reports = root / "reports"
            for worker in (0, 1):
                folder = reports / f"worker-{worker}"
                folder.mkdir(parents=True)
                report = {
                    "mode": "INSPECTION_ONLY_NO_MODEL_MUTATION",
                    "source": {"model_id": "test/teacher", "revision": "a"*40, "vocab_sha256": "v"*64},
                    "target": {"model_id": "test/student", "revision": "b"*40},
                    "compatibility": {"classification": "READ_ONLY_ANALYSIS_ONLY"},
                    "parallel_assignment": {
                        "worker_index": worker, "worker_count": 2,
                        "expected_shards": ["a.safetensors", "b.safetensors"],
                        "assigned_shards": ["a.safetensors"],
                    },
                    "shards": [{"file": "a.safetensors", "tensor_count": 1, "data_bytes": 4,
                                "tensors": [{"name": f"weight.{worker}", "chunks": []}]}],
                }
                (folder / f"worker-{worker:02d}.json").write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaises(ValueError):
                merge_worker_reports(reports, root / "out")


if __name__ == "__main__":
    unittest.main()
