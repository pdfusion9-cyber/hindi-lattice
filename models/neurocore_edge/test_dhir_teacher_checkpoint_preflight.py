from __future__ import annotations
import json
import tempfile
import unittest
from pathlib import Path
from dhir_teacher_checkpoint_preflight import inspect_index, normalize_config, vocab_fingerprint


class DhirTeacherPreflightTests(unittest.TestCase):
    def test_normalizes_dhir_moe_config(self):
        config = {
            "model_type": "dhirmoe", "vocab_size": 131072, "hidden_size": 2560,
            "num_hidden_layers": 28, "num_attention_heads": 20, "num_key_value_heads": 5,
            "head_dim": 128, "moe_intermediate_size": 1536, "num_local_experts": 12,
            "num_experts_per_tok": 2, "rope_theta": 10000000.0,
        }
        facts = normalize_config(config)
        self.assertEqual(facts["num_experts"], 12)
        self.assertEqual(facts["experts_per_token"], 2)
        self.assertEqual(facts["hidden_size"], 2560)
        self.assertEqual(facts["num_hidden_layers"], 28)

    def test_nested_text_config_takes_precedence(self):
        facts = normalize_config({
            "model_type": "wrapper", "vocab_size": 999,
            "text_config": {"model_type": "dhirmoe", "vocab_size": 131072, "hidden_size": 2560},
        })
        self.assertEqual(facts["vocab_size"], 131072)
        self.assertEqual(facts["hidden_size"], 2560)

    def test_tokenizer_fingerprint_includes_added_tokens(self):
        with tempfile.TemporaryDirectory() as temp:
            p1, p2 = Path(temp)/"one.json", Path(temp)/"two.json"
            raw = {"model": {"vocab": {"a": 0, "b": 1}}, "added_tokens": [{"id": 2, "content": "<eos>"}]}
            p1.write_text(json.dumps(raw), encoding="utf-8")
            p2.write_text(json.dumps(raw), encoding="utf-8")
            h1, n1, _ = vocab_fingerprint(p1)
            h2, n2, _ = vocab_fingerprint(p2)
        self.assertEqual(h1, h2)
        self.assertEqual(n1, 3)
        self.assertEqual(n2, 3)

    def test_tokenizer_rejects_noncontiguous_ids(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp)/"bad.json"
            p.write_text('{"model":{"vocab":{"a":0,"c":2}}}', encoding="utf-8")
            with self.assertRaises(ValueError):
                vocab_fingerprint(p)

    def test_safetensors_index_reports_unique_shards(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            index = root/"model.safetensors.index.json"
            index.write_text(json.dumps({
                "metadata": {"total_size": 1234},
                "weight_map": {"model.embed_tokens.weight":"model-00001-of-00002.safetensors",
                               "model.layers.0.weight":"model-00001-of-00002.safetensors",
                               "lm_head.weight":"model-00002-of-00002.safetensors"},
            }), encoding="utf-8")
            result = inspect_index(index, {"model-00001-of-00002.safetensors","model-00002-of-00002.safetensors"})
        self.assertEqual(result["tensor_key_count"], 3)
        self.assertEqual(result["unique_shard_count"], 2)

    def test_safetensors_index_rejects_missing_shard(self):
        with tempfile.TemporaryDirectory() as temp:
            index = Path(temp)/"model.safetensors.index.json"
            index.write_text(json.dumps({"weight_map":{"x":"missing.safetensors"}}), encoding="utf-8")
            with self.assertRaises(FileNotFoundError):
                inspect_index(index, set())

    def test_safetensors_index_rejects_path_traversal(self):
        with tempfile.TemporaryDirectory() as temp:
            index = Path(temp)/"model.safetensors.index.json"
            index.write_text(json.dumps({"weight_map":{"x":"../escape.safetensors"}}), encoding="utf-8")
            with self.assertRaises(ValueError):
                inspect_index(index, set())


if __name__ == "__main__":
    unittest.main()
