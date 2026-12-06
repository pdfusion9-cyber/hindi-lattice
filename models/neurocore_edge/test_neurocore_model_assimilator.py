import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn

from neurocore_model_assimilator import (
    align_vocabularies,
    architecture_signature,
    choose_transfer_path,
    extend_student_vocabulary,
    fit_embedding_projection,
    inspect_local_checkpoint,
)


class FakeTokenizer:
    def __init__(self):
        self.vocab = {"alpha": 0, "beta": 1, "gamma": 2}

    def __len__(self):
        return len(self.vocab)

    def get_vocab(self):
        return dict(self.vocab)

    def add_tokens(self, tokens, special_tokens=False):
        added = 0
        for token in tokens:
            if token not in self.vocab:
                self.vocab[token] = len(self.vocab)
                added += 1
        return added

    def encode(self, token, add_special_tokens=False):
        return [self.vocab[token]] if token in self.vocab else []


class FakeLM(nn.Module):
    def __init__(self, vocab_size=3, width=4):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, width)
        self.head = nn.Linear(width, vocab_size, bias=False)
        self.head.weight = self.embedding.weight

    def get_input_embeddings(self):
        return self.embedding

    def get_output_embeddings(self):
        return self.head

    def resize_token_embeddings(self, size):
        old = self.embedding.weight.detach().clone()
        new = nn.Embedding(size, old.shape[1])
        with torch.no_grad():
            new.weight[:old.shape[0]].copy_(old)
            if size > old.shape[0]:
                new.weight[old.shape[0]:].copy_(old.mean(0))
        self.embedding = new
        self.head = nn.Linear(old.shape[1], size, bias=False)
        self.head.weight = self.embedding.weight
        return self.embedding


class NeuroCoreAssimilatorTests(unittest.TestCase):
    def test_architecture_signature_ignores_non_structural_metadata(self):
        left = architecture_signature({"model_type": "llama", "hidden_size": 32,
                                       "num_hidden_layers": 2, "_name_or_path": "a"})
        right = architecture_signature({"model_type": "llama", "hidden_size": 32,
                                        "num_hidden_layers": 2, "_name_or_path": "b"})
        self.assertEqual(left, right)

    def test_local_inspector_reads_safetensors_only_without_execution(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "config.json").write_text(
                '{"model_type":"llama","hidden_size":32,"num_hidden_layers":2}', encoding="utf-8")
            (root / "tokenizer.json").write_text(
                '{"model":{"vocab":{"alpha":0,"beta":1}},"added_tokens":[]}', encoding="utf-8")
            (root / "model.safetensors").write_bytes(b"safe-test")
            report = inspect_local_checkpoint(root, hash_weight_shards=True)
            self.assertEqual(report["status"], "LOCAL_CHECKPOINT_INSPECTED")
            self.assertFalse(report["remote_code_executed"])
            self.assertFalse(report["pickle_weights_loaded"])
            self.assertEqual(report["tokenizer_vocab_size"], 2)
            self.assertEqual(len(report["weight_shards"][0]["sha256"]), 64)

    def test_token_alignment_matches_exact_and_normalized_without_id_mutation(self):
        result = align_vocabularies(
            {"hello": 0, "e\u0301": 1, "source-only": 2},
            {"hello": 4, "é": 5, "target-only": 6},
        )
        self.assertEqual(result["matched_count"], 2)
        self.assertEqual(result["exact_matches"], 1)
        self.assertEqual(result["normalized_matches"], 1)
        self.assertTrue(result["target_ids_preserved"])

    def test_transfer_mismatch_uses_distillation_not_raw_tensor_copy(self):
        source = {"architecture_fingerprint": "a", "tokenizer_vocab_fingerprint": "x",
                  "tokenizer_vocab": {"a": 0}}
        target = {"architecture_fingerprint": "b", "tokenizer_vocab_fingerprint": "y",
                  "tokenizer_vocab": {"b": 0}}
        result = choose_transfer_path(source, target)
        self.assertEqual(result["transfer_path"], "SEQUENCE_DISTILLATION")
        self.assertFalse(result["raw_cross_model_tensor_copy"])

    def test_embedding_projection_recovers_linear_mapping(self):
        torch.manual_seed(5)
        x = torch.randn(300, 6)
        transform = torch.randn(6, 4)
        bias = torch.randn(4)
        y = x @ transform + bias
        alignment = {"pairs": [{"source_id": i, "target_id": i} for i in range(300)]}
        result = fit_embedding_projection(x, y, alignment, min_shared_tokens=256)
        self.assertEqual(result["projection"].shape, (6, 4))
        self.assertLess(result["relative_rmse"], 0.02)

    def test_vocabulary_extension_preserves_existing_ids_and_rows(self):
        torch.manual_seed(11)
        tokenizer = FakeTokenizer()
        model = FakeLM()
        before = model.embedding.weight.detach().clone()
        result = extend_student_vocabulary(
            tokenizer, model, {"alpha": 0, "gamma": 2, "delta": 3, "epsilon": 4},
            max_new_tokens=10,
        )
        self.assertEqual(result["tokens_added"], 2)
        self.assertEqual(result["new_vocab_size"], 5)
        self.assertTrue(result["existing_token_ids_preserved"])
        self.assertTrue(torch.equal(model.embedding.weight[:3], before))
        self.assertEqual(model.embedding.weight.shape[0], len(tokenizer))
        self.assertTrue(result["must_run_before_ternary_packing"])


if __name__ == "__main__":
    unittest.main()
