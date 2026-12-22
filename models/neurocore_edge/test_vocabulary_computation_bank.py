import tempfile
import unittest
from pathlib import Path
import torch
from torch import nn
from vocabulary_computation_bank import VocabularyComputationBank

class TinyTokenizer:
    all_special_ids = [0, 1, 2]
    def __len__(self): return 32
    def get_vocab(self): return {f"tok_{i}": i for i in range(32)}
    def __call__(self, text, **kwargs):
        return {"input_ids": [3 + (ord(ch) % 29) for ch in text[:8]] or [3]}

class VocabularyComputationBankTests(unittest.TestCase):
    def identity(self): return {"model_id": "test/neurocore", "model_revision": "a" * 40}
    def build(self, root):
        torch.manual_seed(17)
        emb = nn.Embedding(32, 16)
        emb.weight.requires_grad_(False)
        report = VocabularyComputationBank.build(emb, TinyTokenizer(), root,
            **self.identity(), bucket_bits=4, chunk_size=8, threads=1)
        bank = VocabularyComputationBank(root, tokenizer=TinyTokenizer(), **self.identity())
        return emb, bank, report

    def test_all_vocabulary_rows_precomputed(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, bank, report = self.build(Path(tmp) / "bank")
            self.assertEqual(report["precomputed_token_count"], 32)
            self.assertEqual(bank.hidden_size, 16)
            self.assertFalse(report["all_token_pairs_precomputed"])

    def test_phrase_composition_cache_reuses_exact_id_sequence(self):
        with tempfile.TemporaryDirectory() as tmp:
            emb, bank, _ = self.build(Path(tmp) / "bank")
            self.assertTrue(torch.equal(bank.compose_embedding([4,5,6], emb),
                                        bank.compose_embedding([4,5,6], emb)))
            self.assertEqual(bank.stats()["composition_hits"], 1)

    def test_token_ids_cache_is_training_data_safe(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, bank, _ = self.build(Path(tmp) / "bank")
            rows = bank.encode_batch_cached(["हिंदी", "AI", "हिंदी"], TinyTokenizer())
            self.assertEqual(rows[0], rows[2])
            self.assertEqual(bank.stats()["tokenization_hits"], 1)

    def test_trainable_embedding_composition_keeps_autograd(self):
        with tempfile.TemporaryDirectory() as tmp:
            emb, bank, _ = self.build(Path(tmp) / "bank")
            emb.weight.requires_grad_(True)
            bank.compose_embedding([4,5,6], emb).sum().backward()
            self.assertIsNotNone(emb.weight.grad)
            self.assertEqual(bank.stats()["composition_hits"], 0)

    def test_neighbour_search_marks_results_as_proposals(self):
        with tempfile.TemporaryDirectory() as tmp:
            emb, bank, _ = self.build(Path(tmp) / "bank")
            rows = bank.suggest_related_tokens([4,5,6], emb, top_k=4, min_similarity=-1)
            self.assertLessEqual(len(rows), 4)
            self.assertTrue(all(x["status"] == "APPROXIMATE_VOCABULARY_PROPOSAL_NOT_FACT" for x in rows))

    def test_identity_mismatch_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.build(Path(tmp) / "bank")
            with self.assertRaisesRegex(ValueError, "revision mismatch"):
                VocabularyComputationBank(Path(tmp) / "bank", tokenizer=TinyTokenizer(),
                    model_id="test/neurocore", model_revision="b" * 40)

    def test_neighbour_search_disabled_for_trainable_embeddings(self):
        with tempfile.TemporaryDirectory() as tmp:
            emb, bank, _ = self.build(Path(tmp) / "bank")
            emb.weight.requires_grad_(True)
            with self.assertRaisesRegex(RuntimeError, "trainable"):
                bank.suggest_related_tokens([4,5], emb, min_similarity=-1)

if __name__ == "__main__":
    unittest.main(verbosity=2)
