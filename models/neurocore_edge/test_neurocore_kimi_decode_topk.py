from __future__ import annotations

import unittest

from neurocore_kimi_decode_topk import (
    KimiTopKDecodeError,
    decode_topk_report,
    validate_lm_head_report,
)
from kimi_k31_neurocore_adapter import MODEL_ID, REVISION


def valid_report():
    return {
        "status": "PASS_REAL_KIMI_93_LAYER_DECODER_TO_LM_HEAD_FULL_VOCAB_LOGITS",
        "model_id": MODEL_ID,
        "revision": REVISION,
        "decoder_vector_sha256": "a" * 64,
        "decoder_input_token_id": 30,
        "decoder_sequence_length": 1,
        "decoder_dimensions": [7168],
        "lm_head_report": {
            "status": "PASS_KIMI_K31_STREAMED_LM_HEAD_LOGITS",
            "tensor_shape": [163840, 7168],
            "vocab_range": [0, 163840],
            "logit_count": 163840,
            "complete_vocabulary_logits": True,
            "logits_sha256": "b" * 64,
            "top_k": [
                {"token_id": 11, "logit": 4.8},
                {"token_id": 318, "logit": 4.1},
                {"token_id": 13, "logit": 3.9},
            ],
        },
        "autoregressive_generation": False,
        "full_prompt_context": False,
    }


class FakeTokenizer:
    special_tokens = {"<|close|>": 163588}

    def decode(self, ids, *, skip_special_tokens):
        assert skip_special_tokens is False
        return {11: "hello", 318: " world", 163588: "<|close|>"}.get(ids[0], f"<{ids[0]}>")


class KimiTopKDecodeTests(unittest.TestCase):
    def test_decodes_topk_and_preserves_special_token_marker(self):
        report = valid_report()
        report["lm_head_report"]["top_k"][2] = {"token_id": 163588, "logit": 3.9}
        decoded = decode_topk_report(report, FakeTokenizer())
        self.assertEqual(decoded["status"], "PASS_KIMI_K31_TOPK_TOKEN_DECODE")
        self.assertEqual(decoded["top_k_decoded"][0]["decoded_piece"], "hello")
        self.assertTrue(decoded["top_k_decoded"][2]["is_special_token"])
        self.assertEqual(decoded["top_k_decoded"][2]["special_token_marker"], "<|close|>")
        self.assertFalse(decoded["autoregressive_generation"])

    def test_rejects_wrong_revision(self):
        report = valid_report()
        report["revision"] = "wrong"
        with self.assertRaises(KimiTopKDecodeError):
            validate_lm_head_report(report)

    def test_rejects_partial_vocabulary(self):
        report = valid_report()
        report["lm_head_report"]["logit_count"] = 100
        with self.assertRaises(KimiTopKDecodeError):
            validate_lm_head_report(report)

    def test_rejects_duplicate_token_ids(self):
        report = valid_report()
        report["lm_head_report"]["top_k"][1]["token_id"] = 11
        with self.assertRaises(KimiTopKDecodeError):
            validate_lm_head_report(report)

    def test_rejects_unsorted_logits(self):
        report = valid_report()
        report["lm_head_report"]["top_k"][1]["logit"] = 5.0
        with self.assertRaises(KimiTopKDecodeError):
            validate_lm_head_report(report)

    def test_rejects_wrong_lm_head_logits_digest_shape(self):
        report = valid_report()
        report["lm_head_report"]["logits_sha256"] = "not-a-sha256"
        with self.assertRaises(KimiTopKDecodeError):
            decode_topk_report(report, FakeTokenizer())

    def test_rejects_wrong_decoder_vector_digest_shape(self):
        report = valid_report()
        report["decoder_vector_sha256"] = "not-a-sha256"
        with self.assertRaises(KimiTopKDecodeError):
            validate_lm_head_report(report)

    def test_rejects_full_prompt_claim_for_single_token_decode(self):
        report = valid_report()
        report["full_prompt_context"] = True
        with self.assertRaises(KimiTopKDecodeError):
            validate_lm_head_report(report)

    def test_rejects_autoregressive_claim_from_single_token_report(self):
        report = valid_report()
        report["autoregressive_generation"] = True
        with self.assertRaises(KimiTopKDecodeError):
            validate_lm_head_report(report)


if __name__ == "__main__":
    unittest.main()
