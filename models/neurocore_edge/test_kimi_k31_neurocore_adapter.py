"""Offline contract tests for the pinned Kimi K3.1 NeuroCore adapter."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from kimi_k31_neurocore_adapter import (
    BOS_ID, EMBEDDING_TENSOR, EXPERT_COUNT, GENERATION_STOP_ID,
    HIDDEN_SIZE, IMAGE_PLACEHOLDER_ID, LAYER_COUNT, LM_HEAD_TENSOR,
    MAX_CONTEXT, MODEL_ID, PAD_ID, REVISION, SHARED_EXPERTS,
    TOP_K, TOKENIZER_EOS_ID, VOCAB_SIZE, KimiK31ContractError,
    _group_ids, export_real_decoder_input_embedding, export_real_decoder_input_embedding_sequence, fetch_real_embedding_rows,
    validate_kimi_config, validate_kimi_io_tensor_contract, validate_tokenizer_contract,
)


def valid_config():
    dsa = list(range(4, 93, 4)) + [93]
    kda = [i for i in range(1, 94) if i not in set(dsa)]
    text = {
        "vocab_size": VOCAB_SIZE, "hidden_size": HIDDEN_SIZE,
        "num_hidden_layers": LAYER_COUNT, "num_attention_heads": 96,
        "num_experts": EXPERT_COUNT, "num_experts_per_token": TOP_K,
        "num_shared_experts": SHARED_EXPERTS,
        "max_position_embeddings": MAX_CONTEXT, "attn_res_block_size": 12,
        "intermediate_size": 33792, "moe_intermediate_size": 3072,
        "routed_expert_hidden_size": 3584, "hidden_act": "situ",
        "moe_router_activation_func": "sigmoid", "tie_word_embeddings": False,
        "eos_token_id": GENERATION_STOP_ID, "bos_token_id": BOS_ID,
        "pad_token_id": PAD_ID, "dsa_config": {"dsa_layers": dsa},
        "linear_attn_config": {"full_attn_layers": dsa, "kda_layers": kda},
        "quantization_config": {
            "quant_method": "compressed-tensors", "format": "mxfp4-pack-quantized",
            "config_groups": {"group_0": {
                "format": "mxfp4-pack-quantized",
                "weights": {"num_bits": 4, "group_size": 32, "scale_dtype": "torch.uint8"},
            }},
        },
    }
    vision = {
        "vt_num_hidden_layers": 27, "vt_hidden_size": 1024,
        "text_hidden_size": HIDDEN_SIZE, "mm_projector_type": "patchmergerv2",
    }
    config = {
        "model_type": "kimi_k31",
        "architectures": ["KimiK31ForConditionalGeneration"],
        "text_config": text, "vision_config": vision,
        "tie_word_embeddings": False, "bos_token_id": BOS_ID,
        "eos_token_id": GENERATION_STOP_ID, "pad_token_id": PAD_ID,
        "image_placeholder": "<|kimi_image_placeholder|>",
        "media_placeholder_token_id": IMAGE_PLACEHOLDER_ID,
    }
    generation = {"eos_token_id": GENERATION_STOP_ID}
    return config, generation


def valid_catalog():
    embedding_bytes = VOCAB_SIZE * HIDDEN_SIZE * 2
    head_bytes = VOCAB_SIZE * HIDDEN_SIZE * 2
    norm_bytes = HIDDEN_SIZE * 2
    tensors = {
        EMBEDDING_TENSOR: {
            "name": EMBEDDING_TENSOR, "role": "embedding",
            "shape": [VOCAB_SIZE, HIDDEN_SIZE], "dtype": "BF16",
            "storage_kind": "native", "layer": None, "expert": None,
            "payload_bytes": embedding_bytes, "payload_start": 100,
            "payload_end": 100 + embedding_bytes, "shard": "io.safetensors",
        },
        LM_HEAD_TENSOR: {
            "name": LM_HEAD_TENSOR, "role": "output_head",
            "shape": [VOCAB_SIZE, HIDDEN_SIZE], "dtype": "BF16",
            "storage_kind": "native", "layer": None, "expert": None,
            "payload_bytes": head_bytes, "payload_start": 100 + embedding_bytes,
            "payload_end": 100 + embedding_bytes + head_bytes,
            "shard": "io.safetensors",
        },
        "language_model.model.norm.weight": {
            "name": "language_model.model.norm.weight", "role": "normalization",
            "shape": [HIDDEN_SIZE], "dtype": "BF16", "storage_kind": "native",
            "layer": None, "expert": None, "payload_bytes": norm_bytes,
            "payload_start": 100 + embedding_bytes + head_bytes,
            "payload_end": 100 + embedding_bytes + head_bytes + norm_bytes,
            "shard": "io.safetensors",
        },
    }
    return {
        "model_id": MODEL_ID, "revision": REVISION,
        "architecture": {"vocab_size": VOCAB_SIZE, "hidden_size": HIDDEN_SIZE},
        "tensors": tensors,
        "shards": {"io.safetensors": {
            "data_start": 100, "shard_size": 100 + embedding_bytes + head_bytes + norm_bytes,
        }},
    }


class TikTokenTokenizer:
    def __init__(self):
        self.special_tokens = {
            "[BOS]": BOS_ID, "[EOS]": TOKENIZER_EOS_ID,
            "<|end_of_msg|>": GENERATION_STOP_ID, "[PAD]": PAD_ID,
            "<|open|>": 163587, "<|close|>": 163588, "<|sep|>": 163589,
        }
        assigned = set(self.special_tokens.values())
        for token_id in range(163584, VOCAB_SIZE):
            if token_id not in assigned:
                self.special_tokens[f"<|reserved_{token_id}|>"] = token_id
        self.bos_id = BOS_ID
        self.eos_id = TOKENIZER_EOS_ID
        self.vocab_size = VOCAB_SIZE

    def __len__(self):
        return VOCAB_SIZE


class KimiK31AdapterTests(unittest.TestCase):
    def test_pinned_config_dimensions_and_layer_families(self):
        config, generation = valid_config()
        profile = validate_kimi_config(config, generation)
        self.assertEqual(profile["vocab_size"], 163840)
        self.assertEqual(profile["decoder_layers"], 93)
        self.assertEqual(profile["kda_layers"], 69)
        self.assertEqual(profile["dsa_layers"], 24)
        self.assertFalse(profile["embedding_rows_tied_to_lm_head"])

    def test_tokenizer_and_generation_eos_are_not_same(self):
        config, _ = valid_config()
        contract = validate_tokenizer_contract(TikTokenTokenizer(), config)
        self.assertEqual(contract["tokenizer_eos_token_id"], 163585)
        self.assertEqual(contract["generation_eos_token_id"], 163586)
        self.assertNotEqual(TOKENIZER_EOS_ID, GENERATION_STOP_ID)

    def test_special_ids_match_checkpoint_contract(self):
        config, _ = valid_config()
        validate_tokenizer_contract(TikTokenTokenizer(), config)
        tokenizer = TikTokenTokenizer()
        tokenizer.special_tokens["<|end_of_msg|>"] = TOKENIZER_EOS_ID
        with self.assertRaises(KimiK31ContractError):
            validate_tokenizer_contract(tokenizer, config)

    def test_kimi_io_tensors_are_distinct_and_correct_shape(self):
        result = validate_kimi_io_tensor_contract(valid_catalog())
        self.assertEqual(result["embedding"]["shape"], [VOCAB_SIZE, HIDDEN_SIZE])
        self.assertEqual(result["lm_head"]["shape"], [VOCAB_SIZE, HIDDEN_SIZE])
        self.assertEqual(result["final_norm"]["shape"], [HIDDEN_SIZE])
        self.assertFalse(result["weights_are_tied"])

    def test_missing_lm_head_fails_closed(self):
        catalog = valid_catalog()
        del catalog["tensors"][LM_HEAD_TENSOR]
        with self.assertRaises(KimiK31ContractError):
            validate_kimi_io_tensor_contract(catalog)

    def test_overlapping_embedding_and_lm_head_ranges_fail(self):
        catalog = valid_catalog()
        catalog["tensors"][LM_HEAD_TENSOR]["payload_start"] = 100
        catalog["tensors"][LM_HEAD_TENSOR]["payload_end"] = 100 + VOCAB_SIZE * HIDDEN_SIZE * 2
        with self.assertRaises(KimiK31ContractError):
            validate_kimi_io_tensor_contract(catalog)

    def test_full_shard_out_of_bounds_fails(self):
        catalog = valid_catalog()
        catalog["shards"]["io.safetensors"]["shard_size"] = 1024
        with self.assertRaises(KimiK31ContractError):
            validate_kimi_io_tensor_contract(catalog)

    def test_sparse_row_groups_do_not_remap_token_ids(self):
        self.assertEqual(_group_ids([3, 4, 4, 9, 11]), [(3, 4), (9, 9), (11, 11)])
        self.assertEqual(_group_ids([3, 5, 9], max_gap_rows=1), [(3, 5), (9, 9)])

    def test_token_ids_outside_vocabulary_fail(self):
        with self.assertRaises(KimiK31ContractError):
            _group_ids([VOCAB_SIZE])
        with self.assertRaises(KimiK31ContractError):
            _group_ids([-1])

    def test_tied_embedding_flag_is_rejected(self):
        config, generation = valid_config()
        config["text_config"]["tie_word_embeddings"] = True
        with self.assertRaises(KimiK31ContractError):
            validate_kimi_config(config, generation)

    def test_wrong_generation_stop_id_is_rejected(self):
        config, generation = valid_config()
        generation["eos_token_id"] = TOKENIZER_EOS_ID
        with self.assertRaises(KimiK31ContractError):
            validate_kimi_config(config, generation)

    def test_wrong_model_revision_catalog_is_rejected(self):
        catalog = valid_catalog()
        catalog["revision"] = "not-pinned"
        with self.assertRaises(KimiK31ContractError):
            validate_kimi_io_tensor_contract(catalog)

    def test_include_vectors_returns_decoded_real_bf16_row(self):
        token_id = 7
        row_bytes = HIDDEN_SIZE * 2
        payload_start = 8192
        payload_end = payload_start + VOCAB_SIZE * row_bytes
        shard_size = payload_end
        start = payload_start + token_id * row_bytes
        end = start + row_bytes - 1
        expected_range = f"bytes {start}-{end}/{shard_size}"
        raw = np.full(HIDDEN_SIZE, 0x3F00, dtype="<u2").tobytes()

        class FakeResponse:
            status_code = 206

            def __init__(self):
                self.headers = {"Content-Range": expected_range}

            def iter_content(self, chunk_size):
                self.requested_chunk_size = chunk_size
                yield raw

            def close(self):
                pass

        class FakeSession:
            def __init__(self):
                self.requested_range = None
                self.requested_url = None
                self.requested_timeout = None
                self.stream_requested = False

            def get(self, url, *, headers, stream, timeout):
                self.requested_range = headers.get("Range")
                self.requested_url = url
                self.requested_timeout = timeout
                self.stream_requested = stream
                if self.requested_range != f"bytes={start}-{end}":
                    raise AssertionError(
                        f"requested Range {self.requested_range!r} != bytes={start}-{end}"
                    )
                if stream is not True:
                    raise AssertionError("embedding probe must request streaming response")
                return FakeResponse()

        fake_session = FakeSession()
        fake_hub = SimpleNamespace(hf_hub_url=lambda *args, **kwargs: "https://unit.test/shard")
        catalog = {
            "model_id": MODEL_ID,
            "revision": REVISION,
            "tensors": {
                EMBEDDING_TENSOR: {
                    "name": EMBEDDING_TENSOR,
                    "shape": [VOCAB_SIZE, HIDDEN_SIZE],
                    "dtype": "BF16",
                    "shard": "io.safetensors",
                    "payload_start": payload_start,
                    "payload_end": payload_end,
                }
            },
            "shards": {"io.safetensors": {"shard_size": shard_size}},
        }
        with patch.dict("sys.modules", {"huggingface_hub": fake_hub}), patch(
            "requests.Session", return_value=fake_session
        ):
            report = fetch_real_embedding_rows(
                catalog, {}, [token_id], include_vectors=True,
            )

        vector = report["vectors"][str(token_id)]
        self.assertEqual(len(vector), HIDDEN_SIZE)
        self.assertTrue(np.allclose(vector, np.full(HIDDEN_SIZE, 0.5)))
        self.assertEqual(report["rows"][str(token_id)]["dimension"], HIDDEN_SIZE)
        self.assertEqual(report["rows"][str(token_id)]["row_bytes"], row_bytes)
        self.assertEqual(report["payload_bytes_read"], row_bytes)
        self.assertEqual(report["range_count"], 1)
        self.assertEqual(fake_session.requested_url, "https://unit.test/shard")
        self.assertEqual(fake_session.requested_range, f"bytes={start}-{end}")
        self.assertTrue(fake_session.stream_requested)
        self.assertEqual(fake_session.requested_timeout, (20, 180))
        self.assertFalse(report["full_embedding_tensor_downloaded"])
        self.assertFalse(report["full_shard_downloaded"])

    def test_export_real_decoder_input_embedding_writes_verified_vector(self):
        class FakeAdapter:
            def encode_text(self, prompt):
                self.prompt = prompt
                return [100, 101, 102]

            def decode(self, token_ids, *, skip_special_tokens=False):
                return "ि"

        adapter = FakeAdapter()
        embedding = {
            "rows": {"102": {
                "dimension": HIDDEN_SIZE,
                "row_bytes": HIDDEN_SIZE * 2,
                "sha256": "a" * 64,
            }},
            "vectors": {"102": [0.25] * HIDDEN_SIZE},
        }
        with patch(
            "kimi_k31_neurocore_adapter.fetch_real_embedding_rows",
            return_value=embedding,
        ) as fetch:
            with tempfile.TemporaryDirectory() as temp_dir:
                output = Path(temp_dir) / "real-input.json"
                result = export_real_decoder_input_embedding(
                    valid_catalog(), adapter,
                    "नमस्ते। भारत की राजधानी क्या है?",
                    output,
                )
                payload = json.loads(output.read_text(encoding="utf-8"))

        fetch.assert_called_once()
        self.assertEqual(fetch.call_args.args[2], [102])
        self.assertTrue(fetch.call_args.kwargs["include_vectors"])
        self.assertEqual(result["token_id"], 102)
        self.assertEqual(result["embedding_dimensions"], HIDDEN_SIZE)
        self.assertEqual(payload["source_dtype"], "BF16")
        self.assertEqual(payload["source_row_sha256"], "a" * 64)
        self.assertEqual(len(payload["vector"]), HIDDEN_SIZE)
        self.assertFalse(payload["full_prompt_context_processed"])

    def test_export_real_decoder_input_embedding_sequence_preserves_order_and_hashes(self):
        class FakeAdapter:
            def encode_text(self, prompt):
                return [41, 42, 43, 44]
            def decode(self, token_ids, *, skip_special_tokens=False):
                return f"tok{token_ids[0]}"

        adapter = FakeAdapter()
        embedding = {
            "rows": {
                "43": {"dimension": HIDDEN_SIZE, "row_bytes": HIDDEN_SIZE * 2, "sha256": "a" * 64},
                "44": {"dimension": HIDDEN_SIZE, "row_bytes": HIDDEN_SIZE * 2, "sha256": "b" * 64},
            },
            "vectors": {"43": [0.125] * HIDDEN_SIZE, "44": [0.25] * HIDDEN_SIZE},
        }
        with patch("kimi_k31_neurocore_adapter.fetch_real_embedding_rows", return_value=embedding) as fetch:
            with tempfile.TemporaryDirectory() as temp_dir:
                output = Path(temp_dir) / "sequence.json"
                result = export_real_decoder_input_embedding_sequence(
                    valid_catalog(), adapter, "Hindi prompt", output, max_tokens=2,
                )
                payload = json.loads(output.read_text(encoding="utf-8"))

        fetch.assert_called_once()
        self.assertEqual(fetch.call_args.args[2], [43, 44])
        self.assertTrue(fetch.call_args.kwargs["include_vectors"])
        self.assertEqual(result["token_ids"], [43, 44])
        self.assertEqual(payload["token_ids"], [43, 44])
        self.assertEqual(payload["token_texts"], ["tok43", "tok44"])
        self.assertEqual(payload["rows"][0]["sha256"], "a" * 64)
        self.assertEqual(payload["rows"][1]["sha256"], "b" * 64)
        self.assertEqual(len(payload["vectors"]), 2)
        self.assertEqual(len(payload["vectors"][0]), HIDDEN_SIZE)
        self.assertEqual(len(payload["vectors"][1]), HIDDEN_SIZE)
        self.assertFalse(payload["full_prompt_context_processed"])

    def test_embedding_sequence_export_rejects_bad_length_and_digest(self):
        class FakeAdapter:
            def encode_text(self, prompt):
                return [41, 42]
            def decode(self, token_ids, *, skip_special_tokens=False):
                return "tok"

        adapter = FakeAdapter()
        with self.assertRaises(KimiK31ContractError):
            export_real_decoder_input_embedding_sequence(
                valid_catalog(), adapter, "prompt", Path("ignored.json"), max_tokens=1,
            )
        bad = {
            "rows": {"41": {"dimension": HIDDEN_SIZE, "row_bytes": HIDDEN_SIZE * 2, "sha256": "Z" * 64},
                    "42": {"dimension": HIDDEN_SIZE, "row_bytes": HIDDEN_SIZE * 2, "sha256": "b" * 64}},
            "vectors": {"41": [0.1] * HIDDEN_SIZE, "42": [0.2] * HIDDEN_SIZE},
        }
        with patch("kimi_k31_neurocore_adapter.fetch_real_embedding_rows", return_value=bad):
            with self.assertRaises(KimiK31ContractError):
                export_real_decoder_input_embedding_sequence(
                    valid_catalog(), adapter, "prompt", Path("ignored.json"), max_tokens=2,
                )

    def test_include_vectors_false_omits_materialized_vectors(self):
        token_id = 7
        row_bytes = HIDDEN_SIZE * 2
        payload_start = 8192
        payload_end = payload_start + VOCAB_SIZE * row_bytes
        shard_size = payload_end
        start = payload_start + token_id * row_bytes
        end = start + row_bytes - 1
        expected_range = f"bytes {start}-{end}/{shard_size}"
        raw = np.full(HIDDEN_SIZE, 0x3F00, dtype="<u2").tobytes()

        class FakeResponse:
            status_code = 206

            def __init__(self):
                self.headers = {"Content-Range": expected_range}

            def iter_content(self, chunk_size):
                yield raw

            def close(self):
                pass

        fake_hub = SimpleNamespace(hf_hub_url=lambda *args, **kwargs: "https://unit.test/shard")
        catalog = {
            "model_id": MODEL_ID, "revision": REVISION,
            "tensors": {EMBEDDING_TENSOR: {
                "name": EMBEDDING_TENSOR, "shard": "io.safetensors",
                "payload_start": payload_start, "payload_end": payload_end,
            }},
            "shards": {"io.safetensors": {"shard_size": shard_size}},
        }
        with patch.dict("sys.modules", {"huggingface_hub": fake_hub}), patch(
            "requests.Session", return_value=SimpleNamespace(
                get=lambda *args, **kwargs: FakeResponse()
            )
        ):
            report = fetch_real_embedding_rows(catalog, {}, [token_id])
        self.assertNotIn("vectors", report)
        self.assertEqual(report["rows"][str(token_id)]["dimension"], HIDDEN_SIZE)


if __name__ == "__main__":
    unittest.main(verbosity=2)
