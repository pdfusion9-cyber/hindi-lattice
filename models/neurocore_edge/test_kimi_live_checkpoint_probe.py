import hashlib
import struct
import tempfile
import unittest
from unittest.mock import Mock, patch
from pathlib import Path

from kimi_live_checkpoint_probe import validate_config, select_routed_pair, decode_full_tensor_rows, request_range
from kimi_mxfp4_decoder import decode_mxfp4_group


def sample_config():
    return {
        "architectures": ["KimiK31ForConditionalGeneration"],
        "model_type": "kimi_k31",
        "text_config": {
            "model_type": "kimi_linear",
            "num_hidden_layers": 93,
            "num_experts": 896,
            "vocab_size": 163840,
            "quantization_config": {
                "quant_method": "compressed-tensors",
                "format": "mxfp4-pack-quantized",
                "config_groups": {
                    "group_0": {
                        "format": "mxfp4-pack-quantized",
                        "weights": {
                            "num_bits": 4,
                            "group_size": 32,
                            "scale_dtype": "torch.uint8",
                        },
                    }
                },
            },
        },
    }


class LiveKimiProbeTests(unittest.TestCase):
    def test_validates_official_nested_kimi_config(self):
        result = validate_config(sample_config())
        self.assertEqual(result["root_model_type"], "kimi_k31")
        self.assertEqual(result["text_model_type"], "kimi_linear")
        self.assertEqual(result["layers"], 93)
        self.assertEqual(result["experts"], 896)
        self.assertEqual(result["group_size"], 32)

    def test_rejects_wrong_revision_architecture_shape(self):
        config = sample_config()
        config["text_config"]["num_experts"] = 8
        with self.assertRaisesRegex(ValueError, "expert count"):
            validate_config(config)

    def test_selects_paired_routed_expert_and_skips_shared(self):
        weight_map = {
            "model.layers.1.shared_experts.0.gate_proj.weight_packed": "model-00001-of-00096.safetensors",
            "model.layers.1.shared_experts.0.gate_proj.weight_scale": "model-00001-of-00096.safetensors",
            "model.layers.1.experts.7.gate_proj.weight_packed": "model-00001-of-00096.safetensors",
            "model.layers.1.experts.7.gate_proj.weight_scale": "model-00001-of-00096.safetensors",
        }
        packed, scale, shard = select_routed_pair(weight_map)
        self.assertEqual(packed, "model.layers.1.experts.7.gate_proj.weight_packed")
        self.assertEqual(scale, "model.layers.1.experts.7.gate_proj.weight_scale")
        self.assertEqual(shard, "model-00001-of-00096.safetensors")


    def test_selects_requested_expert_pair_exactly(self):
        weight_map = {
            "language_model.model.layers.1.block_sparse_moe.experts.0.w1.weight_packed": "model-00002-of-000096.safetensors",
            "language_model.model.layers.1.block_sparse_moe.experts.0.w1.weight_scale": "model-00002-of-000096.safetensors",
            "language_model.model.layers.1.block_sparse_moe.experts.7.w1.weight_packed": "model-00003-of-000096.safetensors",
            "language_model.model.layers.1.block_sparse_moe.experts.7.w1.weight_scale": "model-00003-of-000096.safetensors",
        }
        packed, scale, shard = select_routed_pair(
            weight_map,
            "language_model.model.layers.1.block_sparse_moe.experts.7.w1.weight_packed",
        )
        self.assertEqual(packed, "language_model.model.layers.1.block_sparse_moe.experts.7.w1.weight_packed")
        self.assertEqual(scale, "language_model.model.layers.1.block_sparse_moe.experts.7.w1.weight_scale")
        self.assertEqual(shard, "model-00003-of-000096.safetensors")

    def test_requested_tensor_must_have_its_exact_scale_pair(self):
        key = "language_model.model.layers.1.block_sparse_moe.experts.7.w1.weight_packed"
        with self.assertRaisesRegex(ValueError, "no paired scale"):
            select_routed_pair({key: "model-00003-of-000096.safetensors"}, key)

    def test_decode_persists_fp32_tensor_and_checks_digest(self):
        packed = bytes([0x10] * 32)
        scales = bytes([127, 127])
        expected_values = (
            decode_mxfp4_group(packed[:16], 127)
            + decode_mxfp4_group(packed[16:], 127)
        )
        expected_blob = struct.pack("<64f", *expected_values)
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "decoded.f32"
            report = decode_full_tensor_rows(
                packed, scales, [2, 16], [2, 1], decoded_output=output
            )
            self.assertEqual(output.read_bytes(), expected_blob)
            self.assertEqual(output.stat().st_size, 256)
            self.assertEqual(report["decoded_bytes"], 256)
            self.assertEqual(
                report["decoded_tensor_sha256"],
                hashlib.sha256(expected_blob).hexdigest(),
            )
            self.assertEqual(report["decoded_tensor_file"], str(output.resolve()))

    def test_rejects_missing_scale_pair(self):
        with self.assertRaisesRegex(ValueError, "no non-shared routed-expert"):
            select_routed_pair({
                "model.layers.1.experts.7.gate_proj.weight_packed": "model-00001-of-00096.safetensors"
            })



    def test_request_range_retries_huggingface_429_then_validates_content_range(self):
        limited = Mock()
        limited.status_code = 429
        limited.headers = {"Retry-After": "1"}
        success = Mock()
        success.status_code = 206
        success.headers = {"Content-Range": "bytes 4-7/100"}
        success.raw.read.return_value = b"DATA"

        with patch("kimi_live_checkpoint_probe.requests.get", side_effect=[limited, success]) as get:
            with patch("kimi_live_checkpoint_probe.time.sleep") as sleep:
                data, total = request_range("https://huggingface.co/example", 4, 7, None)

        self.assertEqual(data, b"DATA")
        self.assertEqual(total, 100)
        self.assertEqual(get.call_count, 2)
        sleep.assert_called_once_with(1.0)
        limited.close.assert_called_once()
        success.close.assert_called_once()

if __name__ == "__main__":
    unittest.main()
