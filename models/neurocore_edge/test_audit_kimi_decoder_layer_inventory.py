from __future__ import annotations

import unittest

from audit_kimi_decoder_layer_inventory import (
    MODEL_ID, REVISION, audit_decoder_inventory,
)


def tensor(name: str, layer: int | None, role: str = "attention") -> dict:
    return {
        "name": name,
        "layer": layer,
        "role": role,
        "shape": [8, 8],
        "dtype": "BF16",
        "storage_kind": "native",
        "expert": None,
    }


class KimiDecoderInventoryTests(unittest.TestCase):
    def make_catalog(self) -> dict:
        tensors = {}
        layer0 = "language_model.model.layers.0.self_attn."
        for suffix in (
            "q_proj.weight", "q_conv1d.weight", "A_log", "f_a_proj.weight",
        ):
            name = layer0 + suffix
            tensors[name] = tensor(name, 0)

        layer1 = "language_model.model.layers.1.self_attn."
        for suffix in ("q_a_proj.weight", "kv_a_proj.weight", "o_proj.weight"):
            name = layer1 + suffix
            tensors[name] = tensor(name, 1)

        for name, role in (
            ("language_model.model.layers.1.mlp.gate_proj.weight", "mlp"),
            ("language_model.model.layers.1.input_layernorm.weight", "normalization"),
            ("language_model.model.layers.1.mlp.router.weight", "router"),
            ("language_model.model.layers.1.mlp.experts.0.gate_proj.weight", "routed_expert"),
            ("language_model.model.layers.1.mlp.shared_expert.gate_proj.weight", "shared_expert"),
        ):
            tensors[name] = tensor(name, 1, role)

        tensors["language_model.model.embed_tokens.weight"] = tensor(
            "language_model.model.embed_tokens.weight", None, "embedding"
        )
        tensors["language_model.lm_head.weight"] = tensor(
            "language_model.lm_head.weight", None, "output"
        )
        return {
            "model_id": MODEL_ID,
            "revision": REVISION,
            "tensors": tensors,
            "shards": {"model-00001-of-000096.safetensors": {}},
        }

    def test_kda_and_non_kda_attention_are_distinguished(self):
        report = audit_decoder_inventory(
            self.make_catalog(),
            expected_layer_count=2,
            expected_kda_layer_count=1,
        )
        self.assertEqual(report["status"], "PASS_PINNED_KIMI_DECODER_LAYER_INVENTORY")
        self.assertEqual(report["decoder_layer_indices"], [0, 1])
        self.assertEqual(report["kda_layer_indices"], [0])
        self.assertEqual(report["non_kda_attention_layer_indices"], [1])
        self.assertEqual(
            report["layer_summaries"][0]["attention_family"],
            "KDA_LINEAR_ATTENTION",
        )
        self.assertEqual(
            report["layer_summaries"][1]["attention_family"],
            "NON_KDA_ATTENTION_UNCLASSIFIED",
        )

    def test_layer_component_inventory_counts_moe_and_norm(self):
        report = audit_decoder_inventory(
            self.make_catalog(),
            expected_layer_count=2,
            expected_kda_layer_count=1,
        )
        layer1 = report["layer_summaries"][1]
        self.assertGreaterEqual(layer1["normalization_tensor_count"], 1)
        self.assertGreaterEqual(layer1["moe_component_tensor_count"], 3)
        self.assertIn("routed_expert", layer1["component_counts"])
        self.assertIn("shared_expert", layer1["component_counts"])

    def test_unexpected_decoder_or_kda_counts_fail(self):
        report = audit_decoder_inventory(
            self.make_catalog(),
            expected_layer_count=3,
            expected_kda_layer_count=2,
        )
        self.assertTrue(report["status"].startswith("FAIL_"))
        self.assertTrue(any("decoder layer count" in item for item in report["issues"]))
        self.assertTrue(any("KDA layer count" in item for item in report["issues"]))

    def test_wrong_model_revision_is_rejected(self):
        catalog = self.make_catalog()
        catalog["revision"] = "0" * 40
        with self.assertRaisesRegex(ValueError, "pinned"):
            audit_decoder_inventory(catalog)

    def test_metadata_only_execution_readiness_is_explicit(self):
        report = audit_decoder_inventory(
            self.make_catalog(),
            expected_layer_count=2,
            expected_kda_layer_count=1,
        )
        self.assertEqual(report["safety"]["tensor_payload_bytes_read"], 0)
        self.assertEqual(report["safety"]["tensor_payload_bytes_downloaded"], 0)
        self.assertFalse(
            report["execution_readiness"]["full_transformer_generation_ready"]
        )


if __name__ == "__main__":
    unittest.main()
