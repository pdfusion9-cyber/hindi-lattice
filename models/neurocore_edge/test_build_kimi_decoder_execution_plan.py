from __future__ import annotations

import unittest

from audit_kimi_decoder_layer_inventory import MODEL_ID, REVISION
from build_kimi_decoder_execution_plan import (
    LAYER_BLOCKERS,
    NON_KDA_LAYER_INDICES,
    build_decoder_execution_plan,
)


def fixture_catalog():
    non_kda = set(NON_KDA_LAYER_INDICES)
    tensors = {}
    for layer in range(93):
        prefix = f"language_model.model.layers.{layer}."
        if layer in non_kda:
            names = (
                "self_attn.q_a_proj.weight",
                "self_attn.indexer.wk.weight",
            )
        else:
            names = (
                "self_attn.q_conv1d.weight",
                "self_attn.A_log",
                "self_attn.f_a_proj.weight",
            )
        for suffix in names:
            name = prefix + suffix
            tensors[name] = {
                "name": name, "layer": layer, "role": "attention",
                "shape": [1, 1], "dtype": "BF16",
                "storage_kind": "native", "expert": None,
            }
        norm = prefix + "input_layernorm.weight"
        tensors[norm] = {
            "name": norm, "layer": layer, "role": "normalization",
            "shape": [1], "dtype": "BF16",
            "storage_kind": "native", "expert": None,
        }
        router = prefix + "mlp.gate.weight"
        tensors[router] = {
            "name": router, "layer": layer, "role": "router",
            "shape": [1, 1], "dtype": "BF16",
            "storage_kind": "native", "expert": None,
        }
        expert = prefix + "mlp.experts.0.w1.weight"
        tensors[expert] = {
            "name": expert, "layer": layer, "role": "routed_expert",
            "shape": [1, 1], "dtype": "BF16",
            "storage_kind": "native", "expert": 0,
        }
    for name, role in (
        ("language_model.embed_tokens.weight", "token_embedding"),
        ("lm_head.weight", "output_head"),
        ("language_model.norm.weight", "normalization"),
    ):
        tensors[name] = {
            "name": name, "layer": None, "role": role,
            "shape": [1, 1], "dtype": "BF16",
            "storage_kind": "native", "expert": None,
        }
    return {"model_id": MODEL_ID, "revision": REVISION, "tensors": tensors, "shards": {}}


class DecoderExecutionPlanTests(unittest.TestCase):
    def test_builds_ordered_93_layer_plan(self):
        report = build_decoder_execution_plan(fixture_catalog())
        self.assertEqual(report["status"], "PASS_KIMI_ORDERED_DECODER_EXECUTION_PLAN")
        self.assertEqual(report["layer_count"], 93)
        self.assertEqual(report["layer_indices"], list(range(93)))

    def test_kda_and_non_kda_layer_family_counts(self):
        report = build_decoder_execution_plan(fixture_catalog())
        self.assertEqual(report["kda_layer_count"], 69)
        self.assertEqual(report["non_kda_attention_layer_count"], 24)
        self.assertEqual(report["non_kda_attention_layer_indices"], list(NON_KDA_LAYER_INDICES))

    def test_attention_backend_is_explicit_and_conservative(self):
        report = build_decoder_execution_plan(fixture_catalog())
        by_layer = {row["layer_index"]: row for row in report["ordered_execution_plan"]}
        self.assertEqual(by_layer[1]["attention_backend_reference"], "KDA_CPU_REFERENCE")
        self.assertEqual(by_layer[3]["attention_backend_reference"], "DSA_MLA_CPU_REFERENCE")
        self.assertEqual(by_layer[3]["attention_family"], "NON_KDA_ATTENTION_UNCLASSIFIED")

    def test_only_explicitly_smoked_layers_are_marked(self):
        report = build_decoder_execution_plan(fixture_catalog())
        by_layer = {row["layer_index"]: row for row in report["ordered_execution_plan"]}
        self.assertTrue(by_layer[1]["real_checkpoint_attention_payload_smoke_verified"])
        self.assertTrue(by_layer[2]["real_checkpoint_attention_payload_smoke_verified"])
        self.assertTrue(by_layer[3]["real_checkpoint_attention_payload_smoke_verified"])
        self.assertFalse(by_layer[4]["real_checkpoint_attention_payload_smoke_verified"])

    def test_every_layer_reports_missing_block_integration(self):
        report = build_decoder_execution_plan(fixture_catalog())
        for stage in report["ordered_execution_plan"]:
            self.assertEqual(stage["blockers"], list(LAYER_BLOCKERS))
            self.assertFalse(stage["stage_executable_end_to_end"])

    def test_global_embeddings_norm_and_output_head_are_separated(self):
        report = build_decoder_execution_plan(fixture_catalog())
        globals_ = report["global_components"]
        self.assertEqual(globals_["embedding_tensor_names"], ["language_model.embed_tokens.weight"])
        self.assertEqual(globals_["output_head_tensor_names"], ["lm_head.weight"])
        self.assertEqual(globals_["global_normalization_tensor_names"], ["language_model.norm.weight"])

    def test_execution_readiness_does_not_claim_full_decoder(self):
        report = build_decoder_execution_plan(fixture_catalog())
        readiness = report["integration_readiness"]
        self.assertTrue(readiness["kda_attention_reference_available"])
        self.assertTrue(readiness["dsa_mla_attention_reference_available"])
        self.assertFalse(readiness["full_decoder_forward_ready"])
        self.assertFalse(readiness["autoregressive_text_generation_ready"])

    def test_metadata_only_safety_flags(self):
        report = build_decoder_execution_plan(fixture_catalog())
        safety = report["safety"]
        self.assertTrue(safety["metadata_only"])
        self.assertEqual(safety["tensor_payload_bytes_read"], 0)
        self.assertEqual(safety["tensor_payload_bytes_downloaded"], 0)
        self.assertFalse(safety["attention_outputs_chained"])

    def test_rejects_wrong_source_revision(self):
        catalog = fixture_catalog()
        catalog["revision"] = "0" * 40
        with self.assertRaises(ValueError):
            build_decoder_execution_plan(catalog)

    def test_rejects_missing_decoder_layer(self):
        catalog = fixture_catalog()
        del catalog["tensors"]["language_model.model.layers.92.self_attn.q_conv1d.weight"]
        del catalog["tensors"]["language_model.model.layers.92.self_attn.A_log"]
        del catalog["tensors"]["language_model.model.layers.92.self_attn.f_a_proj.weight"]
        with self.assertRaises(ValueError):
            build_decoder_execution_plan(catalog)


if __name__ == "__main__":
    unittest.main()
