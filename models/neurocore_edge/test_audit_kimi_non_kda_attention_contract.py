from __future__ import annotations

import copy
import unittest

from audit_kimi_non_kda_attention_contract import (
    EXPECTED_ATTENTION_SHAPES,
    MODEL_ID,
    REVISION,
    audit_non_kda_attention_contract,
)


class NonKDAAttentionContractTests(unittest.TestCase):
    def make_catalog(self, layers=(3, 7)):
        tensors = {}
        for layer in layers:
            prefix = f"language_model.model.layers.{layer}."
            for suffix, shape in EXPECTED_ATTENTION_SHAPES.items():
                name = prefix + suffix
                tensors[name] = {
                    "name": name,
                    "layer": layer,
                    "role": "attention",
                    "shape": list(shape),
                    "dtype": "BF16",
                    "storage_kind": "native",
                    "expert": None,
                    "payload_bytes": 0,
                }
        return {
            "model_id": MODEL_ID,
            "revision": REVISION,
            "tensors": tensors,
            "shards": {},
        }

    def test_all_expected_layer_signatures_pass(self):
        report = audit_non_kda_attention_contract(
            self.make_catalog(),
            expected_layer_indices=(3, 7),
        )
        self.assertEqual(
            report["status"], "PASS_KIMI_NON_KDA_ATTENTION_TENSOR_CONTRACT"
        )
        self.assertEqual(report["expected_attention_tensor_count"], 20)
        self.assertEqual(report["verified_attention_tensor_count"], 20)
        self.assertEqual([x["status"] for x in report["layers"]], ["PASS", "PASS"])

    def test_missing_tensor_fails_closed(self):
        catalog = self.make_catalog(layers=(3,))
        del catalog["tensors"]["language_model.model.layers.3.self_attn.q_a_proj.weight"]
        report = audit_non_kda_attention_contract(
            catalog, expected_layer_indices=(3,)
        )
        self.assertTrue(report["status"].startswith("FAIL_"))
        self.assertEqual(report["layers"][0]["verified_tensor_count"], 9)

    def test_shape_dtype_role_storage_and_expert_mismatches_fail(self):
        catalog = self.make_catalog(layers=(3,))
        target = catalog["tensors"][
            "language_model.model.layers.3.self_attn.q_b_proj.weight"
        ]
        target["shape"] = [1, 1]
        target["dtype"] = "F32"
        target["role"] = "other"
        target["storage_kind"] = "packed"
        target["expert"] = 4
        report = audit_non_kda_attention_contract(
            catalog, expected_layer_indices=(3,)
        )
        self.assertTrue(report["status"].startswith("FAIL_"))
        problems = report["layers"][0]["mismatches"][0]["problems"]
        self.assertEqual(len(problems), 5)

    def test_conflicting_kda_signature_is_rejected(self):
        catalog = self.make_catalog(layers=(3,))
        name = "language_model.model.layers.3.self_attn.A_log"
        catalog["tensors"][name] = {
            "name": name, "layer": 3, "role": "attention",
            "shape": [128], "dtype": "BF16", "storage_kind": "native",
            "expert": None,
        }
        report = audit_non_kda_attention_contract(
            catalog, expected_layer_indices=(3,)
        )
        self.assertTrue(report["status"].startswith("FAIL_"))
        self.assertTrue(report["layers"][0]["kda_signature_conflicts"])

    def test_wrong_revision_is_rejected(self):
        catalog = self.make_catalog()
        catalog["revision"] = "0" * 40
        with self.assertRaisesRegex(ValueError, "pinned"):
            audit_non_kda_attention_contract(
                catalog, expected_layer_indices=(3, 7)
            )

    def test_metadata_only_and_not_generation_ready(self):
        catalog = self.make_catalog()
        before = copy.deepcopy(catalog)
        report = audit_non_kda_attention_contract(
            catalog, expected_layer_indices=(3, 7)
        )
        self.assertEqual(catalog, before)
        self.assertEqual(report["safety"]["tensor_payload_bytes_read"], 0)
        self.assertEqual(report["safety"]["tensor_payload_bytes_downloaded"], 0)
        self.assertFalse(
            report["execution_readiness"]["full_transformer_generation_ready"]
        )

    def test_invalid_duplicate_layer_list_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "unique"):
            audit_non_kda_attention_contract(
                self.make_catalog(), expected_layer_indices=(3, 3)
            )


if __name__ == "__main__":
    unittest.main()
