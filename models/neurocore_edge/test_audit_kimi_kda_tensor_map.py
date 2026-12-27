from __future__ import annotations

import unittest

from audit_kimi_kda_tensor_map import (
    KDAAuditError, audit_kda_catalog, expected_kda_tensors,
    MODEL_ID, REVISION,
)


class KimiKDATensorMapAuditTests(unittest.TestCase):
    def build_catalog(self, layers=2, hidden=8, heads=2, dim=3, kernel=2):
        expected = expected_kda_tensors(hidden, heads, dim, kernel)
        tensors = {}
        for layer in range(layers):
            root = f"language_model.model.layers.{layer}.self_attn."
            for suffix, (dtype, shape) in expected.items():
                name = root + suffix
                tensors[name] = {
                    "name": name,
                    "layer": layer,
                    "role": "attention",
                    "storage_kind": "native",
                    "dtype": dtype,
                    "shape": shape,
                    "expert": None,
                }
        return {
            "model_id": MODEL_ID,
            "revision": REVISION,
            "tensors": tensors,
            "shards": {"shard-00001.safetensors": {}},
        }

    def test_all_required_tensors_across_layers_pass(self):
        catalog = self.build_catalog()
        report = audit_kda_catalog(
            catalog, hidden_size=8, num_heads=2, head_dim=3,
            conv_kernel_size=2, expected_kda_layers=2,
        )
        self.assertEqual(report["status"], "PASS_PINNED_KIMI_KDA_TENSOR_MAP_AUDIT")
        self.assertEqual(report["kda_layer_indices"], [0, 1])
        self.assertEqual(report["verified_tensor_count"], 28)
        self.assertEqual(report["safety"]["tensor_payload_bytes_read"], 0)

    def test_missing_key_fails(self):
        catalog = self.build_catalog(layers=1)
        catalog["tensors"].pop(
            "language_model.model.layers.0.self_attn.v_proj.weight"
        )
        report = audit_kda_catalog(
            catalog, hidden_size=8, num_heads=2, head_dim=3,
            conv_kernel_size=2, expected_kda_layers=1,
        )
        self.assertTrue(report["status"].startswith("FAIL_"))
        self.assertTrue(any("v_proj.weight: missing" in x for x in report["issues"]))

    def test_wrong_dtype_shape_role_and_storage_fail(self):
        catalog = self.build_catalog(layers=1)
        row = catalog["tensors"]["language_model.model.layers.0.self_attn.q_proj.weight"]
        row["dtype"] = "F32"
        row["shape"] = [1, 1]
        row["role"] = "mlp"
        row["storage_kind"] = "packed"
        report = audit_kda_catalog(
            catalog, hidden_size=8, num_heads=2, head_dim=3,
            conv_kernel_size=2, expected_kda_layers=1,
        )
        self.assertTrue(report["status"].startswith("FAIL_"))
        self.assertTrue(any("dtype" in x and "shape" in x and "role" in x for x in report["issues"]))

    def test_wrong_checkpoint_revision_rejected(self):
        catalog = self.build_catalog()
        catalog["revision"] = "0" * 40
        with self.assertRaisesRegex(KDAAuditError, "pinned"):
            audit_kda_catalog(catalog)

    def test_unexpected_kda_layer_count_fails(self):
        catalog = self.build_catalog(layers=2)
        report = audit_kda_catalog(
            catalog, hidden_size=8, num_heads=2, head_dim=3,
            conv_kernel_size=2, expected_kda_layers=3,
        )
        self.assertTrue(report["status"].startswith("FAIL_"))
        self.assertTrue(any("KDA layer count" in x for x in report["issues"]))


if __name__ == "__main__":
    unittest.main()
