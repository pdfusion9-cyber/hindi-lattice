from __future__ import annotations

import unittest

from neurocore_kimi_kda_runtime import KimiKDAError, KimiKDAProjectionRuntime


class FakeRuntime:
    def __init__(self, shapes, values=None):
        self.shapes = shapes
        self.values = values or {}
        self.calls = []

    def native_tensor_shape(self, name):
        return self.shapes[name]

    def native_tensor_values(self, name):
        return self.values[name]

    def native_matmul(self, name, rows):
        self.calls.append((name, len(rows), len(rows[0])))
        out_size = self.shapes[name][0]
        return [[0.0] * out_size for _ in rows]


class KimiKDAProjectionRuntimeTests(unittest.TestCase):
    def catalog(self, layer=1, heads=2, dim=4, hidden=8, kernel=4):
        p = heads * dim
        root = f"language_model.model.layers.{layer}.self_attn"
        shapes = {
            f"{root}.q_proj.weight": [p, hidden],
            f"{root}.k_proj.weight": [p, hidden],
            f"{root}.v_proj.weight": [p, hidden],
            f"{root}.q_conv1d.weight": [p, 1, kernel],
            f"{root}.k_conv1d.weight": [p, 1, kernel],
            f"{root}.v_conv1d.weight": [p, 1, kernel],
            f"{root}.f_a_proj.weight": [dim, hidden],
            f"{root}.f_b_proj.weight": [p, dim],
            f"{root}.b_proj.weight": [heads, hidden],
            f"{root}.A_log": [dim],
            f"{root}.dt_bias": [p],
            f"{root}.g_proj.weight": [p, hidden],
            f"{root}.o_norm.weight": [dim],
            f"{root}.o_proj.weight": [hidden, p],
        }
        dtypes = {
            "q_proj.weight": "BF16", "k_proj.weight": "BF16", "v_proj.weight": "BF16",
            "q_conv1d.weight": "F32", "k_conv1d.weight": "F32", "v_conv1d.weight": "F32",
            "f_a_proj.weight": "BF16", "f_b_proj.weight": "BF16", "b_proj.weight": "BF16",
            "A_log": "F32", "dt_bias": "F32", "g_proj.weight": "BF16",
            "o_norm.weight": "F32", "o_proj.weight": "BF16",
        }
        records = {}
        for name, shape in shapes.items():
            records[name] = {
                "name": name, "layer": layer, "role": "attention",
                "storage_kind": "native", "dtype": dtypes[name.rsplit(".", 1)[-1]] if False else
                    next(dtype for suffix, dtype in dtypes.items() if name.endswith(suffix)),
                "shape": shape,
            }
        return {"tensors": records}, shapes

    def test_exact_checkpoint_key_shape_and_role_binding(self):
        catalog, shapes = self.catalog()
        runtime = FakeRuntime(shapes)
        layer = KimiKDAProjectionRuntime.from_tensor_catalog(
            runtime, catalog, layer_index=1, hidden_size=8, num_heads=2, head_dim=4,
        )
        self.assertEqual(layer.projection_size, 8)
        self.assertEqual(layer.keys.q_proj, "language_model.model.layers.1.self_attn.q_proj.weight")

    def test_reject_missing_or_wrong_dtype_map_tensor(self):
        catalog, shapes = self.catalog()
        catalog["tensors"].pop("language_model.model.layers.1.self_attn.q_proj.weight")
        with self.assertRaisesRegex(KimiKDAError, "missing"):
            KimiKDAProjectionRuntime.from_tensor_catalog(
                FakeRuntime(shapes), catalog, layer_index=1, hidden_size=8, num_heads=2, head_dim=4,
            )
        catalog, shapes = self.catalog()
        catalog["tensors"]["language_model.model.layers.1.self_attn.q_proj.weight"]["dtype"] = "F32"
        with self.assertRaisesRegex(KimiKDAError, "metadata mismatch"):
            KimiKDAProjectionRuntime.from_tensor_catalog(
                FakeRuntime(shapes), catalog, layer_index=1, hidden_size=8, num_heads=2, head_dim=4,
            )

    def test_shape_mismatch_is_rejected_at_runtime_construction(self):
        catalog, shapes = self.catalog()
        shapes["language_model.model.layers.1.self_attn.q_proj.weight"] = [7, 8]
        with self.assertRaisesRegex(KimiKDAError, "expected"):
            KimiKDAProjectionRuntime.from_tensor_catalog(
                FakeRuntime(shapes), catalog, layer_index=1, hidden_size=8, num_heads=2, head_dim=4,
            )

    def test_nonzero_layer_key_namespace(self):
        catalog, shapes = self.catalog(layer=7)
        runtime = KimiKDAProjectionRuntime.from_tensor_catalog(
            FakeRuntime(shapes), catalog, layer_index=7, hidden_size=8, num_heads=2, head_dim=4,
        )
        self.assertEqual(runtime.layer_index, 7)

    def test_reject_non_native_and_wrong_layer_role(self):
        catalog, shapes = self.catalog()
        catalog["tensors"]["language_model.model.layers.1.self_attn.q_proj.weight"]["storage_kind"] = "packed"
        with self.assertRaisesRegex(KimiKDAError, "metadata mismatch"):
            KimiKDAProjectionRuntime.from_tensor_catalog(
                FakeRuntime(shapes), catalog, layer_index=1, hidden_size=8, num_heads=2, head_dim=4,
            )
        catalog, shapes = self.catalog()
        catalog["tensors"]["language_model.model.layers.1.self_attn.q_proj.weight"]["role"] = "mlp"
        with self.assertRaisesRegex(KimiKDAError, "metadata mismatch"):
            KimiKDAProjectionRuntime.from_tensor_catalog(
                FakeRuntime(shapes), catalog, layer_index=1, hidden_size=8, num_heads=2, head_dim=4,
            )


if __name__ == "__main__":
    unittest.main()
