from __future__ import annotations

import math
import unittest

from neurocore_kimi_kda_runtime import KimiKDAProjectionRuntime


class FakeRuntime:
    def __init__(self, shapes, values):
        self.shapes = shapes
        self.values = values
        self.calls = []

    def native_tensor_shape(self, name):
        return self.shapes[name]

    def native_tensor_values(self, name):
        return self.values[name]

    def native_matmul(self, name, rows):
        self.calls.append((name, len(rows), len(rows[0])))
        return [[0.0] * self.shapes[name][0] for _ in rows]


class KimiKDAForwardTests(unittest.TestCase):
    def fake_catalog(self, layer=1, heads=2, dim=4, hidden=8, kernel=4):
        projection = heads * dim
        root = f"language_model.model.layers.{layer}.self_attn."
        shapes = {
            "q_proj.weight": [projection, hidden],
            "k_proj.weight": [projection, hidden],
            "v_proj.weight": [projection, hidden],
            "q_conv1d.weight": [projection, 1, kernel],
            "k_conv1d.weight": [projection, 1, kernel],
            "v_conv1d.weight": [projection, 1, kernel],
            "f_a_proj.weight": [dim, hidden],
            "f_b_proj.weight": [projection, dim],
            "b_proj.weight": [heads, hidden],
            "A_log": [dim],
            "dt_bias": [projection],
            "g_proj.weight": [projection, hidden],
            "o_norm.weight": [dim],
            "o_proj.weight": [hidden, projection],
        }
        dtypes = {
            "q_proj.weight": "BF16", "k_proj.weight": "BF16", "v_proj.weight": "BF16",
            "q_conv1d.weight": "F32", "k_conv1d.weight": "F32", "v_conv1d.weight": "F32",
            "f_a_proj.weight": "BF16", "f_b_proj.weight": "BF16", "b_proj.weight": "BF16",
            "A_log": "F32", "dt_bias": "F32", "g_proj.weight": "BF16",
            "o_norm.weight": "F32", "o_proj.weight": "BF16",
        }
        records, runtime_shapes, values = {}, {}, {}
        for suffix, shape in shapes.items():
            name = root + suffix
            runtime_shapes[name] = shape
            records[name] = {
                "name": name, "layer": layer, "role": "attention",
                "storage_kind": "native", "dtype": dtypes[suffix],
                "shape": shape, "expert": None,
            }
            if len(shape) == 1:
                values[name] = [1.0] * shape[0] if suffix == "o_norm.weight" else [0.0] * shape[0]
            elif len(shape) == 3:
                values[name] = [0.0] * math.prod(shape)
        return {"tensors": records}, runtime_shapes, values

    def test_real_runtime_path_composes_projection_conv_gates_recurrence_and_state(self):
        catalog, shapes, values = self.fake_catalog()
        runtime = FakeRuntime(shapes, values)
        layer = KimiKDAProjectionRuntime.from_tensor_catalog(
            runtime, catalog, layer_index=1, hidden_size=8, num_heads=2,
            head_dim=4, conv_kernel_size=4,
        )
        hidden = [
            [0.0] * 8,
            [0.125, -0.25, 0.375, -0.5, 0.625, -0.75, 0.875, -1.0],
        ]
        result = layer.forward(hidden)
        self.assertEqual(result["status"], "PASS_KIMI_KDA_MAPPED_CPU_FORWARD")
        self.assertEqual(len(result["output"]), 2)
        self.assertTrue(all(len(row) == 8 for row in result["output"]))
        self.assertTrue(all(math.isfinite(value) for row in result["output"] for value in row))
        self.assertEqual(len(result["state"].recurrent.values), 2)
        self.assertEqual(len(result["state"].q_conv), 8)
        self.assertEqual(len(runtime.calls), 8)
        self.assertTrue(result["safety"]["qkv_causal_depthwise_conv_included"])
        self.assertTrue(result["safety"]["recurrent_delta_rule_included"])

    def test_forward_rejects_wrong_hidden_width_before_weight_execution(self):
        catalog, shapes, values = self.fake_catalog()
        runtime = FakeRuntime(shapes, values)
        layer = KimiKDAProjectionRuntime.from_tensor_catalog(
            runtime, catalog, layer_index=1, hidden_size=8, num_heads=2,
            head_dim=4, conv_kernel_size=4,
        )
        with self.assertRaisesRegex(ValueError, "width 8"):
            layer.forward([[1.0, 2.0]])


if __name__ == "__main__":
    unittest.main()
