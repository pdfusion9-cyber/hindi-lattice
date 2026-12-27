from __future__ import annotations

import math
import unittest

from neurocore_kimi_kda_runtime import KimiKDAProjectionRuntime
from neurocore_kimi_kda_stream import KimiKDAStateRegistry


class FakeRuntime:
    def __init__(self, shapes, values):
        self.shapes = shapes
        self.values = values

    def native_tensor_shape(self, name):
        return self.shapes[name]

    def native_tensor_values(self, name):
        return self.values[name]

    def native_matmul(self, name, rows):
        width = self.shapes[name][0]
        result = []
        for token, row in enumerate(rows):
            base = math.fsum(float(x) for x in row) / max(1, len(row))
            key_offset = (sum(name.encode("utf-8")) % 13) * 0.001
            result.append([
                base * (1.0 + ((index % 5) - 2) * 0.07)
                + key_offset + ((index + token) % 7) * 0.002
                for index in range(width)
            ])
        return result


class KimiKDAStreamRegistryTests(unittest.TestCase):
    def build_layer(self, layer_index, heads=2, dim=4, hidden=8, kernel=4):
        projection = heads * dim
        root = f"language_model.model.layers.{layer_index}.self_attn."
        shapes_by_suffix = {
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
        records, shapes, values = {}, {}, {}
        for suffix, shape in shapes_by_suffix.items():
            key = root + suffix
            shapes[key] = shape
            records[key] = {
                "name": key, "layer": layer_index, "role": "attention",
                "storage_kind": "native", "dtype": dtypes[suffix],
                "shape": shape, "expert": None,
            }
            if len(shape) == 1:
                values[key] = [1.0] * shape[0] if suffix == "o_norm.weight" else [0.001] * shape[0]
            elif len(shape) == 3:
                values[key] = [0.05] * math.prod(shape)
        catalog = {"tensors": records}
        runtime = FakeRuntime(shapes, values)
        return KimiKDAProjectionRuntime.from_tensor_catalog(
            runtime, catalog, layer_index=layer_index,
            hidden_size=hidden, num_heads=heads, head_dim=dim,
            conv_kernel_size=kernel,
        )

    @staticmethod
    def max_abs_diff(left, right):
        return max(
            (abs(float(a) - float(b)) for a, b in zip(left, right)),
            default=0.0,
        )

    def flatten_state(self, state):
        values = []
        for matrix in state.recurrent.values:
            for row in matrix:
                values.extend(row)
        for cache in (state.q_conv, state.k_conv, state.v_conv):
            for row in cache:
                values.extend(row)
        return values

    def test_chunked_forward_matches_full_sequence_and_hands_off_state(self):
        layer = self.build_layer(1)
        hidden = [
            [((token * 11 + i * 7) % 37 - 18) / 19.0 for i in range(8)]
            for token in range(4)
        ]
        full = layer.forward(hidden)
        registry = KimiKDAStateRegistry()
        streamed_outputs = []
        for start in range(0, len(hidden), 2):
            result = registry.forward_chunk(layer, hidden[start:start + 2])
            streamed_outputs.extend(result["output"])
        self.assertTrue(registry.has_state(1))
        self.assertEqual(registry.layer_indices(), (1,))
        for full_row, stream_row in zip(full["output"], streamed_outputs):
            self.assertLess(self.max_abs_diff(full_row, stream_row), 1e-9)
        self.assertLess(
            self.max_abs_diff(
                self.flatten_state(full["state"]),
                self.flatten_state(registry.state_for(1)),
            ),
            1e-9,
        )

    def test_state_is_independent_per_kda_layer_and_reset_is_scoped(self):
        first = self.build_layer(1)
        second = self.build_layer(2)
        registry = KimiKDAStateRegistry()
        hidden_a = [[0.1] * 8]
        hidden_b = [[-0.2] * 8]
        registry.forward_chunk(first, hidden_a)
        registry.forward_chunk(second, hidden_b)
        self.assertEqual(registry.layer_indices(), (1, 2))
        self.assertIsNot(registry.state_for(1), registry.state_for(2))
        registry.reset(1)
        self.assertFalse(registry.has_state(1))
        self.assertTrue(registry.has_state(2))
        registry.reset()
        self.assertEqual(registry.layer_indices(), ())

    def test_invalid_runtime_and_layer_index_are_rejected(self):
        registry = KimiKDAStateRegistry()
        class BadRuntime:
            layer_index = -1
            def forward(self, hidden, state=None):
                return {}
        with self.assertRaisesRegex(ValueError, "layer_index"):
            registry.forward_chunk(BadRuntime(), [[1.0]])
        with self.assertRaisesRegex(ValueError, "integer"):
            registry.state_for("1")


if __name__ == "__main__":
    unittest.main()
