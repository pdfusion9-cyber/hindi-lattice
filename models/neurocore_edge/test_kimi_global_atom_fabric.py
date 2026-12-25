import unittest

from kimi_global_atom_fabric import (
    BoundedWeightBuffer,
    build_tensor_catalog,
    classify_tensor_key,
    plan_forward_loads,
    plan_layer_loads,
)


class TestKimiGlobalAtomFabric(unittest.TestCase):
    def sample(self):
        config = {
            "model_type": "kimi_k31",
            "architectures": ["KimiK31ForConditionalGeneration"],
            "text_config": {
                "model_type": "kimi_linear",
                "num_hidden_layers": 93,
                "num_experts": 896,
                "num_experts_per_tok": 16,
                "vocab_size": 163840,
                "layer_types": ["kda", "mla"],
            },
        }
        index = {"weight_map": {
            "model.embed_tokens.weight": "s0.safetensors",
            "model.layers.0.router.weight": "s1.safetensors",
            "model.layers.0.self_attn.q_proj.weight": "s1.safetensors",
            "model.layers.0.experts.7.gate_proj.weight_packed": "s1.safetensors",
            "model.layers.0.experts.7.gate_proj.weight_scale": "s1.safetensors",
            "model.layers.0.experts.8.gate_proj.weight_packed": "s1.safetensors",
            "model.layers.0.experts.8.gate_proj.weight_scale": "s1.safetensors",
            "model.layers.0.shared_experts.0.gate_proj.weight": "s1.safetensors",
            "model.layers.1.mlp.down_proj.weight": "s2.safetensors",
        }}
        headers = {
            "s0.safetensors": ({
                "model.embed_tokens.weight": {
                    "dtype": "BF16", "shape": [2, 2], "data_offsets": [0, 8],
                },
            }, 8, 16),
            "s1.safetensors": ({
                "model.layers.0.router.weight": {
                    "dtype": "BF16", "shape": [2, 2], "data_offsets": [0, 8],
                },
                "model.layers.0.self_attn.q_proj.weight": {
                    "dtype": "BF16", "shape": [2, 2], "data_offsets": [8, 16],
                },
                "model.layers.0.experts.7.gate_proj.weight_packed": {
                    "dtype": "U8", "shape": [2, 2], "data_offsets": [16, 20],
                },
                "model.layers.0.experts.7.gate_proj.weight_scale": {
                    "dtype": "U8", "shape": [2, 1], "data_offsets": [20, 22],
                },
                "model.layers.0.experts.8.gate_proj.weight_packed": {
                    "dtype": "U8", "shape": [2, 2], "data_offsets": [22, 26],
                },
                "model.layers.0.experts.8.gate_proj.weight_scale": {
                    "dtype": "U8", "shape": [2, 1], "data_offsets": [26, 28],
                },
                "model.layers.0.shared_experts.0.gate_proj.weight": {
                    "dtype": "BF16", "shape": [2, 2], "data_offsets": [28, 36],
                },
            }, 8, 44),
            "s2.safetensors": ({
                "model.layers.1.mlp.down_proj.weight": {
                    "dtype": "BF16", "shape": [2, 2], "data_offsets": [0, 8],
                },
            }, 8, 16),
        }
        return config, index, headers

    def test_classifies_layer_expert_and_shared_expert(self):
        self.assertEqual(classify_tensor_key("model.layers.12.experts.77.w1")["layer"], 12)
        self.assertEqual(classify_tensor_key("model.layers.12.experts.77.w1")["expert"], 77)
        self.assertEqual(classify_tensor_key("model.layers.12.experts.77.w1")["role"], "routed_expert")
        self.assertEqual(classify_tensor_key("language_model.model.layers.12.block_sparse_moe.routed_expert_down_proj.weight")["role"], "routed_latent")
        self.assertEqual(classify_tensor_key("language_model.model.layers.12.input_layernorm.weight")["role"], "normalization")
        self.assertEqual(classify_tensor_key("mm_projector.proj.0.weight")["role"], "multimodal_projector")
        self.assertEqual(classify_tensor_key("model.layers.12.shared_experts.0.w1")["role"], "shared_expert")
        self.assertEqual(classify_tensor_key("language_model.model.layers.12.block_sparse_moe.shared_experts.down_proj.weight")["role"], "shared_expert")

    def test_map_keeps_every_tensor_and_validates_shard_headers(self):
        config, index, headers = self.sample()
        catalog = build_tensor_catalog(config, index, headers=headers)
        self.assertEqual(catalog["tensor_count"], len(index["weight_map"]))
        self.assertTrue(catalog["headers_validated"])
        self.assertEqual(catalog["shard_count"], 3)
        self.assertEqual(catalog["architecture"]["num_experts"], 896)
        self.assertEqual(catalog["tensors"]["model.layers.0.experts.7.gate_proj.weight_packed"]["dtype"], "U8")

    def test_layer_load_only_selected_routed_experts_but_keeps_other_roles(self):
        config, index, headers = self.sample()
        catalog = build_tensor_catalog(config, index, headers=headers)
        loaded = plan_layer_loads(catalog, 0, [7])
        self.assertIn("model.layers.0.experts.7.gate_proj.weight_packed", loaded)
        self.assertNotIn("model.layers.0.experts.8.gate_proj.weight_packed", loaded)
        self.assertIn("model.layers.0.router.weight", loaded)
        self.assertIn("model.layers.0.self_attn.q_proj.weight", loaded)
        self.assertIn("model.layers.0.shared_experts.0.gate_proj.weight", loaded)

    def test_forward_plan_keeps_global_embeddings_and_layer_routing(self):
        config, index, headers = self.sample()
        catalog = build_tensor_catalog(config, index, headers=headers)
        plan = plan_forward_loads(catalog, {0: [7], 1: []})
        self.assertIn("model.embed_tokens.weight", plan["global_tensor_keys"])
        self.assertEqual(plan["routing_source"], "actual_model_router_outputs")
        self.assertIn("model.layers.0.experts.7.gate_proj.weight_packed", plan["layers"]["0"])

    def test_bounded_lru_reuses_and_evicts_by_bytes(self):
        cache = BoundedWeightBuffer(5)
        self.assertEqual(cache.get("a", lambda: b"123"), b"123")
        self.assertEqual(cache.get("a", lambda: b"bad"), b"123")
        cache.get("b", lambda: b"456")
        self.assertEqual(cache.current_bytes, 3)
        cache.get("c", lambda: b"7890")
        self.assertEqual(cache.current_bytes, 4)
        self.assertEqual(cache.stats()["evictions"], 2)
        self.assertEqual(cache.stats()["hits"], 1)

    def test_rejects_header_index_inventory_mismatch(self):
        config, index, headers = self.sample()
        headers["s0.safetensors"][0]["not_in_index"] = {
            "dtype": "U8", "shape": [1], "data_offsets": [8, 9],
        }
        with self.assertRaises(ValueError):
            build_tensor_catalog(config, index, headers=headers)


if __name__ == "__main__":
    unittest.main()
