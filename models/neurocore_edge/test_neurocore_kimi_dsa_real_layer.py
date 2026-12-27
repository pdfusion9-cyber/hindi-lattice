from __future__ import annotations
import unittest

from neurocore_kimi_dsa_cpu import (
    ATTENTION_SHAPES,
    HIDDEN_SIZE,
    INDEX_HEAD_DIM,
    INDEX_HEADS,
    INDEX_TOPK,
    KV_LORA_RANK,
    KimiDSAAttentionRuntime,
    KimiDSAError,
    NON_KDA_LAYER_INDICES,
    Q_LORA_RANK,
    V_HEAD_DIM,
)

MODEL_ID = "moonshotai/Kimi-K3.1-Pro"
REVISION = "c51ef0766d2cef8b78c972f97710245f9866c939"


class FakeNativeRuntime:
    def native_vector(self, name):
        raise AssertionError("catalog contract test must not read payloads")


class KimiDSACatalogContractTests(unittest.TestCase):
    def catalog_for_layer(self, layer):
        prefix = f"language_model.model.layers.{layer}."
        shapes = {
            "input_layernorm.weight": ([HIDDEN_SIZE], "normalization"),
            "self_attn.q_a_proj.weight": ([Q_LORA_RANK, HIDDEN_SIZE], "attention"),
            "self_attn.q_b_proj.weight": (ATTENTION_SHAPES["self_attn.q_b_proj.weight"], "attention"),
            "self_attn.kv_a_proj_with_mqa.weight": (ATTENTION_SHAPES["self_attn.kv_a_proj_with_mqa.weight"], "attention"),
            "self_attn.kv_b_proj.weight": (ATTENTION_SHAPES["self_attn.kv_b_proj.weight"], "attention"),
            "self_attn.g_proj.weight": (ATTENTION_SHAPES["self_attn.g_proj.weight"], "attention"),
            "self_attn.o_proj.weight": (ATTENTION_SHAPES["self_attn.o_proj.weight"], "attention"),
            "self_attn.indexer.wq_b.weight": (ATTENTION_SHAPES["self_attn.indexer.wq_b.weight"], "attention"),
            "self_attn.indexer.wk.weight": (ATTENTION_SHAPES["self_attn.indexer.wk.weight"], "attention"),
            "self_attn.indexer.weights_proj.weight": (ATTENTION_SHAPES["self_attn.indexer.weights_proj.weight"], "attention"),
            "self_attn.q_a_layernorm.weight": ([Q_LORA_RANK], "attention"),
            "self_attn.kv_a_layernorm.weight": ([KV_LORA_RANK], "attention"),
            "self_attn.indexer.k_norm.weight": ([INDEX_HEAD_DIM], "attention"),
            "self_attn.indexer.k_norm.bias": ([INDEX_HEAD_DIM], "attention"),
        }
        tensors = {}
        for suffix, (shape, role) in shapes.items():
            name = prefix + suffix
            tensors[name] = {
                "name": name, "layer": layer, "shape": shape, "dtype": "BF16",
                "storage_kind": "native", "role": role, "expert": None,
            }
        return {"model_id": MODEL_ID, "revision": REVISION, "tensors": tensors}

    def test_pinned_non_kda_layer_creates_runtime_without_payload_reads(self):
        layer = NON_KDA_LAYER_INDICES[0]
        runtime = KimiDSAAttentionRuntime.from_tensor_catalog(
            FakeNativeRuntime(), self.catalog_for_layer(layer), layer_index=layer
        )
        self.assertEqual(runtime.layer_index, layer)
        self.assertEqual(runtime.index_topk, INDEX_TOPK)
        self.assertEqual(INDEX_HEADS, 32)
        self.assertEqual(V_HEAD_DIM, 128)

    def test_kda_layer_is_rejected(self):
        with self.assertRaisesRegex(KimiDSAError, "non-KDA"):
            KimiDSAAttentionRuntime.from_tensor_catalog(
                FakeNativeRuntime(), self.catalog_for_layer(0), layer_index=0
            )

    def test_wrong_dtype_fails_closed(self):
        layer = NON_KDA_LAYER_INDICES[0]
        catalog = self.catalog_for_layer(layer)
        key = f"language_model.model.layers.{layer}.self_attn.q_b_proj.weight"
        catalog["tensors"][key]["dtype"] = "F16"
        with self.assertRaisesRegex(KimiDSAError, "metadata"):
            KimiDSAAttentionRuntime.from_tensor_catalog(
                FakeNativeRuntime(), catalog, layer_index=layer
            )

    def test_wrong_norm_role_fails_closed(self):
        layer = NON_KDA_LAYER_INDICES[0]
        catalog = self.catalog_for_layer(layer)
        key = f"language_model.model.layers.{layer}.self_attn.q_a_layernorm.weight"
        catalog["tensors"][key]["role"] = "normalization"
        with self.assertRaisesRegex(KimiDSAError, "metadata"):
            KimiDSAAttentionRuntime.from_tensor_catalog(
                FakeNativeRuntime(), catalog, layer_index=layer
            )


if __name__ == "__main__":
    unittest.main()
