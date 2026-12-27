import unittest
from neurocore_kimi_cpu_moe import (
    ExpertTensorKeys, KimiCpuMoERuntime, MoERuntimeError, topk_softmax,
    KimiLocalLayerKeys, KimiLocalMoEBlock
)

class FakeRuntime:
    def __init__(self, matrices):
        self.matrices = matrices
    def tensor_shape(self, key):
        rows, cols, _ = self.matrices[key]
        return [rows, cols]
    def matvec(self, key, vector):
        rows, cols, data = self.matrices[key]
        if len(vector) != cols:
            raise ValueError("vector mismatch")
        return [sum(data[r][c] * vector[c] for c in range(cols)) for r in range(rows)]

def keys(prefix):
    return ExpertTensorKeys(prefix+".gate.weight_packed",prefix+".up.weight_packed",prefix+".down.weight_packed")

class MoETests(unittest.TestCase):
    def test_topk_stable_ties_and_normalized_weights(self):
        ids, weights = topk_softmax([2.0,2.0,1.0],2)
        self.assertEqual(ids,[0,1])
        self.assertAlmostEqual(sum(weights),1.0)
        self.assertAlmostEqual(weights[0],0.5)
        self.assertAlmostEqual(weights[1],0.5)

    def test_topk_rejects_invalid_logits_and_k(self):
        for logits,k in [([],1),([1.0],0),([float("nan")],1),([True],1)]:
            with self.assertRaises(MoERuntimeError):
                topk_softmax(logits,k)

    def test_one_expert_gated_mlp_and_route(self):
        # x=[1,2], gate/up each produce two hidden features; down returns one.
        m={
          "e0.gate.weight_packed":(2,2,[[1,0],[0,1]]),
          "e0.up.weight_packed":(2,2,[[1,0],[0,1]]),
          "e0.down.weight_packed":(1,2,[[1,1]]),
          "e1.gate.weight_packed":(2,2,[[2,0],[0,2]]),
          "e1.up.weight_packed":(2,2,[[1,0],[0,1]]),
          "e1.down.weight_packed":(1,2,[[1,1]]),
        }
        runtime=KimiCpuMoERuntime(FakeRuntime(m),{0:keys("e0"),1:keys("e1")},top_k=1)
        result=runtime.forward([1.0,2.0],[5.0,1.0])
        self.assertEqual(result["status"],"PASS_CPU_ROUTED_EXPERT_MLP")
        self.assertEqual(result["routing"]["expert_ids"],[0])
        self.assertAlmostEqual(result["routing"]["weights"][0],1.0)
        self.assertEqual(len(result["output"]),1)
        self.assertTrue(result["safety"]["router_logits_supplied_by_caller"])
        self.assertFalse(result["safety"]["full_transformer_generation"])

    def test_real_catalog_w1_w3_w2_binding(self):
        catalog={"tensors":{}}
        for expert in [0,2]:
            for proj in ["w1","w2","w3"]:
                key=f"model.layers.4.experts.{expert}.{proj}.weight_packed"
                catalog["tensors"][key]={
                    "layer":4,"expert":expert,"role":"routed_expert",
                    "storage_kind":"mxfp4_packed"
                }
        runtime=KimiCpuMoERuntime.from_tensor_catalog(
            FakeRuntime({}),catalog,layer_index=4,expert_ids=[0,2],top_k=2
        )
        self.assertEqual(runtime.projection_layout,"w1_w3_w2")
        self.assertEqual(runtime.expert_tensors[0].gate,
                         "model.layers.4.experts.0.w1.weight_packed")
        self.assertEqual(runtime.expert_tensors[0].up,
                         "model.layers.4.experts.0.w3.weight_packed")
        self.assertEqual(runtime.expert_tensors[0].down,
                         "model.layers.4.experts.0.w2.weight_packed")

    def test_missing_real_projection_is_rejected(self):
        catalog={"tensors":{
            "model.layers.4.experts.0.w1.weight_packed":{
                "layer":4,"expert":0,"role":"routed_expert","storage_kind":"mxfp4_packed"
            },
            "model.layers.4.experts.0.w3.weight_packed":{
                "layer":4,"expert":0,"role":"routed_expert","storage_kind":"mxfp4_packed"
            },
        }}
        with self.assertRaisesRegex(MoERuntimeError,"expected W1/W3/W2 packed trio"):
            KimiCpuMoERuntime.from_tensor_catalog(
                FakeRuntime({}),catalog,layer_index=4,expert_ids=[0],top_k=1
            )

    def test_shape_mismatch_rejected(self):
        m={
          "e0.gate.weight_packed":(2,2,[[1,0],[0,1]]),
          "e0.up.weight_packed":(3,2,[[1,0],[0,1],[1,1]]),
          "e0.down.weight_packed":(1,2,[[1,1]]),
        }
        runtime=KimiCpuMoERuntime(FakeRuntime(m),{0:keys("e0")},top_k=1)
        with self.assertRaisesRegex(MoERuntimeError,"gate/up intermediate"):
            runtime.expert_forward(0,[1.0,2.0])

    def test_local_kimi_router_correction_bias_and_latent_moe_forward(self):
        class NativeFakeRuntime(FakeRuntime):
            def __init__(self, matrices, vectors):
                super().__init__(matrices)
                self.vectors = vectors
            def native_tensor_shape(self, key):
                if key in self.vectors:
                    return [len(self.vectors[key])]
                return self.tensor_shape(key)
            def native_vector(self, key):
                return self.vectors[key]
            def native_matvec(self, key, vector):
                if key == "router":
                    # The selected route is derived from local router weights,
                    # not passed by the test caller.
                    return [2.0, 1.0, -1.0]
                if key == "latent_down":
                    return [float(vector[0]), float(vector[1])]
                if key == "latent_up":
                    return [float(vector[0]), float(vector[1])]
                return self.matvec(key, vector)

        matrices={
          "e0.gate.weight_packed":(2,2,[[1,0],[0,1]]),
          "e0.up.weight_packed":(2,2,[[1,0],[0,1]]),
          "e0.down.weight_packed":(2,2,[[1,0],[0,1]]),
          "e1.gate.weight_packed":(2,2,[[2,0],[0,2]]),
          "e1.up.weight_packed":(2,2,[[1,0],[0,1]]),
          "e1.down.weight_packed":(2,2,[[1,0],[0,1]]),
          "e2.gate.weight_packed":(2,2,[[1,0],[0,1]]),
          "e2.up.weight_packed":(2,2,[[1,0],[0,1]]),
          "e2.down.weight_packed":(2,2,[[1,0],[0,1]]),
        }
        vectors={
          "bias":[0.0,3.0,0.0],
          "routed_norm":[1.0,1.0],
        }
        rt=NativeFakeRuntime(matrices,vectors)
        experts=KimiCpuMoERuntime(
            rt,{0:keys("e0"),1:keys("e1"),2:keys("e2")},top_k=2
        )
        rt.native_tensor_shape=lambda key: (
            [3,2] if key=="router" else
            [3] if key=="bias" else
            [2] if key=="routed_norm" else
            [2,2]
        )
        block=KimiLocalMoEBlock(
            rt,experts,
            KimiLocalLayerKeys("router","bias","latent_down","latent_up","routed_norm"),
            layer_index=1,num_experts=3,top_k=2,hidden_size=2,
            routed_hidden_size=2,moe_intermediate_size=2,
        )
        result=block.forward([1.0,2.0])
        self.assertEqual(result["status"],"PASS_KIMI_LOCAL_ROUTER_LATENT_MOE_CPU")
        self.assertEqual(result["routing"]["expert_ids"],[1,0])
        self.assertAlmostEqual(sum(result["routing"]["weights"]),1.0)
        self.assertTrue(result["safety"]["router_logits_computed_from_local_mapped_weights"])
        self.assertFalse(result["safety"]["full_transformer_generation"])

    def test_kimi_local_block_rejects_incomplete_expert_set(self):
        class TinyNativeRuntime(FakeRuntime):
            def native_tensor_shape(self,key): return [2,2]
            def native_vector(self,key): return [0.0,0.0]
            def native_matvec(self,key,vector): return [0.0,0.0]
        rt=TinyNativeRuntime({
          "e0.gate.weight_packed":(2,2,[[1,0],[0,1]]),
          "e0.up.weight_packed":(2,2,[[1,0],[0,1]]),
          "e0.down.weight_packed":(2,2,[[1,0],[0,1]]),
        })
        experts=KimiCpuMoERuntime(rt,{0:keys("e0")},top_k=1)
        with self.assertRaisesRegex(MoERuntimeError,"expected 2 mapped routed experts"):
            KimiLocalMoEBlock(
                rt,experts,KimiLocalLayerKeys("router","bias","latent_down","latent_up"),
                layer_index=1,num_experts=2,top_k=1,hidden_size=2,
                routed_hidden_size=2,moe_intermediate_size=2,
                latent_moe_use_norm=False,
            )

if __name__=="__main__":
    unittest.main()
