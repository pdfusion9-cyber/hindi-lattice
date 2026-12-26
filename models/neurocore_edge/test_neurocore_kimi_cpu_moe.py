import unittest
from neurocore_kimi_cpu_moe import (
    ExpertTensorKeys, KimiCpuMoERuntime, MoERuntimeError, topk_softmax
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

if __name__=="__main__":
    unittest.main()
