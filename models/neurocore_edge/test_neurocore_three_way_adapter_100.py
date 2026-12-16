import unittest
import torch
import torch.nn as nn
from neurocore_base_vs_neurocore_100 import BENCHMARK_CASES
from neurocore_three_way_adapter_100 import build_three_way_review, copy_adapter_tensors

class ThreeWayAdapterBenchmarkTests(unittest.TestCase):
    def test_exactly_100_unique_bilingual_cases(self):
        self.assertEqual(len(BENCHMARK_CASES),100)
        self.assertEqual(len({r["id"] for r in BENCHMARK_CASES}),100)
        self.assertEqual(sum(r["language_tag"]=="hi" for r in BENCHMARK_CASES),50)
        self.assertEqual(sum(r["language_tag"]=="en" for r in BENCHMARK_CASES),50)

    def test_strict_adapter_copy(self):
        class Toy(nn.Module):
            def __init__(self):
                super().__init__()
                self.layer=nn.Module()
                self.layer.lora_A=nn.Parameter(torch.zeros(2,8,dtype=torch.float32))
                self.layer.lora_B=nn.Parameter(torch.zeros(4,2,dtype=torch.float32))
        model=Toy()
        state={"layer.lora_A":torch.ones(2,8),"layer.lora_B":torch.full((4,2),2.0)}
        copy_adapter_tensors(model,state)
        self.assertTrue(torch.equal(model.layer.lora_A,state["layer.lora_A"]))
        self.assertTrue(torch.equal(model.layer.lora_B,state["layer.lora_B"]))

    def test_adapter_copy_rejects_wrong_keys(self):
        class Toy(nn.Module):
            def __init__(self):
                super().__init__()
                self.layer=nn.Module()
                self.layer.lora_A=nn.Parameter(torch.zeros(2,8,dtype=torch.float32))
        with self.assertRaisesRegex(ValueError,"keys mismatch"):
            copy_adapter_tensors(Toy(),{"wrong.lora_A":torch.zeros(2,8)})

    def test_adapter_copy_rejects_wrong_shape(self):
        class Toy(nn.Module):
            def __init__(self):
                super().__init__()
                self.layer=nn.Module()
                self.layer.lora_A=nn.Parameter(torch.zeros(2,8,dtype=torch.float32))
        with self.assertRaisesRegex(ValueError,"shape mismatch"):
            copy_adapter_tensors(Toy(),{"layer.lora_A":torch.zeros(2,7)})

    def test_review_template_leaves_scores_unassigned(self):
        report={"results":[{"id":"R100_01_HI","language_tag":"hi","category":"logic",
            "prompt":"प्रश्न","reference_points":"संदर्भ","rubric":["सत्यता","तर्क","पूर्णता"]}]}
        review=build_three_way_review(report)
        self.assertEqual(review["status"],"PENDING_INDEPENDENT_HUMAN_REVIEW")
        self.assertTrue(review["do_not_collapse_dimensions_into_one_intelligence_score"])
        self.assertIsNone(review["cases"][0]["reviewer_1"]["neurocore_with_adapter"]["reasoning_validity"])

if __name__=="__main__":
    unittest.main()
