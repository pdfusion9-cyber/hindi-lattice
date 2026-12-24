import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import torch
from kimi_base_teacher import KimiBaseTeacherSpec, KimiFrozenBaseTeacher

class TinyTokenizer:
    def __call__(self,text,return_tensors=None):
        return {"input_ids":torch.tensor([[1,2,3]])}
    def decode(self,ids,skip_special_tokens=True):
        return "teacher output"

class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.p=torch.nn.Parameter(torch.ones(1))
        self.config=type("Config",(),{"is_encoder_decoder":True})()
    def get_input_embeddings(self):
        return None
    def generate(self,**kwargs):
        return torch.tensor([[4,5]])

class KimiBaseTeacherTests(unittest.TestCase):
    def test_pinned_revision_required(self):
        with self.assertRaises(ValueError):
            KimiBaseTeacherSpec(revision="main")

    def test_teacher_freezes_all_parameters(self):
        model=TinyModel()
        teacher=KimiFrozenBaseTeacher(KimiBaseTeacherSpec(),model,TinyTokenizer())
        self.assertFalse(model.p.requires_grad)
        self.assertEqual(teacher.generate("hi"),"teacher output")

    def test_seq2seq_output_is_not_sliced_by_encoder_prompt_length(self):
        model=TinyModel()
        teacher=KimiFrozenBaseTeacher(KimiBaseTeacherSpec(),model,TinyTokenizer())
        self.assertEqual(teacher.generate("a prompt with many tokens"),"teacher output")

    def test_local_loader_requires_license_and_remote_code_review(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/"config.json").write_text(json.dumps({
                "model_type":"kimi_k31","text_config":{
                    "model_type":"kimi_linear","quantization_config":{"format":"mxfp4-pack-quantized"},
                    "num_hidden_layers":93,"num_experts":896
                }
            }))
            with self.assertRaises(PermissionError):
                KimiFrozenBaseTeacher.from_local_checkpoint(root)
            with self.assertRaises(PermissionError):
                KimiFrozenBaseTeacher.from_local_checkpoint(root,accept_upstream_license=True)

    def test_local_loader_rejects_wrong_model_config_before_importing_transformers(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/"config.json").write_text(json.dumps({
                "model_type":"kimi_k31","text_config":{
                    "model_type":"kimi_linear","quantization_config":{"format":"not-kimi"},
                    "num_hidden_layers":2,"num_experts":4
                }
            }))
            with self.assertRaisesRegex(ValueError,"expected Kimi MXFP4"):
                KimiFrozenBaseTeacher.from_local_checkpoint(
                    root,accept_upstream_license=True,allow_remote_code=True)

if __name__=="__main__":
    unittest.main()
