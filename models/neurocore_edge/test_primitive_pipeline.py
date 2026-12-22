import json,tempfile,types,unittest
from pathlib import Path
import torch
from primitive_arithmetic import ChatTokenizationCache,PrimitiveArithmeticTable,write_numeric_primitive_payload
from prompt_aware_inference import generate_prompt_aware

class TinyChat:
 chat_template="template-v1"
 def __init__(self):self.calls=0
 def get_vocab(self):return {"a":0,"b":1,"c":2,"d":3}
 def apply_chat_template(self,messages,tokenize=True,add_generation_prompt=False):
  self.calls+=1
  if len(messages)==1:return [1,2]
  return [1,2,3]

class PrimitivePipelineTests(unittest.TestCase):
 def test_chat_cache_reuses_token_ids_and_binds_template_vocab(self):
  c=ChatTokenizationCache();t=TinyChat()
  self.assertEqual(c.get_or_encode(t,"q","a",max_sequence_length=8),([1,2],[1,2,3]))
  c.get_or_encode(t,"q","a",max_sequence_length=8)
  self.assertEqual(t.calls,2);self.assertEqual(c.stats()["hits"],1)
 def test_prompt_aware_inference_returns_exact_integer_result(self):
  tmp=tempfile.TemporaryDirectory();write_numeric_primitive_payload(tmp.name);table=PrimitiveArithmeticTable(tmp.name)
  class Tok:
   eos_token_id=2;chat_template=None
   def encode_with_metadata(self,prompt,**kw):
    return {"encoding":{"input_ids":torch.tensor([[1,2]])},"control_metadata":{},"text_metadata":{},"chat_template_applied":False}
   def decode(self,ids,**kw):return "ok"
  class Backbone(torch.nn.Module):
   config=types.SimpleNamespace(max_position_embeddings=1024)
   weight=torch.nn.Parameter(torch.zeros(1),requires_grad=False)
   def generate(self,input_ids,max_new_tokens,do_sample=False,**kwargs):return torch.cat((input_ids,torch.tensor([[3]])),dim=1)
  class Core(torch.nn.Module):
   def __init__(self):super().__init__();self.backbone=Backbone()
   def generate_base(self,**kw):return self.backbone.generate(**kw)
  result=generate_prompt_aware(Core(),Tok(),"१२३ + ४५६",primitive_arithmetic_table=table)
  self.assertEqual(result["primitive_arithmetic"]["operations"][0]["result"],"579")
  self.assertFalse(result["primitive_arithmetic"]["training_performed"])
  tmp.cleanup()
if __name__=="__main__":unittest.main(verbosity=2)
