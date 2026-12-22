import tempfile,types,unittest
from pathlib import Path
import torch
from primitive_arithmetic import ChatTokenizationCache,PrimitiveArithmeticTable,write_numeric_primitive_payload
from prompt_aware_inference import generate_prompt_aware
class TinyChat:
 chat_template="template-v1"
 def __init__(self): self.calls=0
 def get_vocab(self): return {"a":0,"b":1,"c":2,"d":3}
 def apply_chat_template(self,messages,tokenize=True,add_generation_prompt=False):
  self.calls+=1
  return [1,2] if len(messages)==1 else [1,2,3]
class PrimitivePipelineTests(unittest.TestCase):
 def test_cache_reuse_and_total_token_budget(self):
  c=ChatTokenizationCache(max_entries=8,max_cached_token_ids=5); t=TinyChat(); self.assertEqual(c.get_or_encode(t,"q","a",max_sequence_length=8),([1,2],[1,2,3])); c.get_or_encode(t,"q","a",max_sequence_length=8); self.assertEqual(t.calls,2); self.assertEqual(c.stats()["hits"],1); self.assertLessEqual(c.stats()["cached_token_ids"],5)
 def test_exact_result_reaches_prompt(self):
  tmp=tempfile.TemporaryDirectory(); write_numeric_primitive_payload(tmp.name); table=PrimitiveArithmeticTable(tmp.name)
  class Tok:
   eos_token_id=2; chat_template=None
   def __init__(self): self.last_prompt=""
   def encode_with_metadata(self,prompt,**kw): self.last_prompt=prompt; return {"encoding":{"input_ids":torch.tensor([[1,2]])},"control_metadata":{},"text_metadata":{},"chat_template_applied":False}
   def decode(self,ids,**kw): return "ok"
  class Backbone(torch.nn.Module):
   config=types.SimpleNamespace(max_position_embeddings=1024); weight=torch.nn.Parameter(torch.zeros(1),requires_grad=False)
   def generate(self,input_ids,max_new_tokens,do_sample=False,**kw): return torch.cat((input_ids,torch.tensor([[3]])),dim=1)
  class Core(torch.nn.Module):
   def __init__(self): super().__init__(); self.backbone=Backbone()
   def generate_base(self,**kw): return self.backbone.generate(**kw)
  tok=Tok(); result=generate_prompt_aware(Core(),tok,"१२३ + ४५६",primitive_arithmetic_table=table); ar=result["primitive_arithmetic"]; self.assertEqual(ar["operations"][0]["result"],"579"); self.assertIn("Exact result: 579",tok.last_prompt); self.assertTrue(ar["context_injected_into_model_prompt"]); self.assertFalse(ar["training_performed"]); tmp.cleanup()
if __name__=="__main__": unittest.main(verbosity=2)
