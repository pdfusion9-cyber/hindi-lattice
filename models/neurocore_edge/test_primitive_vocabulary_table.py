import tempfile,unittest
from pathlib import Path
import torch
from primitive_vocabulary_table import PrimitiveVocabularyTable
class TinyTokenizer:
 def __init__(self): self.vocab={"<unk>":0,"क":1,"्":2,"ष":3,"क्ष":4,"१२":5,"+":6,"३":7," ":8}
 def __len__(self): return len(self.vocab)
 def get_vocab(self): return dict(self.vocab)
 def __call__(self,text,**kw): return {"input_ids":[self.vocab.get(c,0) for c in text] or [0]}
class PrimitiveVocabularyTableTests(unittest.TestCase):
 def build(self,root):
  t=TinyTokenizer(); e=torch.nn.Embedding(len(t),8); e.weight.requires_grad_(False); report=PrimitiveVocabularyTable.build(e,t,root,model_id="test/neurocore",model_revision="a"*40,chunk_size=3,threads=1); table=PrimitiveVocabularyTable(root,model_id="test/neurocore",model_revision="a"*40,tokenizer=t); return t,e,table,report
 def test_vocab_and_numeric_table_are_written(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp)/"table"; t,e,table,r=self.build(root); self.assertEqual(r["token_primitive_count"],len(t)); self.assertEqual(r["numeric_primitive_pair_count"],100); self.assertTrue((root/"numeric_primitives.json").is_file()); self.assertIn("क्ष",table.token_records[4]["grapheme_like_clusters"])
 def test_text_analysis_reuses_arithmetic_table(self):
  with tempfile.TemporaryDirectory() as tmp:
   t,e,table,r=self.build(Path(tmp)/"table"); out=table.analyze_text("१२ + ३",t); self.assertEqual(out["primitive_arithmetic_operations"][0]["result"],"15"); self.assertEqual(out["grapheme_like_clusters"],["१","२"," ","+"," ","३"])
 def test_trainable_embeddings_live_autograd(self):
  with tempfile.TemporaryDirectory() as tmp:
   t,e,table,r=self.build(Path(tmp)/"table"); e.weight.requires_grad_(True); table.compose_embedding([1,4,5],e).sum().backward(); self.assertIsNotNone(e.weight.grad); self.assertFalse(table.stats()["weights_modified"])
if __name__=="__main__": unittest.main(verbosity=2)
