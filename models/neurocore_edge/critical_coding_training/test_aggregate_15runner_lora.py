import hashlib, json, tempfile, unittest
from pathlib import Path
import torch
from safetensors.torch import save_file
from aggregate_15runner_lora import aggregate, MODEL_ID, MODEL_REVISION

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

class AggregationTests(unittest.TestCase):
    def _build(self,root,worker_count=15,wrong_a=None,duplicate_hash=None):
        for wid in range(worker_count):
            folder=root/f"worker-{wid}"; folder.mkdir()
            train_path=folder/"train.jsonl"
            val_path=folder/"validation.jsonl"
            # Every synthetic worker must have unique shard contents. Identical
            # fixture rows were correctly rejected by the production duplicate
            # shard guard, masking the LoRA-A assertions in earlier tests.
            train_path.write_text(json.dumps({"prompt":f"task-{wid}","completion":f"answer-{wid}"})+"\n",encoding="utf-8")
            val_path.write_text(json.dumps({"prompt":f"heldout-{wid}","completion":f"validation-{wid}"})+"\n",encoding="utf-8")
            train_hash=digest(train_path)
            if duplicate_hash is not None and wid==1:
                # Simulate duplicate shard content; preserve a matching hash.
                train_path.write_bytes((root/"worker-0"/"train.jsonl").read_bytes())
                train_hash=digest(train_path)
            val_hash=digest(val_path)
            state_path=folder/"adapter.safetensors"
            a=torch.full((2,3),float(7 if wrong_a==wid else 1))
            b=torch.full((4,2),float(wid))
            save_file({"block.q.lora_A":a,"block.q.lora_B":b},str(state_path))
            source=f"dataset-{wid//3}"
            report={
                "worker_id":wid,"worker_count":15,"base_model_id":MODEL_ID,
                "base_model_revision":MODEL_REVISION,"adapter_init_seed":20270102,
                "lora_rank":2,"base_weights_trainable":False,"base_weights_merged":False,
                "commercial_training_allowed":False,"production_merge_approved":False,
                "source_dataset":source,"train_sha256":train_hash,"validation_sha256":val_hash,
                "adapter_sha256":digest(state_path),"optimizer_steps":wid+1,
            }
            manifest={
                "worker_id":wid,"worker_count":15,"training_ready":True,
                "source_dataset":source,"source_partition":wid%3,
                "train_sha256":train_hash,"validation_sha256":val_hash,
                "train_rows":100,"validation_rows":5,
                "permissions":{"internal_research_training_only":True,
                    "commercial_training_allowed":False,"public_redistribution_allowed":False,
                    "production_merge_allowed":False},
            }
            (folder/"runner_report.json").write_text(json.dumps(report))
            (folder/"manifest.json").write_text(json.dumps(manifest))
    def test_step_weighted_average_and_shared_A(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/"in"; out=Path(d)/"out"; root.mkdir()
            self._build(root)
            report=aggregate(root,out)
            from safetensors.torch import load_file
            got=load_file(str(out/"aggregated_lora_adapter.safetensors"))
            expected=sum((i+1)*i for i in range(15))/sum(range(1,16))
            self.assertAlmostEqual(float(got["block.q.lora_B"][0,0]),expected,places=5)
            self.assertTrue(torch.equal(got["block.q.lora_A"],torch.ones(2,3)))
            self.assertEqual(report["workers"],15)
    def test_rejects_missing_worker(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/"in";root.mkdir();self._build(root,worker_count=14)
            with self.assertRaisesRegex(ValueError,"worker ids"): aggregate(root,Path(d)/"out")
    def test_rejects_nonidentical_lora_a(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/"in";root.mkdir();self._build(root,wrong_a=8)
            with self.assertRaisesRegex(ValueError,"LoRA-A"): aggregate(root,Path(d)/"out")
    def test_rejects_duplicate_shards(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/"in";root.mkdir();self._build(root,duplicate_hash="train-0")
            with self.assertRaisesRegex(ValueError,"duplicate"): aggregate(root,Path(d)/"out")

if __name__=="__main__": unittest.main()
