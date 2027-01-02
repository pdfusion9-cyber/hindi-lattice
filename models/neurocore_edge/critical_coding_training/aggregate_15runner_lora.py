"""Integrity-gated weighted aggregation for synchronized rank-2 LoRA workers."""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
from typing import Any
import torch
from safetensors.torch import load_file, save_file

EXPECTED_WORKERS=set(range(15))
MODEL_ID="zenteiq-ai/Dhir-2B"
MODEL_REVISION="7cbe444cd1e45e25197cfa0f683b2cb575858169"

def sha256_file(path: Path) -> str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""): h.update(chunk)
    return h.hexdigest()

def _find_unique(root: Path, filename: str) -> Path:
    matches=list(root.rglob(filename))
    if len(matches)!=1:
        raise ValueError(f"expected exactly one {filename} below {root}, found {len(matches)}")
    return matches[0]

def aggregate(root: Path, output_dir: Path) -> dict[str,Any]:
    root=Path(root); output_dir=Path(output_dir); output_dir.mkdir(parents=True,exist_ok=True)
    discovered={}
    for report_path in root.rglob("runner_report.json"):
        report=json.loads(report_path.read_text(encoding="utf-8"))
        worker_id=report.get("worker_id")
        if not isinstance(worker_id,int) or worker_id in discovered:
            raise ValueError(f"invalid or duplicate worker id in {report_path}")
        adapter_path=report_path.parent/"adapter.safetensors"
        if not adapter_path.is_file(): raise FileNotFoundError(adapter_path)
        # The uploaded artifact also contains a checkpoint manifest. Select the
        # unique data-shard manifest by its explicit worker_id, not by filename.
        candidates=[]
        for candidate in root.rglob("manifest.json"):
            try:
                item=json.loads(candidate.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if item.get("worker_id")==worker_id and item.get("worker_count")==15 and "source_dataset" in item:
                candidates.append((candidate,item))
        if len(candidates)!=1:
            raise ValueError(f"worker {worker_id} requires exactly one data-shard manifest; found {len(candidates)}")
        manifest_path,manifest=candidates[0]
        discovered[worker_id]=(report,adapter_path,manifest)
    if set(discovered)!=EXPECTED_WORKERS:
        raise ValueError(f"expected worker ids 0..14; found {sorted(discovered)}")
    train_hashes=set(); validation_hashes=set(); source_partitions=set()
    common_keys=None; common_a=None; common_shapes=None
    weighted_b={}; total_weight=0
    worker_summaries=[]
    for worker_id in range(15):
        report,adapter_path,manifest=discovered[worker_id]
        manifest_path_candidates=[]
        for candidate in root.rglob("manifest.json"):
            try:
                item=json.loads(candidate.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if item.get("worker_id")==worker_id and item.get("worker_count")==15 and "source_dataset" in item:
                manifest_path_candidates.append(candidate)
        if len(manifest_path_candidates)!=1:
            raise ValueError(f"worker {worker_id} requires exactly one data-shard manifest")
        shard_dir=manifest_path_candidates[0].parent
        train_path=shard_dir/"train.jsonl"
        validation_path=shard_dir/"validation.jsonl"
        if not train_path.is_file() or not validation_path.is_file():
            raise FileNotFoundError(f"worker {worker_id} shard files missing")
        if sha256_file(train_path)!=manifest.get("train_sha256"):
            raise ValueError(f"worker {worker_id} training shard file SHA-256 mismatch")
        if sha256_file(validation_path)!=manifest.get("validation_sha256"):
            raise ValueError(f"worker {worker_id} validation shard file SHA-256 mismatch")
        if sha256_file(adapter_path)!=report.get("adapter_sha256"):
            raise ValueError(f"worker {worker_id} adapter SHA-256 mismatch")
        checks={
            "base_model_id":MODEL_ID,"base_model_revision":MODEL_REVISION,
            "worker_id":worker_id,"worker_count":15,"adapter_init_seed":20270102,
            "lora_rank":2,"base_weights_trainable":False,"base_weights_merged":False,
            "commercial_training_allowed":False,"production_merge_approved":False,
        }
        for key,expected in checks.items():
            if report.get(key)!=expected: raise ValueError(f"worker {worker_id} report mismatch for {key}")
        if manifest.get("worker_id")!=worker_id or manifest.get("worker_count")!=15:
            raise ValueError(f"worker {worker_id} shard identity mismatch")
        if report.get("source_dataset")!=manifest.get("source_dataset"):
            raise ValueError(f"worker {worker_id} source dataset mismatch")
        if manifest.get("training_ready") is not True: raise ValueError(f"worker {worker_id} shard not ready")
        permissions=manifest.get("permissions",{})
        if permissions.get("internal_research_training_only") is not True:
            raise ValueError(f"worker {worker_id} is not marked internal-research-only")
        if permissions.get("commercial_training_allowed") is not False or permissions.get("public_redistribution_allowed") is not False or permissions.get("production_merge_allowed") is not False:
            raise ValueError(f"worker {worker_id} permission boundary mismatch")
        if report.get("train_sha256")!=manifest.get("train_sha256") or report.get("validation_sha256")!=manifest.get("validation_sha256"):
            raise ValueError(f"worker {worker_id} shard hash mismatch")
        train_hash=report["train_sha256"]; val_hash=report["validation_sha256"]
        partition=(manifest.get("source_dataset"),manifest.get("source_partition"))
        if train_hash in train_hashes or val_hash in validation_hashes or partition in source_partitions:
            raise ValueError("duplicate training/validation shard or partition assignment")
        train_hashes.add(train_hash); validation_hashes.add(val_hash); source_partitions.add(partition)
        steps=report.get("optimizer_steps")
        if not isinstance(steps,int) or steps<1: raise ValueError(f"worker {worker_id} has no optimizer steps")
        state=load_file(str(adapter_path),device="cpu")
        a_keys={k for k in state if k.endswith(".lora_A")}
        b_keys={k for k in state if k.endswith(".lora_B")}
        if not a_keys or a_keys!={k[:-1]+"A" for k in b_keys}:
            raise ValueError(f"worker {worker_id} adapter A/B key mismatch")
        if common_keys is None:
            common_keys=set(state); common_shapes={k:tuple(v.shape) for k,v in state.items()}
            common_a={k:state[k].clone() for k in a_keys}
            for k in b_keys: weighted_b[k]=torch.zeros_like(state[k],dtype=torch.float64)
        elif set(state)!=common_keys or {k:tuple(v.shape) for k,v in state.items()}!=common_shapes:
            raise ValueError(f"worker {worker_id} adapter tensor schema mismatch")
        for k in a_keys:
            if not torch.equal(state[k],common_a[k]):
                raise ValueError(f"worker {worker_id} has non-identical LoRA-A initialization: {k}")
        for k in b_keys: weighted_b[k].add_(state[k].to(torch.float64),alpha=float(steps))
        total_weight+=steps
        worker_summaries.append({
            "worker_id":worker_id,"source_dataset":manifest.get("source_dataset"),
            "source_partition":manifest.get("source_partition"),
            "train_rows":manifest.get("train_rows"),"validation_rows":manifest.get("validation_rows"),
            "optimizer_steps":steps,"train_sha256":train_hash,"validation_sha256":val_hash,
            "adapter_sha256":sha256_file(adapter_path),
        })
    if total_weight<=0: raise ValueError("invalid aggregation weight")
    aggregated={k:v.clone() for k,v in common_a.items()}
    for k,v in weighted_b.items(): aggregated[k]=(v/total_weight).to(torch.float32)
    out_adapter=output_dir/"aggregated_lora_adapter.safetensors"
    save_file({k:v.contiguous() for k,v in aggregated.items()},str(out_adapter))
    summary={
        "status":"15_WORKER_WEIGHTED_LORA_AGGREGATION_COMPLETE",
        "workers":15,"worker_ids":list(range(15)),
        "base_model_id":MODEL_ID,"base_model_revision":MODEL_REVISION,
        "aggregation":"optimizer-step-weighted average of LoRA-B only; shared identical frozen LoRA-A retained unchanged",
        "total_optimizer_steps":total_weight,
        "unique_train_shards":len(train_hashes),"unique_validation_shards":len(validation_hashes),
        "adapter_sha256":sha256_file(out_adapter),
        "base_weights_trainable":False,"base_weights_merged":False,
        "commercial_training_allowed":False,"production_merge_approved":False,
        "workers_detail":worker_summaries,
        "interpretation":"Research adapter aggregation only. Not evidence of benchmark improvement and not a production/base-model merge.",
    }
    (output_dir/"aggregation_report.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    return summary

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--input-dir",type=Path,required=True)
    p.add_argument("--output-dir",type=Path,required=True)
    args=p.parse_args()
    print(json.dumps(aggregate(args.input_dir,args.output_dir),ensure_ascii=False,indent=2))
if __name__=="__main__": main()
