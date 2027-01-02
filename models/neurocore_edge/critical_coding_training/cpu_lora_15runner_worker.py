"""One isolated real-data CPU LoRA worker for the 15-source Dhīr-2B run."""
from __future__ import annotations
import argparse, hashlib, json, math, random, time, gc
from pathlib import Path
import sys
from typing import Any

# This script lives one directory below lora_checkpoint.py.
_NEUROCORE_DIR = Path(__file__).resolve().parents[1]
if str(_NEUROCORE_DIR) not in sys.path:
    sys.path.insert(0, str(_NEUROCORE_DIR))
import torch
from safetensors.torch import save_file
from cpu_lora_pilot import (
    MODEL_REVISION, LoRALinear, attach_lora, load_jsonl, encode_sft_row,
    prepare_prefix_cache, cached_completion_loss, evaluate_cached,
)
from dhir2b_neurocore import DEFAULT_MODEL_ID, Dhir2BNeuroCore, find_decoder_layers
from lora_checkpoint import save_lora_training_checkpoint, load_lora_training_checkpoint, sha256_file

def adapter_state(backbone):
    return {
        name: p.detach().cpu().contiguous().clone()
        for name,p in backbone.named_parameters()
        if name.endswith(".lora_A") or name.endswith(".lora_B")
    }

def validate_shard(data_dir: Path, worker_id: int):
    manifest=json.loads((data_dir/"manifest.json").read_text(encoding="utf-8"))
    if manifest.get("worker_id") != worker_id or manifest.get("worker_count") != 15:
        raise ValueError("worker identity/count mismatch in shard manifest")
    if manifest.get("training_ready") is not True:
        raise PermissionError("data shard is not marked training_ready")
    permissions=manifest.get("permissions",{})
    if permissions.get("internal_research_training_only") is not True:
        raise PermissionError("internal research training is not authorized in shard manifest")
    if permissions.get("commercial_training_allowed") is not False:
        raise PermissionError("commercial training must remain disabled")
    if permissions.get("public_redistribution_allowed") is not False:
        raise PermissionError("raw data redistribution must remain disabled")
    if permissions.get("production_merge_allowed") is not False:
        raise PermissionError("production merge must remain disabled during research run")
    if permissions.get("base_model_weights_mutable") is not False:
        raise PermissionError("base model must remain frozen")
    train_path=data_dir/"train.jsonl"; val_path=data_dir/"validation.jsonl"
    if sha256_file(train_path)!=manifest.get("train_sha256"):
        raise ValueError("training shard SHA-256 mismatch")
    if sha256_file(val_path)!=manifest.get("validation_sha256"):
        raise ValueError("validation shard SHA-256 mismatch")
    train=load_jsonl(train_path); validation=load_jsonl(val_path)
    if len(train)!=manifest.get("train_rows") or len(validation)!=manifest.get("validation_rows"):
        raise ValueError("shard row count mismatch")
    return manifest,train,validation

def evaluate_rows(backbone, tokenizer, rows, prefix_layers):
    prepared=[]
    for row in rows:
        cached=prepare_prefix_cache(backbone,encode_sft_row(tokenizer,row),prefix_layers=prefix_layers)
        prepared.append(cached)
    return evaluate_cached(backbone,prepared,prefix_layers=prefix_layers)

def run(args):
    torch.set_num_threads(args.threads)
    random.seed(args.seed); torch.manual_seed(args.seed)
    data_dir=Path(args.data_dir); output=Path(args.output_dir); checkpoint_root=Path(args.checkpoint_dir)
    output.mkdir(parents=True,exist_ok=True); checkpoint_root.mkdir(parents=True,exist_ok=True)
    manifest,train_rows,val_rows=validate_shard(data_dir,args.worker_id)
    model,tokenizer,loading=Dhir2BNeuroCore.import_pretrained(
        model_id=DEFAULT_MODEL_ID,revision=MODEL_REVISION,dtype=torch.bfloat16
    )
    if any(loading.get(k) for k in ("missing_keys","unexpected_keys","mismatched_keys","error_msgs")):
        raise RuntimeError("pinned Dhīr-2B loading audit failed")
    backbone=model.backbone
    backbone.config.use_cache=False
    torch.manual_seed(args.seed)
    targets=attach_lora(backbone,rank=2,last_layers=2)
    # Identical LoRA-A initialization on every worker. Freeze A so averaging B
    # is mathematically equivalent to averaging the effective low-rank updates.
    for module in backbone.modules():
        if isinstance(module,LoRALinear):
            module.lora_A.requires_grad_(False)
    initial_adapter_hash=None
    if args.init_adapter:
        init_path=Path(args.init_adapter)
        initial_adapter_hash=sha256_file(init_path)
        from safetensors.torch import load_file
        initial=load_file(str(init_path),device="cpu")
        current=dict(backbone.named_parameters())
        expected={k for k in current if k.endswith(".lora_A") or k.endswith(".lora_B")}
        if set(initial)!=expected:
            raise ValueError("initial aggregate adapter tensor keys do not match Dhir LoRA layout")
        for name,value in initial.items():
            if current[name].shape!=value.shape or not torch.isfinite(value).all():
                raise ValueError("invalid initial aggregate adapter tensor: "+name)
            current[name].data.copy_(value.to(dtype=current[name].dtype))
    trainable=[p for p in backbone.parameters() if p.requires_grad]
    if not trainable or any(p.dtype!=torch.float32 for p in trainable):
        raise RuntimeError("LoRA trainable parameter audit failed")
    if any(p.requires_grad for p in backbone.parameters() if ".base." in getattr(p,"_debug_name","")):
        raise RuntimeError("base weights unexpectedly trainable")
    optimizer=torch.optim.AdamW(trainable,lr=args.learning_rate,weight_decay=0.0)
    decoder_layers=find_decoder_layers(backbone); prefix_layers=len(decoder_layers)-2
    metadata_identity={
        "base_model_id":DEFAULT_MODEL_ID,
        "base_model_revision":MODEL_REVISION,
        "data_train_sha256":manifest["train_sha256"],
        "data_validation_sha256":manifest["validation_sha256"],
        "worker_id":args.worker_id,
        "adapter_init_seed":args.seed,
        "lora_rank":2,
        "loss_token_budget":args.max_loss_tokens,
        "learning_rate":args.learning_rate,
        "initial_adapter_sha256":initial_adapter_hash,
    }
    global_step=0; epoch=0; next_row_index=0; cumulative_elapsed=0.0
    latest=checkpoint_root/"latest.json"
    if latest.is_file():
        restored=load_lora_training_checkpoint(checkpoint_root,expected_metadata=metadata_identity)
        current=dict(backbone.named_parameters())
        for name,value in restored["adapter_state"].items():
            if name not in current: raise ValueError("checkpoint adapter key mismatch: "+name)
            current[name].data.copy_(value.to(dtype=current[name].dtype))
        optimizer.load_state_dict(restored["optimizer_state"])
        saved=restored["metadata"]
        global_step=int(saved["global_step"]); epoch=int(saved.get("epoch",0))
        next_row_index=int(saved.get("next_row_index",0))
        cumulative_elapsed=float(saved.get("cumulative_elapsed_seconds",0.0))
    backbone.eval()
    baseline=evaluate_rows(backbone,tokenizer,val_rows[:min(2,len(val_rows))],prefix_layers)
    order=list(range(len(train_rows)))
    random.Random(args.seed+epoch).shuffle(order)
    if cumulative_elapsed>=args.duration_seconds:
        raise RuntimeError("cumulative training target already reached; refusing extra optimizer steps")
    started=time.perf_counter(); last_checkpoint=started; losses=[]; step_seconds=[]
    remaining_seconds=args.duration_seconds-cumulative_elapsed
    deadline=started+remaining_seconds
    while time.perf_counter()<deadline:
        if next_row_index>=len(order):
            epoch+=1; next_row_index=0
            order=list(range(len(train_rows)))
            random.Random(args.seed+epoch).shuffle(order)
        row=train_rows[order[next_row_index]]
        batch=encode_sft_row(tokenizer,row)
        seq_len=int(batch["input_ids"].shape[-1])
        if seq_len>args.max_sequence_tokens:
            start=seq_len-args.max_sequence_tokens
            for key in ("input_ids","attention_mask","labels"):
                batch[key]=batch[key][:,start:]
        if not bool(batch["labels"][:,1:].ne(-100).any()):
            raise ValueError("sequence truncation removed all supervised answer tokens: "+row["id"])
        cached=prepare_prefix_cache(backbone,batch,prefix_layers=prefix_layers)
        optimizer.zero_grad(set_to_none=True)
        step_start=time.perf_counter()
        loss=cached_completion_loss(backbone,cached,prefix_layers=prefix_layers,
                                    max_supervised_tokens=args.max_loss_tokens)
        if not torch.isfinite(loss): raise RuntimeError("non-finite training loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable,max_norm=1.0)
        optimizer.step()
        duration=time.perf_counter()-step_start
        step_seconds.append(duration); losses.append(float(loss.detach().float().item()))
        global_step+=1; next_row_index+=1
        del cached,batch,loss
        if global_step%10==0: gc.collect()
        if time.perf_counter()-last_checkpoint>=args.checkpoint_every_seconds:
            meta={**metadata_identity,"global_step":global_step,"epoch":epoch,
                  "next_row_index":next_row_index,"training_elapsed_seconds":round(time.perf_counter()-started,3),
                  "cumulative_elapsed_seconds":round(cumulative_elapsed+time.perf_counter()-started,3)}
            save_lora_training_checkpoint(checkpoint_root,adapter_state=adapter_state(backbone),
                                          optimizer_state=optimizer.state_dict(),metadata=meta)
            last_checkpoint=time.perf_counter()
    elapsed=time.perf_counter()-started
    final_meta={**metadata_identity,"global_step":global_step,"epoch":epoch,
                "next_row_index":next_row_index,"training_elapsed_seconds":round(elapsed,3),
                "cumulative_elapsed_seconds":round(cumulative_elapsed+elapsed,3)}
    checkpoint_path=save_lora_training_checkpoint(checkpoint_root,adapter_state=adapter_state(backbone),
                                                  optimizer_state=optimizer.state_dict(),metadata=final_meta)
    final_loss=evaluate_rows(backbone,tokenizer,val_rows[:min(2,len(val_rows))],prefix_layers)
    final_state=adapter_state(backbone)
    adapter_path=output/"adapter.safetensors"
    save_file(final_state,str(adapter_path))
    report={
        "status":"COMPLETED_15RUNNER_REAL_DATA_CPU_LORA_WORKER",
        "worker_id":args.worker_id,"worker_count":15,
        "source_dataset":manifest["source_dataset"],
        "source_license":manifest["source_dataset_license"],
        "license_evidence":manifest["license_evidence"],
        "attribution":manifest["attribution"],
        "base_model_id":DEFAULT_MODEL_ID,"base_model_revision":MODEL_REVISION,
        "adapter_init_seed":args.seed,"lora_rank":2,"target_layers":targets,
        "train_rows_available":len(train_rows),"validation_rows_available":len(val_rows),
        "optimizer_steps":global_step,"epochs_completed":epoch,
        "training_elapsed_seconds":round(elapsed,3),
        "cumulative_elapsed_seconds":round(cumulative_elapsed+elapsed,3),
        "remaining_target_seconds":max(0,round(args.duration_seconds-cumulative_elapsed-elapsed,3)),
        "max_sequence_tokens":args.max_sequence_tokens,
        "mean_optimizer_step_seconds":round(sum(step_seconds)/max(1,len(step_seconds)),3),
        "training_loss_mean":round(sum(losses)/max(1,len(losses)),6),
        "initial_validation_loss_subset":round(baseline,6),
        "final_validation_loss_subset":round(final_loss,6),
        "validation_loss_delta_subset":round(final_loss-baseline,6),
        "train_sha256":manifest["train_sha256"],
        "validation_sha256":manifest["validation_sha256"],
        "checkpoint_directory":checkpoint_path.name,
        "checkpoint_latest_sha256":sha256_file(checkpoint_root/"latest.json"),
        "adapter_sha256":sha256_file(adapter_path),
        "base_weights_trainable":False,"base_weights_merged":False,
        "commercial_training_allowed":False,"public_redistribution_allowed":False,
        "production_merge_approved":False,
        "interpretation":"One 10-minute real-data worker round only; validation uses two examples and is not a quality claim.",
    }
    (output/"runner_report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    return report

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--worker-id",type=int,required=True)
    p.add_argument("--data-dir",required=True)
    p.add_argument("--output-dir",required=True)
    p.add_argument("--checkpoint-dir",required=True)
    p.add_argument("--duration-seconds",type=int,default=600)
    p.add_argument("--checkpoint-every-seconds",type=int,default=300)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--learning-rate",type=float,default=0.0002)
    p.add_argument("--seed",type=int,default=20270102)
    p.add_argument("--max-loss-tokens",type=int,default=64)
    p.add_argument("--init-adapter",default=None)
    p.add_argument("--max-sequence-tokens",type=int,default=1024)
    args=p.parse_args()
    if not 60<=args.duration_seconds<=14400: raise ValueError("duration must be 60..14400 seconds")
    if not 60<=args.checkpoint_every_seconds<=args.duration_seconds: raise ValueError("checkpoint interval invalid")
    if not 1<=args.threads<=4: raise ValueError("threads must be 1..4")
    if not 256<=args.max_sequence_tokens<=4096: raise ValueError("max_sequence_tokens must be 256..4096")
    result=run(args)
    print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=="__main__": main()

# Workflow-trigger revision: worker logic unchanged; checkout expression fix is in the workflow.