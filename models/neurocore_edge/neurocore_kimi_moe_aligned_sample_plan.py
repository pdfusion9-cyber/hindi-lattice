#!/usr/bin/env python3
"""Create a focused, coordinate-aligned real-Kimi routed-MoE slice plan.

This plan samples eight candidate experts in one layer, matching W1/W3 neuron
rows, candidate router rows, correction bias, and small latent down/up slices.
It is only a partial-layer experiment; it does not claim full MoE coverage.
"""
from __future__ import annotations
import argparse, hashlib, json, math
from collections import Counter
from pathlib import Path
from typing import Any

MODEL_ID = "moonshotai/Kimi-K3.1-Pro"
REVISION = "c51ef0766d2cef8b78c972f97710245f9866c939"
SCHEMA = "neurocore.kimi.family_wide_weight_sample_plan.v1"

def canonical_bytes(x: Any) -> bytes:
    return json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()

def sha(x: bytes) -> str:
    return hashlib.sha256(x).hexdigest()

def native_rows(source: dict, task_id: str, start_row: int, rows: int) -> dict:
    task = dict(source); shape = task["stored_shape"]; dtype = task["stored_dtype"]
    bpp = {"BF16": 2, "F32": 4}.get(dtype)
    if bpp is None or len(shape) < 2: raise ValueError(f"{task_id}: unsupported native matrix")
    total_rows, width = math.prod(shape[:-1]), shape[-1]
    row_bytes = width*bpp
    base = int(task["range_start"]) - int(task["selected_row_index"])*row_bytes
    if not 0 <= start_row < total_rows or rows < 1 or start_row+rows > total_rows: raise ValueError(f"{task_id}: row bounds invalid")
    task.update(task_id=task_id, selected_row_index=start_row, selected_rows=rows,
                range_start=base+start_row*row_bytes, range_end=base+(start_row+rows)*row_bytes-1,
                source_bytes=rows*row_bytes, decoded_values=rows*width)
    if task["range_end"] >= int(task["shard_size_bytes"]): raise ValueError(f"{task_id}: sample exceeds shard")
    return task

def align_w1_w3(w1: dict, w3: dict) -> tuple[dict,dict]:
    a,b=dict(w1),dict(w3)
    if a["packed_shape"]!=b["packed_shape"] or a["scale_shape"]!=b["scale_shape"]: raise ValueError("W1/W3 shape mismatch")
    rows=int(a["rows"]); total=int(a["packed_shape"][0]); layer=int(a["layer_index"]); expert=int(a["expert_index"])
    start=(layer*17+expert*13)%(total-rows+1)
    for t in (a,b):
        pb=int(t["packed_range_start"])-int(t["row_start"])*int(t["packed_row_bytes"])
        sb=int(t["scale_range_start"])-int(t["row_start"])*int(t["scale_row_bytes"])
        t["row_start"]=start
        t["packed_range_start"]=pb+start*int(t["packed_row_bytes"])
        t["packed_range_end"]=t["packed_range_start"]+rows*int(t["packed_row_bytes"])-1
        t["scale_range_start"]=sb+start*int(t["scale_row_bytes"])
        t["scale_range_end"]=t["scale_range_start"]+rows*int(t["scale_row_bytes"])-1
        if t["packed_range_end"]>=int(t["packed_shard_size_bytes"]) or t["scale_range_end"]>=int(t["scale_shard_size_bytes"]): raise ValueError("aligned MXFP4 range outside shard")
    return a,b

def build_plan(source_path: Path, output: Path, layer: int=1, workers: int=20) -> dict:
    src=json.loads(source_path.read_text()); check=dict(src); digest=check.pop("plan_sha256",None)
    if src.get("schema")!=SCHEMA or src.get("status")!="VERIFIED_RANGE_SAMPLE_PLAN_ONLY" or digest!=sha(canonical_bytes(check)): raise ValueError("source plan hash/status invalid")
    if src.get("model_id")!=MODEL_ID or src.get("revision")!=REVISION: raise ValueError("model/revision mismatch")
    if layer not in range(1,93) or workers!=20: raise ValueError("layer must be 1..92 and worker count 20")
    byid={t["task_id"]:t for t in src["tasks"]}; p=f"language_model.model.layers.{layer}.block_sparse_moe."
    ids={"router":"N:"+p+"gate.weight","bias":"N:"+p+"gate.e_score_correction_bias","down":"N:"+p+"routed_expert_down_proj.weight","norm":"N:"+p+"routed_expert_norm.weight","up":"N:"+p+"routed_expert_up_proj.weight"}
    if any(k not in byid for k in ids.values()): raise ValueError("required router/latent tensor task missing")
    experts=sorted({int(t["expert_index"]) for t in src["tasks"] if t.get("operation_family")=="moe.routed_expert" and t.get("layer_index")==layer})
    if len(experts)!=8: raise ValueError(f"expected 8 selected experts for layer {layer}; got {len(experts)}")
    tasks=[]; router=byid[ids["router"]]; rb=int(router["row_bytes"]); base=int(router["range_start"])-int(router["selected_row_index"])*rb
    for e in experts: tasks.append(native_rows(router,f"N:{p}gate.weight::expert_{e:03d}",e,1))
    tasks.append(dict(byid[ids["bias"]]))
    down=byid[ids["down"]]; up=byid[ids["up"]]
    tasks.append(native_rows(down,ids["down"],(layer*31)%(int(down["stored_shape"][0])-3),4))
    tasks.append(dict(byid[ids["norm"]]))
    tasks.append(native_rows(up,ids["up"],(layer*37)%(int(up["stored_shape"][0])-3),4))
    for e in experts:
        group={}
        for proj in ("w1","w2","w3"):
            tid=f"M:L{layer:03d}-E{e:03d}-{proj}"
            if tid not in byid: raise ValueError(f"missing {tid}")
            group[proj]=dict(byid[tid])
        group["w1"],group["w3"]=align_w1_w3(group["w1"],group["w3"])
        tasks.extend(group[x] for x in ("w1","w2","w3"))
    assignments=[{"worker_id":i,"task_ids":[],"estimated_cost":0,"task_count":0,"sample_source_bytes":0} for i in range(workers)]
    for t in sorted(tasks,key=lambda x:(-int(x["source_bytes"]),x["task_id"])):
        a=min(assignments,key=lambda x:(x["estimated_cost"],x["worker_id"])); cost=int(t["source_bytes"])
        a["task_ids"].append(t["task_id"]);a["estimated_cost"]+=cost;a["task_count"]+=1;a["sample_source_bytes"]+=cost
    for a in assignments:a["task_ids"].sort()
    plan={"schema":SCHEMA,"status":"VERIFIED_RANGE_SAMPLE_PLAN_ONLY","model_id":MODEL_ID,"revision":REVISION,"index_sha256":src["index_sha256"],"source_plan_sha256":digest,"worker_count":workers,"task_count":len(tasks),"native_tensor_task_count":sum(t["sample_kind"]=="native" for t in tasks),"mxfp4_expert_task_count":sum(t["sample_kind"]=="mxfp4" for t in tasks),"mxfp4_experts_per_layer":8,"mxfp4_rows_per_expert_projection":4,"layer_index":layer,"candidate_expert_ids":experts,"router_candidate_rows":8,"latent_projection_rows":4,"family_task_counts":dict(sorted(Counter(t["operation_family"] for t in tasks).items())),"sample_storage_bytes":sum(int(t["source_bytes"]) for t in tasks),"sample_decoded_fp32_bytes":sum(int(t["decoded_values"])*4 for t in tasks),"worker_assignments":assignments,"tasks":sorted(tasks,key=lambda t:t["task_id"]),"scope":{"full_model_weights_mapped":False,"full_layer_moe_mapped":False,"router_candidates_sampled":8,"all_896_experts_sampled":False,"w1_w3_rows_aligned_per_expert":True,"latent_down_up_full_matrices_sampled":False,"runtime_requires_source_checkpoint":False}}
    plan["plan_sha256"]=sha(canonical_bytes(plan));output.parent.mkdir(parents=True,exist_ok=True);output.write_bytes(canonical_bytes(plan)+b"\n");return plan

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--source-plan",type=Path,required=True);ap.add_argument("--output",type=Path,required=True);ap.add_argument("--layer",type=int,default=1);a=ap.parse_args()
    r=build_plan(a.source_plan,a.output,a.layer);print(json.dumps({k:v for k,v in r.items() if k not in ("tasks","worker_assignments")},indent=2))
if __name__=="__main__": raise SystemExit(main())
