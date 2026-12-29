#!/usr/bin/env python3
"""Create a deterministic family-wide ranged sample plan from NeuroCore's atlas.

Every native tensor contributes one deterministic row/vector. MXFP4 routed experts
contribute four rows from eight evenly spaced experts per MoE layer and W1/W2/W3.
This plan contains metadata and byte ranges only; no weight bytes are fetched.
"""
from __future__ import annotations
import argparse, gzip, hashlib, json, math, re
from collections import Counter
from pathlib import Path
from typing import Any

MODEL_ID="moonshotai/Kimi-K3.1-Pro"
REVISION="c51ef0766d2cef8b78c972f97710245f9866c939"
INDEX_SHA256="6500b553254ae3955e19bbf93d8cf3eee17101df4430493b33ce44d8ea1e2925"
EXPECTED_TENSORS=497340
EXPECTED_NATIVE=2748
MOE_LAYERS=tuple(range(1,93))
DTYPE_BYTES={"BF16":2,"F32":4}
EXPERT_RE=re.compile(r"\.experts\.(\d+)\.(w[123])\.weight_packed$")

def canonical_bytes(x:Any)->bytes:
    return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False).encode()

def stable_row_index(key:str,rows:int)->int:
    if rows<1: raise ValueError("tensor row count must be positive")
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8],"little")%rows

def evenly_spaced_experts(total:int=896,count:int=8)->set[int]:
    if count>=total:return set(range(total))
    if count==1:return {total//2}
    return {round(i*(total-1)/(count-1)) for i in range(count)}

def load_records(path:Path):
    with gzip.open(path,"rt",encoding="utf-8") as f:
        for line in f:
            if line.strip():yield json.loads(line)

def build_plan(map_path:Path,summary_path:Path,shards_path:Path,workers:int=20,
               moe_experts_per_layer:int=8,moe_sample_rows:int=4)->dict[str,Any]:
    summary=json.loads(summary_path.read_text())
    if summary.get("status")!="PASS_COMPLETE_OPERATION_AWARE_PARAMETER_MAP":raise ValueError("input atlas is not a verified complete map")
    for k,v in (("model_id",MODEL_ID),("revision",REVISION),("index_sha256",INDEX_SHA256)):
        if summary.get(k)!=v:raise ValueError(f"atlas {k} mismatch")
    if summary.get("tensor_count")!=EXPECTED_TENSORS:raise ValueError("atlas tensor count mismatch")
    if workers!=20:raise ValueError("sampling workflow is pinned to 20 workers")
    shards_raw=json.loads(shards_path.read_text())
    shards={x["source_shard"]:x for x in shards_raw}
    if len(shards)!=96:raise ValueError("expected 96 source shard headers")
    selected_experts=evenly_spaced_experts(896,moe_experts_per_layer)
    native_tasks=[];packed_candidates={};families=Counter();tensor_keys=set()
    for row in load_records(map_path):
        key=row["tensor_key"]
        if key in tensor_keys:raise ValueError(f"duplicate tensor key: {key}")
        tensor_keys.add(key);families[row["operation_family"]]+=1
        shard=shards.get(row["source_shard"])
        if not shard:raise ValueError(f"{key}: source shard absent")
        start,end=row["absolute_source_range"]
        if type(start)is not int or type(end)is not int or end<=start or end>shard["shard_size_bytes"]:
            raise ValueError(f"{key}: absolute source range outside shard")
        if row["storage_kind"]=="native":
            dtype=row["stored_dtype"]
            if dtype not in DTYPE_BYTES:raise ValueError(f"{key}: unsupported native dtype {dtype}")
            shape=row["stored_shape"]
            if not shape or any(type(x)is not int or x<1 for x in shape):raise ValueError(f"{key}: invalid shape")
            rows=math.prod(shape[:-1]) if len(shape)>1 else 1
            width=shape[-1] if len(shape)>1 else math.prod(shape)
            row_bytes=width*DTYPE_BYTES[dtype]
            if row_bytes*rows!=row["payload_bytes"]:raise ValueError(f"{key}: native row byte count mismatch")
            ri=stable_row_index(key,rows);rs=start+ri*row_bytes;re=rs+row_bytes-1
            native_tasks.append({"task_id":"N:"+key,"sample_kind":"native","tensor_key":key,
              "operation_family":row["operation_family"],"role":row["role"],"layer_index":row["layer_index"],
              "expert_index":row["expert_index"],"source_shard":row["source_shard"],
              "shard_size_bytes":shard["shard_size_bytes"],"stored_dtype":dtype,"stored_shape":shape,
              "selected_row_index":ri,"selected_rows":1 if len(shape)>1 else rows,"row_bytes":row_bytes,
              "range_start":rs,"range_end":re,"source_bytes":row_bytes,
              "decoded_values":width if len(shape)>1 else math.prod(shape),
              "tensor_payload_bytes":row["payload_bytes"],"tensor_id":row["gene_id"]})
        elif row["storage_kind"]=="mxfp4_packed":
            match=EXPERT_RE.search(key)
            if row["role"]!="routed_expert" or not match:continue
            expert=int(match.group(1));projection=match.group(2);layer=row["layer_index"]
            if layer not in MOE_LAYERS or expert not in selected_experts:continue
            packed_candidates[key]={"row":row,"shard":shard,"layer":layer,"expert":expert,
              "projection":projection,"scale_key":row["paired_tensor_key"]}
    if len(tensor_keys)!=EXPECTED_TENSORS:raise ValueError(f"map had {len(tensor_keys)} tensors, expected {EXPECTED_TENSORS}")
    if len(native_tasks)!=EXPECTED_NATIVE:raise ValueError(f"native task coverage {len(native_tasks)}, expected {EXPECTED_NATIVE}")
    scale_records={}
    for row in load_records(map_path):
        if row["storage_kind"]=="mxfp4_e8m0_scale" and row["paired_tensor_key"] in packed_candidates:
            scale_records[row["tensor_key"]]=row
    moe_tasks=[]
    for key,p in sorted(packed_candidates.items()):
        row,shard=p["row"],p["shard"];scale=scale_records.get(p["scale_key"])
        if not scale:raise ValueError(f"{key}: paired scale tensor missing")
        pshape=row["stored_shape"];sshape=scale["stored_shape"]
        rows=math.prod(pshape[:-1]);pwidth=pshape[-1];swidth=sshape[-1]
        if sshape!=pshape[:-1]+[pwidth*2//32] or pwidth*2%32:raise ValueError(f"{key}: packed/scale shape mismatch")
        nrows=min(moe_sample_rows,rows)
        row_start=(p["layer"]*17+p["expert"]*13+{"w1":3,"w2":7,"w3":11}[p["projection"]])%(rows-nrows+1)
        pstart=row["absolute_source_range"][0]+row_start*pwidth
        pend=pstart+nrows*pwidth-1
        sstart=scale["absolute_source_range"][0]+row_start*swidth
        send=sstart+nrows*swidth-1
        if pend>=shard["shard_size_bytes"] or send>=shards[scale["source_shard"]]["shard_size_bytes"]:
            raise ValueError(f"{key}: selected MXFP4 range exceeds shard")
        moe_tasks.append({"task_id":f"M:L{p['layer']:03d}-E{p['expert']:03d}-{p['projection']}",
          "sample_kind":"mxfp4","tensor_key":key,"scale_key":scale["tensor_key"],
          "operation_family":row["operation_family"],"role":row["role"],"layer_index":p["layer"],
          "expert_index":p["expert"],"projection":p["projection"],"packed_shard":row["source_shard"],
          "scale_shard":scale["source_shard"],"packed_shard_size_bytes":shard["shard_size_bytes"],
          "scale_shard_size_bytes":shards[scale["source_shard"]]["shard_size_bytes"],
          "packed_shape":pshape,"scale_shape":sshape,"row_start":row_start,"rows":nrows,
          "packed_row_bytes":pwidth,"scale_row_bytes":swidth,"packed_range_start":pstart,
          "packed_range_end":pend,"scale_range_start":sstart,"scale_range_end":send,
          "source_bytes":nrows*(pwidth+swidth),"decoded_values":nrows*pwidth*2,"tensor_id":row["gene_id"]})
    tasks=native_tasks+moe_tasks
    if len(moe_tasks)!=92*moe_experts_per_layer*3:raise ValueError(f"MXFP4 selected task coverage mismatch: {len(moe_tasks)}")
    assignments=[{"worker_id":i,"task_ids":[],"estimated_cost":0,"task_count":0,"sample_source_bytes":0} for i in range(workers)]
    for task in sorted(tasks,key=lambda t:(-(t["source_bytes"]+32768*(2 if t["sample_kind"]=="mxfp4" else 1)),t["task_id"])):
        cost=task["source_bytes"]+32768*(2 if task["sample_kind"]=="mxfp4" else 1)
        target=min(assignments,key=lambda a:(a["estimated_cost"],a["worker_id"]))
        target["task_ids"].append(task["task_id"]);target["estimated_cost"]+=cost
        target["task_count"]+=1;target["sample_source_bytes"]+=task["source_bytes"]
    for a in assignments:a["task_ids"].sort()
    plan={"schema":"neurocore.kimi.family_wide_weight_sample_plan.v1","status":"VERIFIED_RANGE_SAMPLE_PLAN_ONLY",
      "model_id":MODEL_ID,"revision":REVISION,"index_sha256":INDEX_SHA256,"atlas_tensor_count":len(tensor_keys),
      "source_shard_count":len(shards),"worker_count":workers,"task_count":len(tasks),
      "native_tensor_task_count":len(native_tasks),"mxfp4_expert_task_count":len(moe_tasks),
      "mxfp4_experts_per_layer":moe_experts_per_layer,"mxfp4_rows_per_expert_projection":moe_sample_rows,
      "atlas_family_tensor_counts":dict(sorted(families.items())),
      "native_dtype_counts":dict(sorted(Counter(t["stored_dtype"] for t in native_tasks).items())),
      "sample_storage_bytes":sum(t["source_bytes"] for t in tasks),
      "sample_decoded_fp32_bytes":sum(t["decoded_values"]*4 for t in tasks),
      "family_task_counts":dict(sorted(Counter(t["operation_family"] for t in tasks).items())),
      "native_family_tensor_counts":dict(sorted(Counter(t["operation_family"] for t in native_tasks).items())),
      "worker_assignments":assignments,"tasks":sorted(tasks,key=lambda t:t["task_id"]),
      "scope":{"all_native_tensors_sampled":True,"all_routed_experts_sampled":False,
       "routed_experts_sampled_evenly_per_layer_and_projection":True,"complete_source_shards_downloaded":False,
       "weight_training_or_recompression_performed":False}}
    plan["plan_sha256"]=hashlib.sha256(canonical_bytes(plan)).hexdigest()
    return plan

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--map",type=Path,required=True)
    p.add_argument("--summary",type=Path,required=True);p.add_argument("--shards-json",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True);p.add_argument("--workers",type=int,default=20)
    p.add_argument("--moe-experts-per-layer",type=int,default=8);p.add_argument("--moe-sample-rows",type=int,default=4)
    a=p.parse_args();plan=build_plan(a.map,a.summary,a.shards_json,a.workers,a.moe_experts_per_layer,a.moe_sample_rows)
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_bytes(canonical_bytes(plan)+b"\n")
    print(json.dumps({k:v for k,v in plan.items() if k not in ("tasks","worker_assignments")},indent=2,sort_keys=True))
if __name__=="__main__":main()
