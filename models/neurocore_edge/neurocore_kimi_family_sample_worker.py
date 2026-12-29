#!/usr/bin/env python3
"""Fetch tiny range samples from all native weight families and selected MXFP4 experts."""
from __future__ import annotations
import argparse,hashlib,json,os,struct,tempfile,zipfile
from pathlib import Path
from typing import Any
import numpy as np
MODEL_ID="moonshotai/Kimi-K3.1-Pro"
REVISION="c51ef0766d2cef8b78c972f97710245f9866c939"
E2M1=(0.0,0.5,1.0,1.5,2.0,3.0,4.0,6.0)

def decode_mxfp4_group(packed16:bytes,scale_code:int)->tuple[float,...]:
    if len(packed16)!=16 or type(scale_code)is not int or not 0<=scale_code<255:raise ValueError("invalid MXFP4 group or E8M0 scale")
    scale=2.0**(scale_code-127);out=[]
    for b in packed16:
        lo=b&15;hi=(b>>4)&15;v=E2M1[lo&7]*scale;out.append(-v if lo&8 else v)
        v=E2M1[hi&7]*scale;out.append(-v if hi&8 else v)
    if not np.isfinite(np.asarray(out,dtype=np.float32)).all():raise ValueError("non-finite MXFP4 decode")
    return tuple(out)

def canonical_bytes(value:Any)->bytes:
    return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False).encode()

def validate_plan(plan:dict[str,Any],worker_id:int)->list[dict[str,Any]]:
    if plan.get("schema")!="neurocore.kimi.family_wide_weight_sample_plan.v1" or plan.get("status")!="VERIFIED_RANGE_SAMPLE_PLAN_ONLY":
        raise ValueError("unsupported family-wide sampling plan")
    if plan.get("model_id")!=MODEL_ID or plan.get("revision")!=REVISION:raise ValueError("pinned model identity mismatch")
    check=dict(plan);expected=check.pop("plan_sha256",None)
    if expected!=hashlib.sha256(canonical_bytes(check)).hexdigest():raise ValueError("plan SHA256 mismatch")
    assignments=plan.get("worker_assignments")
    if not isinstance(assignments,list) or not 0<=worker_id<len(assignments):raise ValueError("invalid worker assignment")
    task_map={t["task_id"]:t for t in plan.get("tasks",[])};selected=assignments[worker_id].get("task_ids")
    if not isinstance(selected,list) or len(selected)!=len(set(selected)):raise ValueError("invalid task assignment")
    if set(selected)-set(task_map):raise ValueError("assignment references missing tasks")
    return [task_map[x] for x in selected]

def decode_native(raw:bytes,dtype:str)->bytes:
    if dtype=="BF16":
        if len(raw)%2:raise ValueError("BF16 sample has odd byte count")
        u16=np.frombuffer(raw,dtype="<u2").astype(np.uint32);vals=(u16<<16).view("<f4")
    elif dtype=="F32":
        if len(raw)%4:raise ValueError("F32 sample has invalid byte count")
        vals=np.frombuffer(raw,dtype="<f4")
    else:raise ValueError(f"unsupported native dtype: {dtype}")
    if not np.isfinite(vals).all():raise ValueError("native sample contains non-finite weights")
    return np.asarray(vals,dtype="<f4").tobytes()

def decode_mxfp4_rows(packed:bytes,scales:bytes,packed_row_bytes:int,scale_row_bytes:int,rows:int)->bytes:
    if len(packed)!=packed_row_bytes*rows or len(scales)!=scale_row_bytes*rows:raise ValueError("MXFP4 payload lengths do not match planned rows")
    if packed_row_bytes*2!=scale_row_bytes*32:raise ValueError("MXFP4 row width/group count mismatch")
    out=bytearray()
    for r in range(rows):
        pr=packed[r*packed_row_bytes:(r+1)*packed_row_bytes];sr=scales[r*scale_row_bytes:(r+1)*scale_row_bytes]
        for g,scale_code in enumerate(sr):out.extend(struct.pack("<32f",*decode_mxfp4_group(pr[g*16:(g+1)*16],scale_code)))
    if len(out)!=rows*packed_row_bytes*8:raise ValueError("MXFP4 decode byte count mismatch")
    return bytes(out)

def run_worker(plan_path:Path,output_path:Path,worker_id:int,token:str|None=None)->dict[str,Any]:
    from huggingface_hub import hf_hub_url
    from kimi_live_checkpoint_probe import request_range
    plan=json.loads(plan_path.read_text());tasks=validate_plan(plan,worker_id)
    if not tasks:raise ValueError(f"worker {worker_id} has no tasks")
    output_path.parent.mkdir(parents=True,exist_ok=True);records=[];total_source=total_decoded=cursor=0
    temp=tempfile.NamedTemporaryFile(prefix="neurocore-family-",suffix=".f32",delete=False);temp_path=Path(temp.name)
    try:
        with temp:
            for task in tasks:
                if task["sample_kind"]=="native":
                    url=hf_hub_url(MODEL_ID,task["source_shard"],revision=REVISION)
                    raw,total=request_range(url,task["range_start"],task["range_end"],token)
                    if total!=task["shard_size_bytes"] or len(raw)!=task["source_bytes"]:raise ValueError(f"{task['task_id']}: native source range size mismatch")
                    decoded=decode_native(raw,task["stored_dtype"]);source_hashes={"native_range_sha256":hashlib.sha256(raw).hexdigest()}
                    source_range={"shard":task["source_shard"],"start":task["range_start"],"end_inclusive":task["range_end"]}
                elif task["sample_kind"]=="mxfp4":
                    purl=hf_hub_url(MODEL_ID,task["packed_shard"],revision=REVISION);surl=hf_hub_url(MODEL_ID,task["scale_shard"],revision=REVISION)
                    packed,ptotal=request_range(purl,task["packed_range_start"],task["packed_range_end"],token)
                    scales,stotal=request_range(surl,task["scale_range_start"],task["scale_range_end"],token)
                    if ptotal!=task["packed_shard_size_bytes"] or stotal!=task["scale_shard_size_bytes"]:raise ValueError(f"{task['task_id']}: MXFP4 shard size mismatch")
                    if len(packed)+len(scales)!=task["source_bytes"]:raise ValueError(f"{task['task_id']}: MXFP4 source bytes mismatch")
                    decoded=decode_mxfp4_rows(packed,scales,task["packed_row_bytes"],task["scale_row_bytes"],task["rows"])
                    source_hashes={"packed_sha256":hashlib.sha256(packed).hexdigest(),"scale_sha256":hashlib.sha256(scales).hexdigest()}
                    source_range={"packed_shard":task["packed_shard"],"packed_start":task["packed_range_start"],"packed_end_inclusive":task["packed_range_end"],"scale_shard":task["scale_shard"],"scale_start":task["scale_range_start"],"scale_end_inclusive":task["scale_range_end"]}
                else:raise ValueError("unknown sample task kind")
                if len(decoded)!=task["decoded_values"]*4:raise ValueError(f"{task['task_id']}: decoded value count mismatch")
                digest=hashlib.sha256(decoded).hexdigest();temp.write(decoded)
                records.append({"task_id":task["task_id"],"tensor_key":task["tensor_key"],"tensor_id":task["tensor_id"],
                  "sample_kind":task["sample_kind"],"operation_family":task["operation_family"],"role":task["role"],
                  "stored_dtype":task.get("stored_dtype","MXFP4"),"layer_index":task.get("layer_index"),
                  "expert_index":task.get("expert_index"),"projection":task.get("projection"),
                  "sample_values":task["decoded_values"],"source_bytes_fetched":task["source_bytes"],
                  "source_range":source_range,"source_hashes":source_hashes,"decoded_offset":cursor,
                  "decoded_bytes":len(decoded),"decoded_sha256":digest})
                total_source+=task["source_bytes"];total_decoded+=len(decoded);cursor+=len(decoded)
            temp.flush();os.fsync(temp.fileno())
        manifest={"schema":"neurocore.kimi.decoded_family_weight_sample_shard.v1",
          "status":"PASS_REAL_WEIGHT_FAMILY_SAMPLES_DECODED","model_id":MODEL_ID,"revision":REVISION,
          "index_sha256":plan["index_sha256"],"plan_sha256":plan["plan_sha256"],"worker_id":worker_id,
          "worker_count":plan["worker_count"],"task_count":len(records),"source_bytes_fetched":total_source,
          "decoded_fp32_bytes":total_decoded,"records":records,"safety":{"complete_source_shards_downloaded":False,
          "model_code_executed":False,"source_checkpoint_modified":False,"weights_retrained":False,"full_weights_recompressed":False}}
        with zipfile.ZipFile(output_path,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=4) as z:
            z.write(temp_path,arcname="decoded_samples.f32");z.writestr("manifest.json",json.dumps(manifest,sort_keys=True,separators=(",",":"))+"\n")
    finally:temp_path.unlink(missing_ok=True)
    return {"status":manifest["status"],"worker_id":worker_id,"task_count":len(records),"source_bytes_fetched":total_source,
      "decoded_fp32_bytes":total_decoded,"artifact_bytes":output_path.stat().st_size,
      "artifact_sha256":hashlib.sha256(output_path.read_bytes()).hexdigest()}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--plan",type=Path,required=True)
    p.add_argument("--worker-id",type=int,required=True);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--token",default=os.environ.get("HF_TOKEN"));a=p.parse_args()
    print(json.dumps(run_worker(a.plan,a.output,a.worker_id,a.token),indent=2,sort_keys=True))
if __name__=="__main__":main()
