#!/usr/bin/env python3
"""Bounded Kimi family structure probe over 20 verified sample archives."""
from __future__ import annotations
import argparse, hashlib, io, json, math, zipfile, zlib
from collections import defaultdict
from pathlib import Path
import numpy as np

def canonical_bytes(value):
    return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False).encode()

def pack_signed(values,bits):
    q=np.asarray(values,dtype=np.int16).reshape(-1); count=len(q)
    if type(bits) is not int or bits not in (2,4,6,8,10,12): raise ValueError("unsupported bit width")
    qmax=(1<<(bits-1))-1
    if np.any(q < -qmax) or np.any(q > qmax): raise ValueError("signed code outside range")
    group=8//math.gcd(bits,8)
    if len(q)%group:q=np.pad(q,(0,group-len(q)%group))
    u=(q.astype(np.int32)&((1<<bits)-1)).astype(np.uint64).reshape(-1,group)
    shifts=(np.arange(group,dtype=np.uint64)*bits)[None,:]
    words=np.bitwise_or.reduce(u<<shifts,axis=1).astype("<u8")
    return words.view(np.uint8).reshape(-1,8)[:,:group*bits//8].tobytes()[:(count*bits+7)//8]

def tile_quant(matrix,bits):
    x=np.asarray(matrix,dtype=np.float32).reshape(-1); n=(len(x)//32)*32
    x=x[:n].reshape(-1,32)
    if not len(x):return None
    qmax=(1<<(bits-1))-1; maxima=np.max(np.abs(x),axis=1)
    scales=(maxima/qmax).astype("<f2").astype(np.float32)
    scales[(maxima>0)&(scales==0)]=5.960464477539063e-08
    q=np.zeros_like(x,dtype=np.int16); valid=scales>0
    q[valid]=np.clip(np.rint(x[valid]/scales[valid,None]),-qmax,qmax).astype(np.int16)
    recon=q.astype(np.float32)*scales[:,None]; err=x.astype(np.float64)-recon.astype(np.float64)
    raw=scales.astype("<f2").tobytes()+pack_signed(q,bits)
    return raw,float(np.sum(err*err)),float(np.sum(x.astype(np.float64)**2)),n

def lowrank_probe(entries):
    chosen=[e for e in entries if e["task"]["sample_kind"]=="mxfp4" and e["task"]["rows"]>=2]
    chosen=sorted(chosen,key=lambda e:hashlib.sha256(e["task"]["task_id"].encode()).digest())[:64]
    totals={r:{"sse":0.0,"energy":0.0,"factor_bytes":0,"source_bytes":0,"values":0} for r in (1,2,3)}
    row_cos=[]
    for e in chosen:
        x=np.asarray(e["matrix"],dtype=np.float64);u,s,vt=np.linalg.svd(x,full_matrices=False)
        energy=float(np.sum(x*x));src=int(e["task"]["source_bytes"])
        norms=np.linalg.norm(x,axis=1)
        for i in range(len(x)-1):row_cos.append(float(np.dot(x[i],x[i+1])/(norms[i]*norms[i+1]+1e-30)))
        for rank in (1,2,3):
            approx=(u[:,:rank]*s[:rank])@vt[:rank,:];z=totals[rank]
            z["sse"]+=float(np.sum((x-approx)**2));z["energy"]+=energy
            z["factor_bytes"]+=2*(x.shape[0]*rank+rank*x.shape[1])
            z["source_bytes"]+=src;z["values"]+=x.size
    return {"matrix_task_count":len(chosen),
      "adjacent_row_cosine_mean":float(np.mean(row_cos)) if row_cos else None,
      "rank_truncation":{str(r):{"relative_rmse":math.sqrt(v["sse"]/max(v["energy"],1e-30)),
       "source_bytes":v["source_bytes"],"fp16_lowrank_factor_bytes":v["factor_bytes"],
       "source_to_factor_ratio":v["source_bytes"]/max(1,v["factor_bytes"]),"values":v["values"]}
       for r,v in totals.items()}}

def read_worker_archive(path,wid):
    """Read a worker archive in either Actions' direct-file or nested-ZIP layout."""
    path=Path(path)
    required={"manifest.json","decoded_samples.f32"}
    if path.is_dir():
        manifests=list(path.rglob("manifest.json"))
        blobs=list(path.rglob("decoded_samples.f32"))
        if len(manifests)!=1 or len(blobs)!=1:
            raise ValueError(f"worker {wid}: expected one manifest.json and decoded_samples.f32 in extracted directory")
        return json.loads(manifests[0].read_text()),blobs[0].read_bytes()
    with zipfile.ZipFile(path) as archive:
        names={name for name in archive.namelist() if not name.endswith("/")}
        if required.issubset(names):
            return json.loads(archive.read("manifest.json")),archive.read("decoded_samples.f32")
        nested=[name for name in names if name.lower().endswith(".zip")]
        if len(nested)==1:
            with zipfile.ZipFile(io.BytesIO(archive.read(nested[0]))) as inner:
                inner_names={name for name in inner.namelist() if not name.endswith("/")}
                if not required.issubset(inner_names):
                    raise ValueError(f"worker {wid}: nested ZIP missing required files; found {sorted(inner_names)[:8]}")
                return json.loads(inner.read("manifest.json")),inner.read("decoded_samples.f32")
        raise ValueError(f"worker {wid}: expected manifest.json + decoded_samples.f32; found {sorted(names)[:8]}")

def load_samples(root,plan):
    task_map={t["task_id"]:t for t in plan["tasks"]}; groups=defaultdict(list);seen=set();workers=[];src_total=decoded_total=0
    for wid in range(20):
        fname=f"neurocore-kimi-family-samples-worker-{wid}.zip"
        files=([root/fname] if (root/fname).is_file() else [])+list(root.glob(f"*/{fname}"))
        if len(files)!=1:raise FileNotFoundError(f"worker {wid}: expected exactly one archive; got {len(files)}")
        # The Actions artifact contains a worker ZIP; that worker ZIP itself
        # stores manifest.json and decoded_samples.f32 as two sibling members.
        # Also accept a nested-ZIP envelope and an already-extracted directory.
        m,raw=read_worker_archive(files[0],wid)
        if m.get("worker_id")!=wid or m.get("worker_count")!=20 or m.get("status")!="PASS_REAL_WEIGHT_FAMILY_SAMPLES_DECODED":raise ValueError(f"worker {wid}: manifest identity/status")
        if m.get("plan_sha256")!=plan["plan_sha256"] or m.get("index_sha256")!=plan["index_sha256"]:raise ValueError(f"worker {wid}: plan/index hash mismatch")
        if len(raw)!=m["decoded_fp32_bytes"]:raise ValueError(f"worker {wid}: decoded byte total mismatch")
        workers.append({"worker_id":wid,"task_count":m["task_count"],"source_bytes_fetched":m["source_bytes_fetched"],"decoded_fp32_bytes":len(raw)})
        src_total+=m["source_bytes_fetched"];decoded_total+=len(raw)
        for rec in m["records"]:
            tid=rec["task_id"]
            if tid in seen or tid not in task_map:raise ValueError(f"duplicate/unknown task {tid}")
            seen.add(tid);start=int(rec["decoded_offset"]);end=start+int(rec["decoded_bytes"]);blob=raw[start:end]
            if start<0 or end>len(raw) or len(blob)!=rec["decoded_bytes"]:raise ValueError(f"{tid}: range mismatch")
            if hashlib.sha256(blob).hexdigest()!=rec["decoded_sha256"]:raise ValueError(f"{tid}: decoded SHA256 mismatch")
            vals=np.frombuffer(blob,dtype="<f4").copy()
            if len(vals)!=rec["sample_values"] or not np.isfinite(vals).all():raise ValueError(f"{tid}: invalid values")
            task=task_map[tid]
            if task["sample_kind"]=="mxfp4":matrix=vals.reshape(task["rows"],task["packed_row_bytes"]*2)
            else:
                rows=int(task.get("selected_rows",1));matrix=vals.reshape(rows,int(task.get("decoded_values",len(vals)))//rows)
            groups[rec["operation_family"]].append({"task":task,"matrix":matrix,"values":vals})
    if seen!=set(task_map) or len(seen)!=plan["task_count"]:raise ValueError("global task coverage mismatch")
    if decoded_total!=plan["sample_decoded_fp32_bytes"] or src_total!=plan["sample_storage_bytes"]:raise ValueError("global byte totals mismatch")
    return groups,workers,src_total,decoded_total

def run(plan_path,samples_dir,output):
    plan=json.loads(plan_path.read_text())
    if plan.get("schema")!="neurocore.kimi.family_wide_weight_sample_plan.v1":raise ValueError("unsupported plan schema")
    unsigned=dict(plan);digest=unsigned.pop("plan_sha256",None)
    if digest!=hashlib.sha256(canonical_bytes(unsigned)).hexdigest():raise ValueError("plan SHA256 mismatch")
    if plan.get("worker_count")!=20 or plan.get("task_count")!=4956:raise ValueError("unexpected worker/task count")
    groups,workers,source_bytes,decoded_bytes=load_samples(samples_dir,plan)
    result={"schema":"neurocore.kimi.family_weight_structure_probe.v1","status":"PASS_VERIFIED_FAMILY_STRUCTURE_PROBE",
      "source_model":plan["model_id"],"source_revision":plan["revision"],"index_sha256":plan["index_sha256"],
      "plan_sha256":digest,"worker_count":20,"task_count":4956,"sample_source_bytes":source_bytes,
      "decoded_fp32_bytes":decoded_bytes,"quality_threshold_relative_rmse":0.002,
      "compression_goal_ratio":10000,"hard_archive_cap_bytes":1000000000,
      "method":"Per-32-value quantization with one FP16 scale; deterministic 64-task cap per family; up to 64 MXFP4 matrices per eligible family for rank-1/2/3 SVD.",
      "workers":workers,"families":{},"limitations":[
       "Sample-only: native tensors contribute one selected row/vector; routed MXFP4 samples contribute four adjacent rows.",
       "Quantization sweep uses up to 64 deterministic tasks per family.",
       "Low-rank factor byte estimates exclude framing and factor quantization.",
       "No complete source shard or full checkpoint was reconstructed.",
       "No inference quality/perplexity test was performed."]}
    for family,entries in sorted(groups.items()):
        selected=sorted(entries,key=lambda e:hashlib.sha256(e["task"]["task_id"].encode()).digest())[:64]
        sweep={}
        for bits in (2,4,8,12):
            sse=energy=src=0.0;payload=bytearray();used=0
            for e in selected:
                measurement=tile_quant(e["matrix"],bits)
                if measurement is None:continue
                raw,err,en,count=measurement;payload.extend(raw);sse+=err;energy+=en;used+=count
                src+=int(e["task"]["source_bytes"])*min(len(e["values"]),(len(e["values"])//32)*32)/max(1,len(e["values"]))
            compressed=zlib.compress(bytes(payload),9)
            sweep[str(bits)]={"relative_rmse":math.sqrt(sse/max(energy,1e-30)),
              "encoded_payload_bytes":len(payload),"zlib_bytes":len(compressed),
              "source_bytes_estimate":int(src),"source_to_zlib_ratio":src/max(1,len(compressed)),
              "quantized_values":used,"bits_per_weight_including_scale":bits+0.5}
        eligible=any(e["task"]["sample_kind"]=="mxfp4" and e["task"]["rows"]>=2 for e in entries)
        result["families"][family]={"total_sample_tasks":len(entries),
          "total_sampled_tensors":len({e["task"]["tensor_key"] for e in entries}),
          "quantization_probe_tasks":len(selected),"quantization_sweep":sweep,
          "mxfp4_lowrank_probe":lowrank_probe(entries) if eligible else None}
    output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
    print(json.dumps({"status":result["status"],"workers":20,"tasks":4956,
      "sample_source_bytes":source_bytes,"decoded_fp32_bytes":decoded_bytes,
      "family_probe_tasks":{k:v["quantization_probe_tasks"] for k,v in result["families"].items()},
      "report":str(output),"report_bytes":output.stat().st_size},indent=2,sort_keys=True))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--plan",type=Path,required=True)
    p.add_argument("--samples-dir",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();run(a.plan,a.samples_dir,a.output)

if __name__=="__main__":main()
