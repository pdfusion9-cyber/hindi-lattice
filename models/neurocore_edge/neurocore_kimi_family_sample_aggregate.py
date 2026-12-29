#!/usr/bin/env python3
"""Verify broad Kimi weight-family samples and benchmark global vs per-family atoms.

The report is a sampled research result; it does not claim full checkpoint
compression, full reconstruction, inference quality, or perplexity equivalence.
"""
from __future__ import annotations
import argparse,hashlib,json,math,zlib,zipfile
from collections import Counter,defaultdict
from pathlib import Path
from typing import Any
import numpy as np
MODEL_ID="moonshotai/Kimi-K3.1-Pro"
REVISION="c51ef0766d2cef8b78c972f97710245f9866c939"
QUALITY_THRESHOLD=0.002
TILE_DIM=32

def canonical_bytes(value:Any)->bytes:
    return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False).encode()

def fit_spherical_kmeans(samples:np.ndarray,atom_count:int=128,iterations:int=4,seed:int=20261229)->np.ndarray:
    x=np.asarray(samples,dtype=np.float32)
    if x.ndim!=2 or not len(x) or x.shape[1]!=TILE_DIM or not np.isfinite(x).all():raise ValueError("invalid training tiles")
    norms=np.linalg.norm(x,axis=1);x=x[norms>1e-12]
    if len(x)<2:raise ValueError("not enough non-zero training tiles")
    atom_count=min(int(atom_count),len(x));normalized=x/np.maximum(np.linalg.norm(x,axis=1)[:,None],1e-12)
    rng=np.random.default_rng(seed);centers=[normalized[int(rng.integers(len(normalized)))]];dist=1.0-normalized@centers[0]
    for _ in range(1,atom_count):
        probs=np.maximum(dist,0.0);total=float(probs.sum())
        idx=int(rng.choice(len(normalized),p=probs/total)) if total>1e-18 else int(rng.integers(len(normalized)))
        centers.append(normalized[idx]);dist=np.minimum(dist,1.0-normalized@centers[-1])
    centers=np.asarray(centers,dtype=np.float32)
    for _ in range(iterations):
        sums=np.zeros_like(centers);counts=np.zeros(atom_count,dtype=np.int64)
        for start in range(0,len(normalized),2048):
            block=normalized[start:start+2048];labels=np.argmax(block@centers.T,axis=1)
            counts+=np.bincount(labels,minlength=atom_count);np.add.at(sums,labels,block)
        for i in range(atom_count):
            if counts[i]:
                norm=float(np.linalg.norm(sums[i]))
                if norm>1e-12:centers[i]=sums[i]/norm
    return centers

def pack_signed_int4(values:np.ndarray)->bytes:
    vals=np.asarray(values,dtype=np.int8).reshape(-1)
    if np.any(vals < -7) or np.any(vals > 7):raise ValueError("signed int4 code out of range")
    u=(vals.astype(np.int16)&0x0f).astype(np.uint8)
    if len(u)%2:u=np.append(u,0)
    return (u[0::2]|(u[1::2]<<4)).tobytes()

def encode_int4_dictionary(atoms:np.ndarray)->tuple[bytes,np.ndarray]:
    values=np.asarray(atoms,dtype=np.float32);raw=bytearray();decoded=np.empty_like(values)
    for i,row in enumerate(values):
        scale=float(np.max(np.abs(row)))/7.0;scale16=np.float16(scale if scale>0 else 0.0);s=float(scale16)
        raw.extend(np.asarray([scale16],dtype="<f2").tobytes())
        if s>0:
            codes=np.clip(np.rint(row/s),-7,7).astype(np.int8);decoded[i]=codes.astype(np.float32)*s
        else:codes=np.zeros(len(row),dtype=np.int8);decoded[i]=0
        raw.extend(pack_signed_int4(codes))
    if not np.isfinite(decoded).all() or np.any(np.linalg.norm(decoded,axis=1)<1e-20):raise ValueError("quantized dictionary contains zero/non-finite atoms")
    return bytes(raw),decoded

def encode_candidate(test:np.ndarray,atoms:np.ndarray,dict_raw:bytes,terms:int,residual_keep:int)->dict[str,Any]:
    x=np.asarray(test,dtype=np.float32);a=np.asarray(atoms,dtype=np.float32)
    if x.ndim!=2 or a.ndim!=2 or x.shape[1]!=32 or a.shape[1]!=32:raise ValueError("invalid codec arrays")
    if not len(x) or not len(a) or terms<1 or residual_keep<0 or residual_keep>32:raise ValueError("invalid codec parameters")
    norms=np.sum(a.astype(np.float64)**2,axis=1).astype(np.float32)
    if np.any(norms<=1e-20):raise ValueError("zero dictionary atom")
    ids=np.empty((len(x),terms),dtype=np.uint8);coeff=np.empty((len(x),terms),dtype=np.float32);residual=x.copy()
    for j in range(terms):
        sims=residual@a.T;selected=np.argmax(np.abs(sims)/np.sqrt(norms)[None,:],axis=1)
        c=sims[np.arange(len(x)),selected]/norms[selected];ids[:,j]=selected.astype(np.uint8);coeff[:,j]=c
        residual-=c[:,None]*a[selected]
    coeff16=coeff.astype("<f2").astype(np.float32);out=np.zeros_like(x)
    for j in range(terms):out+=coeff16[:,j,None]*a[ids[:,j].astype(np.int64)]
    residual=x-out;scale_raw=count_raw=pos_raw=value_raw=b""
    if residual_keep:
        positions=np.argsort(np.abs(residual),axis=1)[:,-residual_keep:]
        selected_values=np.take_along_axis(residual,positions,axis=1);max_abs=np.max(np.abs(selected_values),axis=1)
        scales=(max_abs/127.0).astype("<f2").astype(np.float32);scales[(max_abs>0)&(scales==0)]=5.960464477539063e-08
        q=np.zeros_like(selected_values,dtype=np.int8);nz=scales>0
        q[nz]=np.clip(np.rint(selected_values[nz]/scales[nz,None]),-127,127).astype(np.int8)
        out[np.arange(len(x))[:,None],positions]+=q.astype(np.float32)*scales[:,None]
        scale_raw=scales.astype("<f2").tobytes();count_raw=np.count_nonzero(q,axis=1).astype(np.uint8).tobytes()
        pparts=[];vparts=[]
        for i in range(len(q)):
            mask=q[i]!=0;pparts.append(positions[i,mask].astype(np.uint8).tobytes());vparts.append(q[i,mask].view(np.uint8).tobytes())
        pos_raw=b"".join(pparts);value_raw=b"".join(vparts)
    coef_raw=coeff16.astype("<f2").tobytes();stream=dict_raw+ids.tobytes()+coef_raw+scale_raw+count_raw+pos_raw+value_raw
    compressed=zlib.compress(stream,9);err=x.astype(np.float64)-out.astype(np.float64)
    rmse=float(np.sqrt(np.mean(err*err)));rms=float(np.sqrt(np.mean(x.astype(np.float64)**2)))
    return {"terms_per_tile":terms,"residual_keep":residual_keep,"relative_rmse":rmse/max(rms,1e-30),"rmse":rmse,
      "max_abs_error":float(np.max(np.abs(err))),"dictionary_bytes":len(dict_raw),"uncompressed_stream_bytes":len(stream),
      "zlib_archive_bytes":len(compressed),"test_tiles":int(len(x)),"test_values":int(x.size)}

def sample_cap(x:np.ndarray,cap:int,seed:int)->np.ndarray:
    if len(x)<=cap:return np.asarray(x,dtype=np.float32)
    idx=np.sort(np.random.default_rng(seed).choice(len(x),size=cap,replace=False))
    return np.asarray(x[idx],dtype=np.float32)

def run(plan_path:Path,shards_dir:Path,output_path:Path)->dict[str,Any]:
    plan=json.loads(plan_path.read_text());check=dict(plan);digest=check.pop("plan_sha256",None)
    if plan.get("schema")!="neurocore.kimi.family_wide_weight_sample_plan.v1" or digest!=hashlib.sha256(canonical_bytes(check)).hexdigest():raise ValueError("sampling plan identity/hash failure")
    if plan.get("model_id")!=MODEL_ID or plan.get("revision")!=REVISION:raise ValueError("pinned model identity mismatch")
    groups=defaultdict(list);seen=set();worker_reports=[];total_source=total_decoded=0;skipped_small=[]
    for wid in range(int(plan["worker_count"])):
        candidates=list(shards_dir.rglob(f"neurocore-kimi-family-samples-worker-{wid}.zip"))
        if len(candidates)!=1:raise FileNotFoundError(f"worker {wid}: expected exactly one sample archive")
        with zipfile.ZipFile(candidates[0]) as z:manifest=json.loads(z.read("manifest.json"));raw=z.read("decoded_samples.f32")
        if manifest.get("status")!="PASS_REAL_WEIGHT_FAMILY_SAMPLES_DECODED" or manifest.get("worker_id")!=wid or manifest.get("plan_sha256")!=digest or manifest.get("index_sha256")!=plan["index_sha256"]:raise ValueError(f"worker {wid}: manifest identity/status mismatch")
        if len(raw)!=manifest["decoded_fp32_bytes"]:raise ValueError(f"worker {wid}: decoded stream byte count mismatch")
        worker_reports.append({"worker_id":wid,"task_count":manifest["task_count"],"source_bytes_fetched":manifest["source_bytes_fetched"],"decoded_fp32_bytes":manifest["decoded_fp32_bytes"],"artifact_bytes":candidates[0].stat().st_size})
        total_source+=manifest["source_bytes_fetched"];total_decoded+=len(raw)
        for rec in manifest["records"]:
            tid=rec["task_id"]
            if tid in seen:raise ValueError(f"duplicate sampled task: {tid}")
            seen.add(tid);start=int(rec["decoded_offset"]);end=start+int(rec["decoded_bytes"]);blob=raw[start:end]
            if start<0 or end>len(raw) or len(blob)!=int(rec["decoded_bytes"]):raise ValueError(f"{tid}: decoded offset out of bounds")
            if hashlib.sha256(blob).hexdigest()!=rec["decoded_sha256"]:raise ValueError(f"{tid}: decoded sample SHA256 mismatch")
            values=np.frombuffer(blob,dtype="<f4")
            if len(values)!=int(rec["sample_values"]) or not np.isfinite(values).all():raise ValueError(f"{tid}: decoded value count/non-finite mismatch")
            usable=(len(values)//32)*32
            if usable<32:
                skipped_small.append({"task_id":tid,"operation_family":rec["operation_family"],"sample_values":len(values)});continue
            tiles=values[:usable].reshape(-1,32).copy()
            groups[rec["operation_family"]].append({"task_id":tid,"tensor_key":rec["tensor_key"],"tiles":tiles,
              "source_bytes_per_tile":float(rec["source_bytes_fetched"])*32/max(1,len(values)),
              "dtype":rec["stored_dtype"],"sample_kind":rec["sample_kind"],"source_bytes":rec["source_bytes_fetched"],"values":len(values)})
    if len(seen)!=int(plan["task_count"]):raise ValueError(f"sample task coverage mismatch: {len(seen)} != {plan['task_count']}")
    expected={t["task_id"] for t in plan["tasks"]}
    if seen!=expected:raise ValueError(f"plan coverage gap/extra: missing {len(expected-seen)} extra {len(seen-expected)}")
    if total_source!=int(plan["sample_storage_bytes"]) or total_decoded!=int(plan["sample_decoded_fp32_bytes"]):raise ValueError("global sample byte totals do not reconcile")
    datasets={};family_meta={}
    for fam,items in sorted(groups.items()):
        tr=[];te=[];te_src=[];source_total=sum(x["source_bytes"] for x in items);value_total=sum(x["values"] for x in items);whole=len(items)>=5
        for item in items:
            arr=item["tiles"];src=item["source_bytes_per_tile"]
            if whole:
                hold=int(hashlib.sha256(item["task_id"].encode()).hexdigest()[:2],16)%5==0
                if hold:te.append(arr);te_src.extend([src]*len(arr))
                else:tr.append(arr)
            else:
                rng=np.random.default_rng(int(hashlib.sha256(item["task_id"].encode()).hexdigest()[:8],16))
                order=rng.permutation(len(arr));n_test=max(1,min(len(arr)-1,int(round(len(arr)*0.2)))) if len(arr)>1 else 0
                test_idx=order[:n_test];train_idx=order[n_test:]
                if len(train_idx):tr.append(arr[train_idx])
                if len(test_idx):te.append(arr[test_idx]);te_src.extend([src]*len(test_idx))
        train=np.concatenate(tr) if tr else np.empty((0,32),dtype=np.float32);test=np.concatenate(te) if te else np.empty((0,32),dtype=np.float32)
        if len(train)<32 or len(test)<16:raise ValueError(f"{fam}: insufficient train/holdout tiles ({len(train)}/{len(test)})")
        seed=int(hashlib.sha256(fam.encode()).hexdigest()[:8],16);train=sample_cap(train,4096,seed)
        if len(test)>2048:
            idx=np.random.default_rng(seed^0xA5A5A5A5).choice(len(test),2048,replace=False);test=test[idx];te_src=np.asarray(te_src,dtype=np.float64)[idx].tolist()
        datasets[fam]=(train,test,np.asarray(te_src,dtype=np.float64))
        family_meta[fam]={"task_count":len(items),"sampled_tensor_count":len({x["tensor_key"] for x in items}),
          "sampled_source_bytes":source_total,"decoded_values":value_total,"decoded_fp32_bytes":value_total*4,
          "training_tiles":len(train),"holdout_tiles":len(test),"split":"tensor-heldout" if whole else "within-tensor-stratified-tiles",
          "dtype_counts":dict(sorted(Counter(x["dtype"] for x in items).items())),
          "sample_kind_counts":dict(sorted(Counter(x["sample_kind"] for x in items).items()))}
    global_parts=[sample_cap(train,512,1000+i) for i,(fam,(train,_,_)) in enumerate(sorted(datasets.items()))]
    global_train=np.concatenate(global_parts);global_atoms=fit_spherical_kmeans(global_train,128,4,20261229)
    global_dict,global_atoms_q=encode_int4_dictionary(global_atoms)
    report_families={};global_rows=[]
    for i,(fam,(train,test,test_src)) in enumerate(sorted(datasets.items())):
        atom_count=min(128,max(16,len(train)//2));atoms=fit_spherical_kmeans(train,atom_count,4,20261229+i)
        dict_raw,atoms_q=encode_int4_dictionary(atoms);candidates=[]
        for terms,keep in ((1,0),(2,0),(2,8),(4,8),(4,16)):
            r=encode_candidate(test,atoms_q,dict_raw,terms,keep);r["dictionary_precision"]="int4";candidates.append(r)
        qualified=[x for x in candidates if x["relative_rmse"]<=QUALITY_THRESHOLD]
        smallest=min(candidates,key=lambda x:x["zlib_archive_bytes"]);best_quality=min(candidates,key=lambda x:x["relative_rmse"])
        best_q=min(qualified,key=lambda x:x["zlib_archive_bytes"]) if qualified else None
        source_test=float(test_src.sum())
        def enrich(x):
            if x is None:return None
            y=dict(x);y["source_holdout_bytes_estimate"]=source_test;y["source_to_encoded_ratio"]=source_test/max(1,y["zlib_archive_bytes"])
            y["smaller_than_native_source"]=y["zlib_archive_bytes"]<source_test;return y
        gr=encode_candidate(test,global_atoms_q,global_dict,4,16);global_rows.append({"family":fam,**gr})
        report_families[fam]={**family_meta[fam],"holdout_source_bytes_estimate":source_test,
          "specialist_dictionary":{"atom_count":len(atoms_q),"dictionary_precision":"int4","dictionary_bytes":len(dict_raw),
            "candidate_count":len(candidates),"best_quality_candidate":enrich(best_quality),"smallest_candidate":enrich(smallest),
            "best_candidate_at_relative_rmse_le_0_002":enrich(best_q),"any_candidate_meets_quality_threshold":bool(best_q)},
          "balanced_global_dictionary":{"atom_count":len(global_atoms_q),"dictionary_precision":"int4",
            "dictionary_bytes_shared_once":len(global_dict),"fixed_probe_terms":4,"fixed_probe_residual_keep":16,
            "relative_rmse":gr["relative_rmse"],"zlib_archive_bytes_if_isolated_family_archive":gr["zlib_archive_bytes"],
            "note":"One global dictionary is trained across balanced families; isolated-family archive bytes repeat it for diagnostic comparability."}}
    report={"schema":"neurocore.kimi.family_wide_canonical_atom_benchmark.v1","status":"PASS_FAMILY_SAMPLE_AND_CODEC_BENCHMARK",
      "source_model":MODEL_ID,"source_revision":REVISION,"index_sha256":plan["index_sha256"],"plan_sha256":digest,
      "coverage":{"sample_task_count":len(seen),"native_tensors_sampled":plan["native_tensor_task_count"],
        "native_tensors_expected":2748,"selected_mxfp4_expert_tasks":plan["mxfp4_expert_task_count"],
        "sampled_storage_bytes":total_source,"decoded_fp32_bytes":total_decoded,"family_counts":plan["family_task_counts"],
        "records_excluded_from_atom_tiles_below_32_values":len(skipped_small),"excluded_small_tensor_samples":skipped_small,
        "complete_source_shards_downloaded":False},
      "quality_threshold_relative_rmse":QUALITY_THRESHOLD,
      "global_dictionary":{"family_balanced_training_tiles":len(global_train),"atom_count":len(global_atoms_q),
        "dictionary_precision":"int4","dictionary_bytes":len(global_dict),"evaluation_rows":global_rows},
      "family_results":report_families,"candidate_count_specialist":len(report_families)*5,"worker_artifacts":worker_reports,
      "full_checkpoint_targets":{"indexed_mxfp4_checkpoint_bytes":1561217377280,
        "ten_thousand_x_bytes_from_indexed_checkpoint":math.ceil(1561217377280/10000),
        "fp16_parameter_baseline_bytes":5560220726784,
        "ten_thousand_x_bytes_from_fp16_baseline":math.ceil(5560220726784/10000),
        "hard_archive_cap_bytes":1000000000,"sample_result_is_not_full_checkpoint_compression_proof":True},
      "safety":{"source_checkpoint_modified":False,"weights_retrained":False,"full_model_recompressed":False,
        "full_model_reconstruction_proven":False,"model_quality_or_perplexity_evaluated":False},
      "limitations":["Every native tensor contributes one row/vector sample, not its complete payload.",
        "Routed-expert MXFP4 samples cover eight evenly spaced experts per MoE layer and W1/W2/W3, not all 896 experts.",
        "The held-out metric is sample reconstruction error, not inference quality or perplexity.",
        "Encoded archive estimates exclude final model-wide tensor framing, indexes, tokenizer and runtime metadata.",
        "The 10,000x target and 1GB cap are not established by this sampling experiment."]}
    output_path.parent.mkdir(parents=True,exist_ok=True);output_path.write_bytes(canonical_bytes(report)+b"\n")
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--plan",type=Path,required=True)
    p.add_argument("--shards-dir",type=Path,required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    r=run(a.plan,a.shards_dir,a.output)
    print(json.dumps({k:v for k,v in r.items() if k not in ("family_results","global_dictionary","worker_artifacts")},indent=2,sort_keys=True))
if __name__=="__main__":main()
