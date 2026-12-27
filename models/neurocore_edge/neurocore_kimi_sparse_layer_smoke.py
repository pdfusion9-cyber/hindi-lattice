#!/usr/bin/env python3
"""Fetch only the exact local tensor ranges needed for one real Kimi routed-layer CPU pass."""
from __future__ import annotations
import argparse, hashlib, json, math, os, sys
from pathlib import Path
import requests

from kimi_full_model_map_codec import decode_full_model_map
from neurocore_kimi_sparse_range_ingest import SparseTensorRangeIngestor
from neurocore_kimi_local_weight_runtime import LocalSparseTensorPayloadRuntime
from neurocore_kimi_cpu_moe import KimiLocalMoEBlock

def fetch_header(catalog, shard_name, root, token=None):
    shard=catalog["shards"][shard_name]; size=int(shard["data_start"])
    headers={"Range":f"bytes=0-{size-1}","Accept-Encoding":"identity"}
    if token: headers["Authorization"]="Bearer "+token
    url=f'https://huggingface.co/{catalog["model_id"]}/resolve/{catalog["revision"]}/{shard_name}'
    r=requests.get(url,headers=headers,timeout=(20,180),stream=True)
    try:
        if r.status_code!=206: raise RuntimeError(f"header range request status {r.status_code}; full-shard fallback forbidden")
        if r.headers.get("Content-Range")!=f"bytes 0-{size-1}/{shard['shard_size']}": raise RuntimeError("header Content-Range mismatch")
        raw=r.raw.read(size+1)
        if len(raw)!=size: raise RuntimeError("header range truncated or oversized")
    finally: r.close()
    if hashlib.sha256(raw).hexdigest()!=shard["header_sha256"]: raise RuntimeError("source Safetensors header digest mismatch")
    p=Path(root)/"headers"/(hashlib.sha256(shard_name.encode()).hexdigest()+".header")
    p.parent.mkdir(parents=True,exist_ok=True); p.write_bytes(raw)
    return p

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--map",required=True,help="NCMAP archive downloaded from the pinned full-map workflow artifact")
    ap.add_argument("--cache",default="neurocore-kimi-sparse-cache")
    ap.add_argument("--layer",type=int,default=1)
    ap.add_argument("--token",default=os.environ.get("HF_TOKEN"))
    args=ap.parse_args()
    catalog=decode_full_model_map(args.map)
    if catalog["model_id"]!="moonshotai/Kimi-K3.1-Pro" or catalog["revision"]!="c51ef0766d2cef8b78c972f97710245f9866c939":
        raise RuntimeError("map is not the pinned Kimi model/revision")
    root=Path(args.cache); ingest=SparseTensorRangeIngestor(catalog,root,token=args.token)
    layer=args.layer; prefix=f'language_model.model.layers.{layer}.block_sparse_moe.'
    native=[prefix+"gate.weight",prefix+"gate.e_score_correction_bias",prefix+"routed_expert_down_proj.weight",prefix+"routed_expert_up_proj.weight",prefix+"routed_expert_norm.weight",prefix+"shared_experts.gate_proj.weight",prefix+"shared_experts.up_proj.weight",prefix+"shared_experts.down_proj.weight"]
    manifest={}
    headers={}
    for name in native:
        manifest[name]=ingest.fetch_tensor(name)
        headers[manifest[name]["source_shard"]]=fetch_header(catalog,manifest[name]["source_shard"],root,args.token)
    runtime=LocalSparseTensorPayloadRuntime(catalog,manifest,root,{k:v for k,v in headers.items()})
    hidden=[((i*17)%101-50)/50.0 for i in range(7168)]
    block=KimiLocalMoEBlock.from_tensor_catalog(runtime,catalog,layer_index=layer,top_k=16,num_experts=896,hidden_size=7168,routed_hidden_size=3584,moe_intermediate_size=3072,renormalize=True,routed_scaling_factor=1.0,latent_moe_use_norm=True,rms_norm_eps=1e-5,situ_beta=4.0,situ_linear_beta=25.0,shared_expert_intermediate_size=6144)
    route=block.route(hidden)
    selected=route["expert_ids"]
    print("router selected actual checkpoint experts:",selected,flush=True)
    expert_keys=block.expert_runtime.expert_tensors
    for expert_id in selected:
        keys=expert_keys[expert_id]
        for name in (keys.gate,keys.up,keys.down):
            packed=ingest.fetch_tensor(name)
            manifest[name]=packed
            scale=name[:-len(".weight_packed")]+".weight_scale"
            scale_record=ingest.fetch_tensor(scale)
            manifest[scale]=scale_record
            for source_record in (packed,scale_record):
                shard_name=source_record["source_shard"]
                if shard_name not in headers:
                    headers[shard_name]=fetch_header(catalog,shard_name,root,args.token)
    runtime=LocalSparseTensorPayloadRuntime(catalog,manifest,root,headers)
    block=KimiLocalMoEBlock.from_tensor_catalog(runtime,catalog,layer_index=layer,top_k=16,num_experts=896,hidden_size=7168,routed_hidden_size=3584,moe_intermediate_size=3072,renormalize=True,routed_scaling_factor=1.0,latent_moe_use_norm=True,rms_norm_eps=1e-5,situ_beta=4.0,situ_linear_beta=25.0,shared_expert_intermediate_size=6144)
    result=block.forward(hidden)
    out=result["output"]
    if len(out)!=7168 or any(not math.isfinite(float(x)) for x in out): raise RuntimeError("real sparse routed layer returned invalid output")
    report={"status":"PASS_REAL_CHECKPOINT_ROUTED_MOE_LAYER","model_id":catalog["model_id"],"revision":catalog["revision"],"layer":layer,"selected_experts":result["routing"]["expert_ids"],"top_k":16,"output_elements":len(out),"output_sha256":hashlib.sha256(json.dumps(out,separators=(",",":")).encode()).hexdigest(),"payload_bytes_fetched":sum(x["bytes"] for x in manifest.values()),"payload_tensor_count":len(manifest),"runtime_stats":runtime.stats(),"full_shard_downloaded":False,"full_transformer_generation":False}
    (root/"real-layer-smoke-report.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))
if __name__=="__main__": main()
