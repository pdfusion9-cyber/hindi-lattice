#!/usr/bin/env python3
"""Merge all 20 real Kimi sample workers into one exact canonical atom map.

Downloads the archived 20 worker shards and the signed plan, validates each
worker's task assignment, refetches pinned source ranges, and runs the existing
NCATM exact encoder/decoder. Worker FP32 samples are treated only as decoded
reference values; the mapped bytes are original BF16/F32 or MXFP4+E8M0 payload.
"""
from __future__ import annotations
import argparse, hashlib, io, json, os, tempfile, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from huggingface_hub import hf_hub_url
from kimi_live_checkpoint_probe import MODEL_ID, REVISION, request_range
from kimi_mxfp4_sample_worker import decode_sample_rows
from neurocore_exact_parameter_map import SOURCE_SCHEMA, build_archive, ExactParameterMap

def sha(b: bytes) -> str: return hashlib.sha256(b).hexdigest()

def nested_worker_zip(path: Path) -> bytes:
    raw=path.read_bytes()
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            names=z.namelist()
            if len(names)==1 and names[0].endswith(".zip"): return z.read(names[0])
    except zipfile.BadZipFile: pass
    return raw

def read_worker(path: Path) -> tuple[dict,bytes]:
    with zipfile.ZipFile(io.BytesIO(nested_worker_zip(path))) as z:
        return json.loads(z.read("manifest.json")),z.read("decoded_samples.f32")

def range_fetch(shard:str,start:int,end:int,token:str|None)->bytes:
    url=hf_hub_url(MODEL_ID,shard,revision=REVISION)
    b,_=request_range(url,start,end,token)
    if len(b)!=end-start+1: raise RuntimeError(f"{shard} byte-range length mismatch")
    return b

def fetch_record(row:dict,task:dict,token:str|None)->dict[str,bytes]:
    kind=row["sample_kind"]; sr=row["source_range"]; hs=row["source_hashes"]
    if kind=="native":
        if (sr["shard"]!=task["source_shard"] or int(sr["start"])!=int(task["range_start"])
            or int(sr["end_inclusive"])!=int(task["range_end"])):
            raise RuntimeError(f'{row["task_id"]}: source range differs from plan')
        raw=range_fetch(sr["shard"],int(sr["start"]),int(sr["end_inclusive"]),token)
        if sha(raw)!=hs["native_range_sha256"]: raise RuntimeError(f'{row["task_id"]}: native source SHA mismatch')
        dt=row["stored_dtype"]
        if dt=="BF16":
            import struct
            out=bytearray()
            for i in range(0,len(raw),2):
                bits=int.from_bytes(raw[i:i+2],"little")<<16
                out.extend(struct.pack("<f",struct.unpack("<f",struct.pack("<I",bits))[0]))
            decoded=bytes(out)
        elif dt=="F32": decoded=raw
        else: raise RuntimeError(f'{row["task_id"]}: unsupported native dtype {dt}')
        if sha(decoded)!=row["decoded_sha256"]: raise RuntimeError(f'{row["task_id"]}: native decoded reference mismatch')
        return {"native":raw,"decoded":decoded}
    if kind=="mxfp4":
        checks=((sr["packed_shard"],task["packed_shard"]),
          (int(sr["packed_start"]),int(task["packed_range_start"])),
          (int(sr["packed_end_inclusive"]),int(task["packed_range_end"])),
          (sr["scale_shard"],task["scale_shard"]),
          (int(sr["scale_start"]),int(task["scale_range_start"])),
          (int(sr["scale_end_inclusive"]),int(task["scale_range_end"])))
        if any(a!=b for a,b in checks): raise RuntimeError(f'{row["task_id"]}: MXFP4 range differs from plan')
        packed=range_fetch(sr["packed_shard"],int(sr["packed_start"]),int(sr["packed_end_inclusive"]),token)
        scale=range_fetch(sr["scale_shard"],int(sr["scale_start"]),int(sr["scale_end_inclusive"]),token)
        if sha(packed)!=hs["packed_sha256"] or sha(scale)!=hs["scale_sha256"]:
            raise RuntimeError(f'{row["task_id"]}: MXFP4/scale source SHA mismatch')
        decoded=decode_sample_rows(packed,scale,int(task["packed_row_bytes"]),int(task["scale_row_bytes"]))
        if sha(decoded)!=row["decoded_sha256"]: raise RuntimeError(f'{row["task_id"]}: MXFP4 decoded reference mismatch')
        return {"packed":packed,"scale":scale,"decoded":decoded}
    raise RuntimeError(f"unknown sample kind {kind}")

def main()->int:
    p=argparse.ArgumentParser()
    p.add_argument("--plan",type=Path,required=True);p.add_argument("--worker-dir",type=Path,required=True)
    p.add_argument("--output-map",type=Path,required=True);p.add_argument("--report",type=Path,required=True)
    p.add_argument("--token",default=os.environ.get("HF_TOKEN"));p.add_argument("--concurrency",type=int,default=12)
    p.add_argument("--atom-bytes",type=int,default=4096);a=p.parse_args()
    plan=json.loads(a.plan.read_text())
    if plan["schema"]!="neurocore.kimi.family_wide_weight_sample_plan.v1" or plan["model_id"]!=MODEL_ID or plan["revision"]!=REVISION: raise RuntimeError("wrong pinned sample plan")
    unsigned=dict(plan); digest=unsigned.pop("plan_sha256")
    if sha(json.dumps(unsigned,sort_keys=True,separators=(",",":")).encode())!=digest: raise RuntimeError("sample plan digest mismatch")
    assignments={str(w["worker_id"]):set(w["task_ids"]) for w in plan["worker_assignments"]}
    taskmap={t["task_id"]:t for t in plan["tasks"]}
    rows=[]; decodedrefs={}; seen=set(); source={}
    worker_files=sorted(a.worker_dir.glob("*worker-*.zip"))
    if len(worker_files)!=20:
        found=sorted(p.name for p in a.worker_dir.iterdir() if p.is_file())
        raise RuntimeError(f"expected 20 worker archives matching *worker-*.zip, found {len(worker_files)}; files={found[:50]}")
    for path in worker_files:
        m,decoded=read_worker(path); wid=str(m["worker_id"])
        if m["schema"]!="neurocore.kimi.decoded_family_weight_sample_shard.v1" or m["status"]!="PASS_REAL_WEIGHT_FAMILY_SAMPLES_DECODED": raise RuntimeError(f"worker {wid} not PASS")
        if m["plan_sha256"]!=digest or m["model_id"]!=MODEL_ID or m["revision"]!=REVISION: raise RuntimeError(f"worker {wid} plan/model mismatch")
        if len(decoded)!=m["decoded_fp32_bytes"]: raise RuntimeError(f"worker {wid} decoded payload size mismatch")
        if set(r["task_id"] for r in m["records"])!=assignments[wid]: raise RuntimeError(f"worker {wid} task assignment mismatch")
        for r in m["records"]:
            if r["task_id"] in seen: raise RuntimeError(f"duplicate task {r['task_id']}")
            seen.add(r["task_id"]); rows.append((r,taskmap[r["task_id"]],decoded))
    if seen!=set(taskmap): raise RuntimeError(f"task coverage mismatch: {len(seen)}/{len(taskmap)}")
    with ThreadPoolExecutor(max_workers=a.concurrency) as pool:
        fetched=list(pool.map(lambda x:fetch_record(x[0],x[1],a.token),rows))
    with tempfile.TemporaryDirectory(prefix="ncatm-global-20w-") as td:
        root=Path(td); tensors={}
        raw_total=0; native_n=0; mxfp_n=0; decoded_checked=0
        for idx,((r,t,worker_dec),got) in enumerate(zip(rows,fetched)):
            tid=r["task_id"]; tk=r["tensor_key"]
            if r["sample_kind"]=="native":
                key=tk+"::native_sample"; payloads=[("native",key,got["native"],r["stored_dtype"],"native_sample")]
                native_n+=1
            else:
                payloads=[("packed",tk+"::packed_sample",got["packed"],"U8","mxfp4_packed_sample"),
                          ("scale",tk+"::scale_sample",got["scale"],"U8","mxfp4_scale_sample")]
                mxfp_n+=1; decoded_checked+=1
            for suffix,name,b,dt,role in payloads:
                fp=root/f"{idx:05d}-{suffix}.bin";fp.write_bytes(b)
                tensors[name]={"file":str(fp.relative_to(root)),"dtype":dt,"shape":[len(b)//(2 if dt=="BF16" else 4 if dt=="F32" else 1)],
                  "role":role,"layer":r.get("layer_index"),"expert":r.get("expert_index"),
                  "metadata":{"task_id":tid,"tensor_key":tk,"sample_kind":r["sample_kind"],"source_shard":t.get("source_shard",t.get("packed_shard")),
                    "source_ranges":r["source_range"],"source_sha256":{k:v for k,v in r["source_hashes"].items()},
                    "decoded_sample_sha256":r["decoded_sha256"],"decoded_offset":r["decoded_offset"],"decoded_bytes":r["decoded_bytes"],
                    "operation_family":r.get("operation_family"),"projection":r.get("projection")}}
                raw_total+=len(b)
            decoded=got["decoded"]
            if sha(decoded)!=r["decoded_sha256"]: raise RuntimeError(f"{tid}: source decode/reference mismatch")
            decodedrefs[tid]=decoded
        manifest={"schema":SOURCE_SCHEMA,"source_model":MODEL_ID,"source_revision":REVISION,"sample_plan_sha256":digest,
            "worker_count":20,"worker_manifest_count":len(rows),"tensors":tensors}
        mf=root/"source-manifest.json";mf.write_text(json.dumps(manifest,sort_keys=True))
        a.output_map.parent.mkdir(parents=True,exist_ok=True);a.report.parent.mkdir(parents=True,exist_ok=True)
        enc=build_archive(mf,a.output_map,atom_bytes=a.atom_bytes,compression_level=6)
        reader=ExactParameterMap(a.output_map,cache_bytes=32*1024*1024)
        exact=0
        with tempfile.TemporaryDirectory(prefix="ncatm-global-extract-") as ex:
            for i,(name,rec) in enumerate(sorted(tensors.items())):
                dest=Path(ex)/f"{i:06d}.bin";reader.extract_tensor(name,dest)
                orig=(root/rec["file"]).read_bytes()
                if dest.read_bytes()!=orig: raise RuntimeError(f"{name}: map-only byte exact mismatch")
                exact+=1
            for r,t,worker_dec in rows:
                if r["sample_kind"]!="mxfp4": continue
                packed=Path(ex)/"p.bin";scale=Path(ex)/"s.bin"
                reader.extract_tensor(r["tensor_key"]+"::packed_sample",packed);reader.extract_tensor(r["tensor_key"]+"::scale_sample",scale)
                dec=decode_sample_rows(packed.read_bytes(),scale.read_bytes(),int(t["packed_row_bytes"]),int(t["scale_row_bytes"]))
                if dec!=decodedrefs[r["task_id"]]: raise RuntimeError(f'{r["task_id"]}: map-only decode differs from reference')
        report={"schema":"neurocore.exact_kimi_20worker_global_sample_map.v1","status":"PASS_EXACT_GLOBAL_20_WORKER_SAMPLE_MAP",
          "source_model":MODEL_ID,"source_revision":REVISION,"plan_sha256":digest,"worker_count":20,"worker_tasks":len(rows),
          "native_samples":native_n,"mxfp4_samples":mxfp_n,"mapped_tensor_records":len(tensors),"map_only_exact_records":exact,
          "source_payload_bytes":raw_total,"archive_bytes":enc["archive_bytes"],"raw_to_archive_ratio":enc["raw_to_archive_ratio"],
          "unique_canonical_atoms":enc["unique_canonical_atoms"],"atom_references":enc["total_atom_references"],"atom_bytes":a.atom_bytes,
          "all_worker_assignments_verified":True,"all_original_source_ranges_refetched_sha256_verified":True,
          "map_only_byte_exact_reconstruction":True,"mxfp4_decoded_samples_match_worker_reference":True,
          "complete_model_weights":False,"full_model_inference_ready":False}
        a.report.write_text(json.dumps(report,indent=2,sort_keys=True)+"\n");print(json.dumps(report,indent=2,sort_keys=True))
    return 0
if __name__=="__main__":raise SystemExit(main())
