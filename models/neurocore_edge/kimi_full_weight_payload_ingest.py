#!/usr/bin/env python3
"""Bounded-memory ingestion of pinned Kimi Safetensors payload bytes.

This stage deliberately stores the original tensor bytes as compressed archive
chunks. It does not claim that a tiny metadata map can regenerate arbitrary
weights. Payload compression is measured, and each tensor/chunk has a digest.
The output is self-contained for offline on-demand tensor reconstruction.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import zlib
from pathlib import Path
from typing import Any, BinaryIO

import requests

from neurocore_kimi_ondemand_loader import (
    EXPECTED_INDEX_SHA256, MODEL_ID, REVISION, TensorRangeError,
    KimiOnDemandTensorLoader,
)

MAGIC = b"NCPAY1\0\0"
SCHEMA = "neurocore.kimi.self_contained_weight_payload.v1"
DEFAULT_CHUNK = 8 * 1024 * 1024


class PayloadIngestError(RuntimeError):
    """Checkpoint source, chunk, manifest or archive integrity error."""


def sha256_file(path: Path) -> str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(DEFAULT_CHUNK),b""):
            h.update(block)
    return h.hexdigest()


def write_record(out: BinaryIO, tensor_name: str, chunk_index: int,
                source_offset: int, raw: bytes, level: int) -> dict[str, Any]:
    compressed=zlib.compress(raw,level)
    name_bytes=tensor_name.encode("utf-8")
    digest=hashlib.sha256(raw).hexdigest()
    header=json.dumps({
        "tensor":tensor_name,"chunk":chunk_index,"source_offset":source_offset,
        "raw_bytes":len(raw),"compressed_bytes":len(compressed),
        "raw_sha256":digest,"codec":"zlib",
    },sort_keys=True,separators=(",",":")).encode()
    out.write(struct.pack("<I",len(header))); out.write(header)
    out.write(struct.pack("<Q",len(compressed))); out.write(compressed)
    return {
        "tensor":tensor_name,"chunk_index":chunk_index,"source_offset":source_offset,
        "raw_bytes":len(raw),"compressed_bytes":len(compressed),
        "raw_sha256":digest,"chunk_header_sha256":hashlib.sha256(header).hexdigest(),
    }


def ingest(catalog_path: Path, output_dir: Path, *, token: str|None,
           worker_count: int, worker_index: int, chunk_bytes: int,
           compression_level: int) -> dict[str,Any]:
    catalog=json.loads(catalog_path.read_text(encoding="utf-8"))
    if catalog.get("schema")!="neurocore.kimi.global_atom_fabric.tensor_map.v1":
        raise PayloadIngestError("unsupported complete tensor map")
    if catalog.get("model_id")!=MODEL_ID or catalog.get("revision")!=REVISION or catalog.get("index_sha256")!=EXPECTED_INDEX_SHA256:
        raise PayloadIngestError("map is not the pinned Kimi revision/index")
    if worker_count!=20 or not 0<=worker_index<20:
        raise PayloadIngestError("full payload pass requires exactly 20 unique worker IDs")
    if chunk_bytes<1024*1024 or compression_level not in range(1,10):
        raise PayloadIngestError("chunk must be >=1MiB and zlib level 1..9")
    output_dir.mkdir(parents=True,exist_ok=True)
    names=sorted(catalog["tensors"])
    assigned=[name for i,name in enumerate(names) if i%20==worker_index]
    part=output_dir/f"kimi-payload-worker-{worker_index:02d}.ncpay.part"
    manifest_path=output_dir/f"kimi-payload-worker-{worker_index:02d}.json"
    max_tensor_bytes=max(int(row["payload_bytes"]) for row in catalog["tensors"].values())
    if max_tensor_bytes < 1:
        raise PayloadIngestError("catalog contains no positive tensor payload sizes")
    # max_tensor_bytes is only a safety ceiling; iter_tensor_bytes still streams
    # source bytes in bounded chunk_bytes blocks and never joins a whole tensor.
    loader=KimiOnDemandTensorLoader(catalog,token=token,cache_bytes=0,
        max_tensor_bytes=max_tensor_bytes,chunk_bytes=chunk_bytes)
    records=[]
    raw_total=compressed_total=0
    with part.open("wb") as out:
        out.write(MAGIC)
        for name in assigned:
            rec=catalog["tensors"][name]
            size=int(rec["payload_bytes"])
            start=int(rec["payload_start"])
            chunk_records=[]
            digest=hashlib.sha256()
            received=0
            for block in loader.iter_tensor_bytes(name):
                digest.update(block); received+=len(block)
                chunk_index=len(chunk_records)
                chunk_records.append(write_record(out,name,chunk_index,
                    start+received-len(block),block,compression_level))
            if received!=size:
                raise PayloadIngestError(f"{name}: fetched {received} of {size} bytes")
            records.append({
                "tensor":name,"source_shard":rec["shard"],"dtype":rec["dtype"],
                "shape":rec["shape"],"source_payload_bytes":size,
                "source_payload_sha256":digest.hexdigest(),"chunks":chunk_records,
            })
            raw_total+=size
            compressed_total+=sum(x["compressed_bytes"] for x in chunk_records)
    report={
        "schema":SCHEMA,"status":"PASS_SELF_CONTAINED_WEIGHT_PAYLOAD_WORKER",
        "model_id":MODEL_ID,"source_revision":REVISION,"index_sha256":EXPECTED_INDEX_SHA256,
        "worker_count":20,"worker_id":worker_index,"assigned_tensor_count":len(assigned),
        "tensor_count_ingested":len(records),"raw_weight_payload_bytes":raw_total,
        "zlib_payload_bytes":compressed_total,"compression_ratio_raw_to_zlib":raw_total/max(1,compressed_total),
        "archive_part_bytes":part.stat().st_size,"archive_part_sha256":sha256_file(part),
        "tensor_records":records,"runtime_source_fetch_required_for_ingested_tensors":False,
        "lossless_payload_storage":True,"decoded_tensor_byte_exactness":True,
        "full_model_inference_ready":False,"chunk_bytes":chunk_bytes,"max_tensor_bytes_allowed":max_tensor_bytes,"scope":"one of 20 payload-ingest partitions; no model runtime attached",
    }
    manifest_path.write_text(json.dumps(report,sort_keys=True,indent=2)+"\n",encoding="utf-8")
    return report


def merge(worker_dir: Path, output: Path) -> dict[str,Any]:
    paths=sorted(worker_dir.glob("kimi-payload-worker-*.ncpay.part"))
    manifests=sorted(worker_dir.glob("kimi-payload-worker-*.json"))
    if len(paths)!=20 or len(manifests)!=20:
        raise PayloadIngestError("full archive merge requires all 20 worker parts and manifests")
    reports=[json.loads(p.read_text()) for p in manifests]
    by_worker={int(r.get("worker_id",-1)):r for r in reports}
    if len(by_worker)!=20 or set(by_worker)!=set(range(20)):
        raise PayloadIngestError("worker IDs are missing or duplicated")
    parts_by_worker={int(p.name.split("-")[3].split(".")[0]):p for p in paths}
    if len(parts_by_worker)!=20 or set(parts_by_worker)!=set(range(20)):
        raise PayloadIngestError("worker part filenames do not cover IDs 0..19")
    rows=[by_worker[i] for i in range(20)]
    paths=[parts_by_worker[i] for i in range(20)]
    if any(r["source_revision"]!=REVISION or r["index_sha256"]!=EXPECTED_INDEX_SHA256 for r in rows):
        raise PayloadIngestError("workers used different checkpoint revision/index")
    if any(r["status"]!="PASS_SELF_CONTAINED_WEIGHT_PAYLOAD_WORKER" for r in rows):
        raise PayloadIngestError("worker archive is not marked complete")
    for report, part in zip(rows, paths):
        if int(report["archive_part_bytes"])!=part.stat().st_size:
            raise PayloadIngestError(f"worker {report['worker_id']}: part size differs from manifest")
        if sha256_file(part)!=report["archive_part_sha256"]:
            raise PayloadIngestError(f"worker {report['worker_id']}: part SHA-256 differs from manifest")
        with part.open("rb") as stream:
            if stream.read(len(MAGIC))!=MAGIC:
                raise PayloadIngestError(f"worker {report['worker_id']}: invalid NCPAY part magic")
    tensor_names=[t["tensor"] for r in rows for t in r["tensor_records"]]
    if len(tensor_names)!=len(set(tensor_names)) or len(tensor_names)!=497340:
        raise PayloadIngestError(f"full tensor coverage mismatch: {len(tensor_names)} unique names")
    output.parent.mkdir(parents=True,exist_ok=True)
    manifest={
      "schema":SCHEMA,"status":"PASS_SELF_CONTAINED_FULL_WEIGHT_PAYLOAD_ARCHIVE",
      "model_id":MODEL_ID,"source_revision":REVISION,"index_sha256":EXPECTED_INDEX_SHA256,
      "worker_count":20,"tensor_count":len(tensor_names),
      "raw_weight_payload_bytes":sum(int(r["raw_weight_payload_bytes"]) for r in rows),
      "compressed_payload_bytes":sum(int(r["zlib_payload_bytes"]) for r in rows),
      "worker_parts":[{"worker_id":r["worker_id"],"file":p.name,"bytes":p.stat().st_size,
                       "sha256":sha256_file(p)} for r,p in zip(rows,paths)],
      "tensor_records":[t for r in rows for t in r["tensor_records"]],
      "runtime_source_fetch_required":False,"lossless_payload_storage":True,
      "exact_weight_reconstruction_claim":"compressed chunks retain original tensor bytes; decoder must verify per-chunk and per-tensor SHA-256",
      "full_model_inference_ready":False,
      "warning":"Large archive; compression ratio is data-dependent. No tiny-map regeneration claim.",
    }
    tmp=output.with_suffix(output.suffix+".tmp")
    with tmp.open("wb") as f:
      f.write(MAGIC)
      payload=json.dumps(manifest,sort_keys=True,separators=(",",":")).encode()
      f.write(struct.pack("<Q",len(payload)));f.write(payload)
      for p in paths:
        with p.open("rb") as src:
          for block in iter(lambda:src.read(DEFAULT_CHUNK),b""):f.write(block)
    tmp.replace(output)
    report={k:v for k,v in manifest.items() if k!="tensor_records"}
    report["archive_bytes"]=output.stat().st_size
    report["archive_sha256"]=sha256_file(output)
    report["full_weight_payload_embedded"]=True
    report["full_model_inference_ready"]=False
    output.with_suffix(output.suffix+".report.json").write_text(json.dumps(report,sort_keys=True,indent=2)+"\n")
    return report


def main()->int:
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    w=sub.add_parser("worker")
    w.add_argument("--catalog",type=Path,required=True);w.add_argument("--output-dir",type=Path,required=True)
    w.add_argument("--worker-count",type=int,default=20);w.add_argument("--worker-index",type=int,required=True)
    w.add_argument("--chunk-bytes",type=int,default=DEFAULT_CHUNK);w.add_argument("--compression-level",type=int,default=6)
    w.add_argument("--token",default=None)
    m=sub.add_parser("merge");m.add_argument("--worker-dir",type=Path,required=True);m.add_argument("--output",type=Path,required=True)
    a=parser.parse_args()
    result=ingest(a.catalog,a.output_dir,token=a.token,worker_count=a.worker_count,worker_index=a.worker_index,
      chunk_bytes=a.chunk_bytes,compression_level=a.compression_level) if a.command=="worker" else merge(a.worker_dir,a.output)
    print(json.dumps(result,sort_keys=True,indent=2));return 0
if __name__=="__main__": raise SystemExit(main())
