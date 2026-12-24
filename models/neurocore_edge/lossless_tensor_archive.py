#!/usr/bin/env python3
"""Per-tensor lossless checkpoint archive with byte-exact restore and SHA-256 checks.

Uses zlib only: no dtype conversion, quantization, pruning, or numerical change.
For safetensors files this archives each raw tensor payload separately and rebuilds
an equivalent safetensors shard with original tensor names, shapes, and dtypes.
"""
from __future__ import annotations
import argparse, hashlib, json, struct, zlib
from pathlib import Path
from typing import Any

SAFETENSORS_DTYPES = {
    "BOOL":1,"U8":1,"I8":1,"F8_E4M3":1,"F8_E5M2":1,"F8_E8M0":1,
    "U16":2,"I16":2,"F16":2,"BF16":2,"U32":4,"I32":4,"F32":4,
    "U64":8,"I64":8,"F64":8,
}
def sha256(data: bytes)->str: return hashlib.sha256(data).hexdigest()
def read_safetensors(path: Path):
    data=Path(path).read_bytes()
    if len(data)<8: raise ValueError("truncated safetensors header")
    header_len=struct.unpack("<Q",data[:8])[0]
    if header_len<=0 or header_len>len(data)-8: raise ValueError("invalid safetensors header length")
    header=json.loads(data[8:8+header_len].decode("utf-8"))
    payload=data[8+header_len:]
    tensors={}
    for name,meta in header.items():
        if name=="__metadata__": continue
        dtype=meta.get("dtype"); shape=meta.get("shape"); offsets=meta.get("data_offsets")
        if dtype not in SAFETENSORS_DTYPES or not isinstance(shape,list) or not isinstance(offsets,list) or len(offsets)!=2:
            raise ValueError(f"invalid tensor metadata: {name}")
        start,end=offsets
        if not isinstance(start,int) or not isinstance(end,int) or start<0 or end<start or end>len(payload):
            raise ValueError(f"invalid tensor offsets: {name}")
        expected=SAFETENSORS_DTYPES[dtype]
        count=1
        for dim in shape:
            if not isinstance(dim,int) or dim<0: raise ValueError(f"invalid tensor shape: {name}")
            count*=dim
        if count*expected!=end-start: raise ValueError(f"shape/dtype byte count mismatch: {name}")
        tensors[name]=(meta,payload[start:end])
    return header.get("__metadata__"),tensors
def pack_safetensors(metadata, tensors):
    header={}
    payload=bytearray()
    for name,(meta,raw) in tensors.items():
        header[name]={**meta,"data_offsets":[len(payload),len(payload)+len(raw)]}
        payload.extend(raw)
    if metadata is not None: header["__metadata__"]=metadata
    encoded=json.dumps(header,separators=(",",":"),ensure_ascii=False).encode("utf-8")
    padding=(-len(encoded))%8
    encoded+=b" "*padding
    return struct.pack("<Q",len(encoded))+encoded+bytes(payload)
def compress_shard(source:Path,output:Path,level:int=9):
    metadata,tensors=read_safetensors(source); output.mkdir(parents=True,exist_ok=True)
    records=[]
    for index,(name,(meta,raw)) in enumerate(tensors.items()):
        path=output/f"tensor-{index:06d}.zlib"
        packed=zlib.compress(raw,level)
        path.write_bytes(packed)
        records.append({"name":name,"dtype":meta["dtype"],"shape":meta["shape"],"original_bytes":len(raw),"compressed_bytes":len(packed),"sha256":sha256(raw),"archive_file":path.name})
    manifest={"schema":1,"codec":"zlib-lossless","source_name":source.name,"source_sha256":sha256(source.read_bytes()),"safetensors_metadata":metadata,"tensors":records}
    (output/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
    return manifest
def restore_shard(archive:Path,output:Path):
    manifest=json.loads((archive/"manifest.json").read_text(encoding="utf-8"))
    tensors={}
    for row in manifest["tensors"]:
        raw=zlib.decompress((archive/row["archive_file"]).read_bytes())
        if len(raw)!=row["original_bytes"] or sha256(raw)!=row["sha256"]: raise ValueError(f"tensor integrity mismatch: {row['name']}")
        tensors[row["name"]]=({"dtype":row["dtype"],"shape":row["shape"]},raw)
    restored=pack_safetensors(manifest.get("safetensors_metadata"),tensors)
    _,parsed=read_safetensors_bytes(restored)
    if set(parsed)!=set(tensors): raise ValueError("restored tensor names mismatch")
    output.parent.mkdir(parents=True,exist_ok=True); output.write_bytes(restored)
    return {"status":"LOSSLESS_RESTORED","tensors":len(tensors),"source_sha256":manifest["source_sha256"],"restored_sha256":sha256(restored),"byte_identical_shard":sha256(restored)==manifest["source_sha256"]}
def read_safetensors_bytes(data:bytes):
    import tempfile
    with tempfile.NamedTemporaryFile() as f:
        f.write(data); f.flush()
        return read_safetensors(Path(f.name))
def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="cmd",required=True)
    c=sub.add_parser("compress"); c.add_argument("source",type=Path); c.add_argument("archive",type=Path); c.add_argument("--level",type=int,choices=range(1,10),default=9)
    r=sub.add_parser("restore"); r.add_argument("archive",type=Path); r.add_argument("output",type=Path)
    a=p.parse_args()
    report=compress_shard(a.source,a.archive,a.level) if a.cmd=="compress" else restore_shard(a.archive,a.output)
    print(json.dumps(report,indent=2))
if __name__=="__main__": main()
