#!/usr/bin/env python3
"""Range-only remote Safetensors header probe; does not download model payloads."""
from __future__ import annotations
import argparse, json, re, urllib.error, urllib.request
from typing import Any

SHA_RE=re.compile(r"^[0-9a-f]{40}$")
MAX_HEADER=64*1024*1024

def fetch_range(url: str, start: int, end: int, token: str|None=None) -> bytes:
    headers={"Range":f"bytes={start}-{end}","User-Agent":"NeuroCore-Kimi-Checkpoint-Audit/1.0"}
    if token: headers["Authorization"]="Bearer "+token
    req=urllib.request.Request(url,headers=headers)
    with urllib.request.urlopen(req,timeout=60) as response:
        status = getattr(response, "status", None)
        if status is None:
            status = response.getcode()
        content_range = response.headers.get("Content-Range")
        expected_prefix = f"bytes {start}-{end}/"
        if status != 206 or not content_range or not content_range.startswith(expected_prefix):
            raise ValueError(
                "server did not honor exact HTTP Range request: "
                f"status={status}, Content-Range={content_range!r}, expected prefix={expected_prefix!r}"
            )
        data=response.read(end-start+1)
        if len(data)!=end-start+1:
            raise ValueError(f"range response truncated: expected {end-start+1}, got {len(data)}")
        return data

def probe_safetensors_header(url: str, token: str|None=None) -> dict[str,Any]:
    prefix=fetch_range(url,0,7,token)
    header_len=int.from_bytes(prefix,"little")
    if header_len<2 or header_len>MAX_HEADER:
        raise ValueError(f"unsafe/invalid Safetensors header length: {header_len}")
    raw=fetch_range(url,8,7+header_len,token)
    header=json.loads(raw.decode("utf-8").rstrip(" "))
    if not isinstance(header,dict): raise ValueError("Safetensors header must be JSON object")
    tensors={}
    for name,meta in header.items():
        if name=="__metadata__": continue
        if not isinstance(meta,dict) or not isinstance(meta.get("shape"),list) or not isinstance(meta.get("data_offsets"),list):
            raise ValueError(f"invalid tensor metadata for {name}")
        tensors[name]={"dtype":meta.get("dtype"),"shape":meta["shape"],"data_offsets":meta["data_offsets"]}
    return {"url":url,"header_bytes":header_len,"tensor_count":len(tensors),"tensors":tensors,
            "payload_downloaded":False,"note":"Only Safetensors header range fetched; no weight payload."}

def main()->int:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url",required=True,help="Pinned-revision URL to one .safetensors shard")
    p.add_argument("--revision",required=True)
    p.add_argument("--token",default=None)
    p.add_argument("--tensor-filter",default=None)
    p.add_argument("--output",default=None)
    a=p.parse_args()
    if not SHA_RE.fullmatch(a.revision): raise ValueError("revision must be immutable 40-char commit SHA")
    report=probe_safetensors_header(a.url,a.token)
    report["revision"]=a.revision
    if a.tensor_filter:
        report["tensors"]={k:v for k,v in report["tensors"].items() if a.tensor_filter in k}
        report["filtered_tensor_count"]=len(report["tensors"])
    text=json.dumps(report,indent=2,ensure_ascii=False)
    if a.output:
        with open(a.output,"w",encoding="utf-8") as f: f.write(text+"\\n")
    print(text)
    return 0
if __name__=="__main__": raise SystemExit(main())
