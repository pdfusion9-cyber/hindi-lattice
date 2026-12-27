#!/usr/bin/env python3
"""Explicit network-side range ingest; never imported by the local inference runtime."""
from __future__ import annotations
import hashlib
import os
from pathlib import Path
from typing import Any
import requests

try:
    from neurocore_kimi_local_weight_runtime import (
        MODEL_ID, REVISION, INDEX_SHA256, LocalWeightError, LocalWeightUnavailable,
    )
except ImportError:
    from .neurocore_kimi_local_weight_runtime import (
        MODEL_ID, REVISION, INDEX_SHA256, LocalWeightError, LocalWeightUnavailable,
    )

class SparseTensorRangeIngestor:
    """Fetch exact pinned Safetensors tensor ranges into a sparse local cache."""
    def __init__(self,catalog:dict[str,Any],payload_root:Path|str,*,token:str|None=None,session:Any=None):
        if catalog.get('model_id')!=MODEL_ID or catalog.get('revision')!=REVISION or catalog.get('index_sha256')!=INDEX_SHA256: raise LocalWeightError('ingestor catalog source pin mismatch')
        self.catalog=catalog; self.root=Path(payload_root).resolve(); self.token=token; self.session=session
    def fetch_tensor(self,tensor_name:str)->dict[str,Any]:
        record=self.catalog.get('tensors',{}).get(tensor_name)
        if not isinstance(record,dict): raise KeyError('tensor absent from pinned catalog: '+tensor_name)
        shard_name=record['shard']; shard=self.catalog['shards'][shard_name]; start=int(record['payload_start']); end=int(record['payload_end']); total=int(shard['shard_size'])
        if start<0 or end<=start or end>total or end-start!=int(record['payload_bytes']): raise LocalWeightError('tensor payload range does not reconcile with catalog')
        headers={'Range':f'bytes={start}-{end-1}','Accept-Encoding':'identity','User-Agent':'NeuroCore-SparseTensorRange/1.0'}
        if self.token: headers['Authorization']='Bearer '+self.token
        import requests
        client=self.session or requests
        response=client.get(f'https://huggingface.co/{MODEL_ID}/resolve/{REVISION}/{shard_name}',headers=headers,timeout=(20,180),stream=True)
        try:
            if response.status_code!=206: raise LocalWeightUnavailable(f'{shard_name}: range status {response.status_code}; full shard fallback refused')
            if response.headers.get('Content-Range')!=f'bytes {start}-{end-1}/{total}': raise LocalWeightError('range Content-Range mismatch')
            raw=response.raw.read(end-start+1)
            if len(raw)!=end-start: raise LocalWeightError('range response truncated/oversized')
        finally: response.close()
        digest=hashlib.sha256(raw).hexdigest(); safe=hashlib.sha256(tensor_name.encode()).hexdigest()[:32]+'.bin'
        destination=self.root/'payloads'/safe; destination.parent.mkdir(parents=True,exist_ok=True); temporary=destination.with_suffix('.part'); temporary.write_bytes(raw); os.replace(temporary,destination)
        return {'file':'payloads/'+safe,'bytes':len(raw),'sha256':digest,'tensor_key':tensor_name,'source_shard':shard_name,'source_range':[start,end],'source_revision':REVISION,'index_sha256':INDEX_SHA256}

