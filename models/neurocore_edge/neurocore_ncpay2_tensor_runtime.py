#!/usr/bin/env python3
"""Chunk-authenticated NCPAY2-backed tensor runtime (no network/full tensor copies)."""
from __future__ import annotations
import math, struct
from pathlib import Path
from typing import Sequence
try:
    from neurocore_ncpay2_mobile import NCPAY2Reader, NCPAY2Error
    from kimi_mxfp4_decoder import decode_mxfp4_group
except ImportError:
    from .neurocore_ncpay2_mobile import NCPAY2Reader, NCPAY2Error
    from .kimi_mxfp4_decoder import decode_mxfp4_group

WIDTH={"U8":1,"I8":1,"BOOL":1,"U16":2,"I16":2,"F16":2,"BF16":2,"U32":4,"I32":4,"F32":4,"U64":8,"I64":8,"F64":8}
class NCPAY2TensorRuntimeError(RuntimeError): pass

class NCPAY2TensorRuntime:
    """Adapter implementing tensor_shape/matvec plus native tensor helpers."""
    def __init__(self, archive: Path|str, *, max_output_elements=1000000, cache_bytes=8*1024*1024):
        if type(max_output_elements) is not int or max_output_elements<1: raise ValueError("max_output_elements must be positive")
        if type(cache_bytes) is not int or cache_bytes<0: raise ValueError("cache_bytes must be nonnegative")
        self.reader=NCPAY2Reader(Path(archive)); self.records=self.reader.tensors; self.max_output_elements=max_output_elements
        self.cache_bytes=cache_bytes; self._chunk_cache={}; self._cache_size=0
        self.bytes_read=self.range_reads=self.decoded_values=0
        try:
            self._validate_records()
        except Exception:
            self.reader.close()
            raise
    def _validate_records(self):
        for name,r in self.records.items():
            try: dtype,shape,n=r["dtype"],r["shape"],int(r["source_payload_bytes"])
            except Exception as e: raise NCPAY2TensorRuntimeError(f"{name}: missing tensor metadata") from e
            if dtype not in WIDTH or not isinstance(shape,list) or not shape or any(type(x)!=int or x<=0 for x in shape) or math.prod(shape)*WIDTH[dtype]!=n:
                raise NCPAY2TensorRuntimeError(f"{name}: dtype/shape/payload byte count mismatch")
            if r.get("storage_kind","native") not in {"native","mxfp4_packed","mxfp4_e8m0_scale"}: raise NCPAY2TensorRuntimeError(f"{name}: unsupported storage kind")
    def _r(self,name):
        if name not in self.records: raise KeyError(name)
        return self.records[name]
    def _range(self,name,start,size):
        r=self._r(name); total=int(r["source_payload_bytes"])
        if type(start)!=int or type(size)!=int or start<0 or size<=0 or start+size>total: raise NCPAY2TensorRuntimeError(f"{name}: range outside tensor")
        r=self._r(name); chunk_size=0; chunk_index=-1
        for i,ch in enumerate(r.get("chunks",[])):
            n=int(ch["raw_bytes"])
            if chunk_size<=start<chunk_size+n:
                chunk_index=i; break
            chunk_size+=n
        if chunk_index<0: raise NCPAY2TensorRuntimeError(f"{name}: byte range not indexed")
        key=(name,chunk_index); cached=self._chunk_cache.get(key)
        if cached is None:
            ch=r["chunks"][chunk_index]
            try: cached=self.reader.read_tensor_range(name,chunk_size,int(ch["raw_bytes"]))
            except NCPAY2Error as e: raise NCPAY2TensorRuntimeError(str(e)) from e
            self.bytes_read+=len(cached)
            if self.cache_bytes and len(cached)<=self.cache_bytes:
                while self._cache_size+len(cached)>self.cache_bytes and self._chunk_cache:
                    first=next(iter(self._chunk_cache)); self._cache_size-=len(self._chunk_cache.pop(first))
                self._chunk_cache[key]=cached; self._cache_size+=len(cached)
        self.range_reads+=1
        local=start-chunk_size
        if local+size<=len(cached): return cached[local:local+size]
        # A request crossing chunks falls back to the reader's validated range path.
        try: b=self.reader.read_tensor_range(name,start,size)
        except NCPAY2Error as e: raise NCPAY2TensorRuntimeError(str(e)) from e
        self.bytes_read+=len(b); return b
    def tensor_shape(self,name):
        r=self._r(name); s=r["shape"]
        if r.get("storage_kind")!="mxfp4_packed" or len(s)<2 or s[-1]%16: raise NCPAY2TensorRuntimeError(f"{name}: invalid MXFP4 packed tensor")
        scale=self._r(name[:-len(".weight_packed")]+".weight_scale") if name.endswith(".weight_packed") else None
        if scale.get("storage_kind")!="mxfp4_e8m0_scale" or scale.get("shape")!=s[:-1]+[s[-1]//16]: raise NCPAY2TensorRuntimeError(f"{name}: packed/scale geometry mismatch")
        return s[:-1]+[s[-1]*2]
    def matvec(self,name,vector):
        shape=self.tensor_shape(name); rows,cols=math.prod(shape[:-1]),shape[-1]
        if rows>self.max_output_elements or len(vector)!=cols: raise NCPAY2TensorRuntimeError("matvec dimensions or output limit mismatch")
        v=[]
        for x in vector:
            if isinstance(x,bool) or not isinstance(x,(int,float)) or not math.isfinite(float(x)): raise ValueError("vector must be finite numeric")
            v.append(float(x))
        p=self._r(name); sn=name[:-len(".weight_packed")]+".weight_scale"; s=self._r(sn); rb=p["shape"][-1]; groups=rb//16; out=[]
        for row in range(rows):
            pb=self._range(name,row*rb,rb); sb=self._range(sn,row*groups,groups); total=0.0; col=0
            for i,code in enumerate(sb):
                values=decode_mxfp4_group(pb[i*16:(i+1)*16],code); self.decoded_values+=len(values)
                for w in values: total+=w*v[col]; col+=1
            out.append(total)
        if any(not math.isfinite(x) for x in out): raise NCPAY2TensorRuntimeError("non-finite matvec")
        return out
    def native_tensor_shape(self,name):
        r=self._r(name)
        if r.get("storage_kind","native")!="native": raise NCPAY2TensorRuntimeError("expected native tensor")
        return list(r["shape"])
    def read_native_bytes(self,name,offset,length):
        if self._r(name).get("storage_kind","native")!="native": raise NCPAY2TensorRuntimeError("expected native tensor")
        return self._range(name,offset,length)
    def _decode(self,raw,dtype):
        if dtype=="BF16":
            if len(raw)%2: raise NCPAY2TensorRuntimeError("unaligned BF16")
            return [struct.unpack("<f",struct.pack("<I",x<<16))[0] for x in struct.unpack("<"+"H"*(len(raw)//2),raw)]
        fm={"F16":"e","F32":"f","F64":"d","I8":"b","U8":"B","I16":"h","U16":"H","I32":"i","U32":"I","I64":"q","U64":"Q"}
        if dtype not in fm: raise NCPAY2TensorRuntimeError(f"unsupported native dtype {dtype}")
        return [float(x) for x in struct.unpack("<"+fm[dtype]*(len(raw)//WIDTH[dtype]),raw)]
    def native_vector(self,name):
        r=self._r(name); shape=self.native_tensor_shape(name)
        if len(shape)!=1 or shape[0]>self.max_output_elements: raise NCPAY2TensorRuntimeError("native_vector requires bounded rank-1 tensor")
        vals=self._decode(self._range(name,0,int(r["source_payload_bytes"])),r["dtype"])
        if any(not math.isfinite(x) for x in vals): raise NCPAY2TensorRuntimeError("non-finite native vector")
        return vals
    def native_matvec(self,name,vector):
        r=self._r(name); shape=self.native_tensor_shape(name)
        if len(shape)!=2 or len(vector)!=shape[1] or shape[0]>self.max_output_elements: raise NCPAY2TensorRuntimeError("native matvec shape mismatch")
        rows,cols=shape; width=WIDTH[r["dtype"]]; out=[]
        for i in range(rows):
            vals=self._decode(self._range(name,i*cols*width,cols*width),r["dtype"])
            out.append(math.fsum(float(a)*float(b) for a,b in zip(vals,vector)))
        if any(not math.isfinite(x) for x in out): raise NCPAY2TensorRuntimeError("non-finite native matvec")
        return out
    def stats(self):
        return {"status":"NCPAY2_ARCHIVE_BACKED_TENSOR_RUNTIME","network_calls":0,"full_tensor_materialization":False,"payload_bytes_read":self.bytes_read,"range_reads":self.range_reads,"decoded_values":self.decoded_values,"tensor_count":len(self.records)}
    def close(self): self.reader.close()
    def __enter__(self): return self
    def __exit__(self,*_): self.close()
