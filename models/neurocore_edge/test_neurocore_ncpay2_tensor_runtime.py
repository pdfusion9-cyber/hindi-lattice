import hashlib, json, math, struct, tempfile, unittest, zlib
from pathlib import Path
from neurocore_ncpay2_tensor_runtime import NCPAY2TensorRuntime, NCPAY2TensorRuntimeError
MAGIC=bytes((78,67,80,65,89,50,0,0))
SCHEMA="neurocore.kimi.self_contained_weight_payload.v2"
def record(name,index,offset,raw):
    c=zlib.compress(raw); h=json.dumps({"tensor":name,"chunk":index,"source_offset":offset,"raw_bytes":len(raw),"compressed_bytes":len(c),"raw_sha256":hashlib.sha256(raw).hexdigest(),"codec":"zlib"},sort_keys=True,separators=(",",":")).encode()
    b=struct.pack("<I",len(h))+h+struct.pack("<Q",len(c))+c
    return b,{"chunk_index":index,"source_offset":offset,"raw_bytes":len(raw),"compressed_bytes":len(c),"raw_sha256":hashlib.sha256(raw).hexdigest(),"chunk_header_sha256":hashlib.sha256(h).hexdigest(),"archive_offset":0,"record_bytes":len(b)}
def fixture(root):
    payloads={"x.weight_packed":bytes([0x22]*32),"x.weight_scale":bytes([127,127]),"native.vec":struct.pack("<2f",1.5,-2.0)}
    rows=[]; parts=[]
    for wid,(name,raw) in enumerate(payloads.items()):
        part=bytearray(MAGIC); chunks=[]
        for i,start in enumerate(range(0,len(raw),16)):
            b,ch=record(name,i,start,raw[start:start+16]); ch["archive_offset"]=len(part); part.extend(b); chunks.append(ch)
        rows.append({"tensor":name,"worker_id":wid,"source_shard":"fixture.safetensors","dtype":"U8" if name!="native.vec" else "F32","shape":[2] if name=="native.vec" else [len(raw)] if name!="x.weight_packed" else [2,16],"storage_kind":"native" if name=="native.vec" else "mxfp4_packed" if name.endswith("packed") else "mxfp4_e8m0_scale","source_payload_start":0,"source_payload_bytes":len(raw),"source_payload_sha256":hashlib.sha256(raw).hexdigest(),"chunks":chunks})
        parts.append(bytes(part))
    # The archive format requires all 20 worker slots, including idle workers.
    parts.extend([MAGIC + b"\\0" for _ in range(20-len(parts))])
    # Scale shape is [2,1] and packed U8 shape [2,16], both byte lengths reconcile.
    rows[1]["shape"]=[2,1]
    manifest={"schema":SCHEMA,"status":"PASS_SELF_CONTAINED_FULL_WEIGHT_PAYLOAD_ARCHIVE","model_id":"fixture","source_revision":"test","index_sha256":"a"*64,"worker_count":20,"tensor_count":3,"raw_weight_payload_bytes":sum(map(len,payloads.values())),"worker_parts":[{"worker_id":i,"file":f"worker-{i}.part","bytes":len(p),"sha256":hashlib.sha256(p).hexdigest(),"data_offset":sum(len(x) for x in parts[:i])} for i,p in enumerate(parts)],"tensor_records":rows}
    mb=json.dumps(manifest,sort_keys=True,separators=(",",":")).encode(); archive=root/"test.ncpay"
    archive.write_bytes(MAGIC+struct.pack("<Q",len(mb))+mb+b"".join(parts))
    return archive,payloads
class RuntimeTests(unittest.TestCase):
    def test_mxfp4_matvec_reads_archive_ranges_and_matches_expected(self):
        with tempfile.TemporaryDirectory() as d:
            archive,_=fixture(Path(d))
            with NCPAY2TensorRuntime(archive) as rt:
                self.assertEqual(rt.tensor_shape("x.weight_packed"),[2,32])
                self.assertEqual(rt.matvec("x.weight_packed",[1.0]*32),[32.0,32.0])
                self.assertEqual(rt.stats()["network_calls"],0)
                self.assertFalse(rt.stats()["full_tensor_materialization"])
    def test_native_vector_is_decoded_from_archive(self):
        with tempfile.TemporaryDirectory() as d:
            archive,_=fixture(Path(d))
            with NCPAY2TensorRuntime(archive) as rt:
                self.assertEqual(rt.native_vector("native.vec"),[1.5,-2.0])
    def test_rejects_bad_dtype_shape_payload_contract(self):
        with tempfile.TemporaryDirectory() as d:
            archive,_=fixture(Path(d))
            # Fixture has exact metadata; corrupt manifest metadata and expect constructor rejection.
            raw=archive.read_bytes()
            mlen=struct.unpack("<Q",raw[8:16])[0]
            manifest=json.loads(raw[16:16+mlen])
            manifest["tensor_records"][0]["dtype"]="BAD_DTYPE"
            bad=json.dumps(manifest,sort_keys=True,separators=(",",":")).encode()
            broken=Path(d)/"broken.ncpay"; broken.write_bytes(MAGIC+struct.pack("<Q",len(bad))+bad+raw[16+mlen:])
            with self.assertRaises(NCPAY2TensorRuntimeError): NCPAY2TensorRuntime(broken)

    def test_archive_backed_router_and_two_selected_experts_end_to_end(self):
        from neurocore_kimi_cpu_moe import KimiCpuMoERuntime, KimiLocalLayerKeys, KimiLocalMoEBlock
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            # Two experts, hidden=2, latent=2, intermediate=2; MXFP4 payload encodes 1.0.
            tensors={
              "layer.router": (struct.pack("<4f",1.0,0.0,0.0,1.0),"F32",[2,2],"native"),
              "layer.bias": (struct.pack("<2f",0.0,0.0),"F32",[2],"native"),
              "layer.latent_down": (struct.pack("<4f",1.0,0.0,0.0,1.0),"F32",[2,2],"native"),
              "layer.latent_up": (struct.pack("<4f",1.0,0.0,0.0,1.0),"F32",[2,2],"native"),
              "layer.norm": (struct.pack("<2f",1.0,1.0),"F32",[2],"native"),
            }
            for e in range(2):
                for role in ("gate","up","down"):
                    tensors[f"layer.experts.{e}.{role}.weight_packed"]=(bytes([0x11]*16),"U8",[1,16],"mxfp4_packed")
                    tensors[f"layer.experts.{e}.{role}.weight_scale"]=(bytes([127]),"U8",[1,1],"mxfp4_e8m0_scale")
            rows=[]; parts=[]
            for wid,(name,(raw,dtype,shape,storage)) in enumerate(tensors.items()):
                part=bytearray(MAGIC); chunks=[]
                for ci,off in enumerate(range(0,len(raw),16)):
                    b,ch=record(name,ci,off,raw[off:off+16]); ch["archive_offset"]=len(part); part.extend(b); chunks.append(ch)
                meta={"tensor":name,"worker_id":wid,"dtype":dtype,"shape":shape,"storage_kind":storage,
                      "source_payload_start":0,"source_payload_bytes":len(raw),"source_payload_sha256":hashlib.sha256(raw).hexdigest(),"chunks":chunks}
                if ".experts." in name:
                    meta.update({"role":"routed_expert","layer":0,"expert":int(name.split(".")[2])})
                rows.append(meta); parts.append(bytes(part))
            parts.extend([MAGIC+b"\0" for _ in range(20-len(parts))])
            manifest={"schema":SCHEMA,"status":"PASS_SELF_CONTAINED_FULL_WEIGHT_PAYLOAD_ARCHIVE","model_id":"tiny","source_revision":"test","index_sha256":"a"*64,"worker_count":20,"tensor_count":len(rows),"raw_weight_payload_bytes":sum(len(x[0]) for x in tensors.values()),"worker_parts":[{"worker_id":i,"file":f"w{i}","bytes":len(p),"sha256":hashlib.sha256(p).hexdigest(),"data_offset":sum(len(x) for x in parts[:i])} for i,p in enumerate(parts)],"tensor_records":rows}
            mb=json.dumps(manifest,sort_keys=True,separators=(",",":")).encode(); archive=root/"moe.ncpay"
            archive.write_bytes(MAGIC+struct.pack("<Q",len(mb))+mb+b"".join(parts))
            with NCPAY2TensorRuntime(archive,cache_bytes=4096) as rt:
                experts={}
                for e in range(2):
                    prefix=f"layer.experts.{e}"
                    experts[e]=__import__("neurocore_kimi_cpu_moe").KimiExpertTensorKeys(
                        f"{prefix}.gate.weight_packed",f"{prefix}.up.weight_packed",f"{prefix}.down.weight_packed")
                er=KimiCpuMoERuntime(rt,experts,top_k=2)
                keys=KimiLocalLayerKeys("layer.router","layer.bias","layer.latent_down","layer.latent_up","layer.norm")
                block=KimiLocalMoEBlock(rt,er,keys,layer_index=0,num_experts=2,top_k=2,hidden_size=2,routed_hidden_size=2,moe_intermediate_size=1,latent_moe_use_norm=True)
                result=block.forward([1.0,2.0])
                self.assertEqual(result["status"],"PASS_KIMI_LOCAL_ROUTER_LATENT_MOE_CPU")
                self.assertEqual(result["routing"]["expert_ids"],[0,1])
                self.assertEqual(len(result["output"]),2)
                self.assertTrue(all(math.isfinite(x) for x in result["output"]))
                self.assertTrue(result["safety"]["router_logits_computed_from_local_mapped_weights"])
                self.assertGreater(rt.stats()["payload_bytes_read"],0)

if __name__=="__main__": unittest.main()
