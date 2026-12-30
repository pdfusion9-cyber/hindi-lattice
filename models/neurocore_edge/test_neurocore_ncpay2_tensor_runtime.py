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
        from neurocore_kimi_cpu_moe import (
            KimiCpuMoERuntime, KimiLocalLayerKeys, KimiLocalMoEBlock,
        )

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            hidden = 32

            def f32(values):
                return struct.pack("<" + "f" * len(values), *values)

            router = [0.0] * (2 * hidden)
            router[0] = 1.0
            router[hidden + 1] = 1.0
            identity = [
                1.0 if row == col else 0.0
                for row in range(hidden) for col in range(hidden)
            ]
            tensors = {
                "layer.router": (f32(router), "F32", [2, hidden], "native", "router"),
                "layer.bias": (f32([0.0, 0.0]), "F32", [2], "native", "router"),
                "layer.latent_down": (f32(identity), "F32", [hidden, hidden], "native", "routed_latent"),
                "layer.latent_up": (f32(identity), "F32", [hidden, hidden], "native", "routed_latent"),
                "layer.norm": (f32([1.0] * hidden), "F32", [hidden], "native", "routed_latent"),
            }

            # One MXFP4 group stores 32 logical values (16 packed bytes) per row.
            packed = bytes([0x11] * (hidden * 16))
            scales = bytes([127] * hidden)
            for expert_id in range(2):
                for role in ("w1", "w3", "w2"):
                    base = f"layer.experts.{expert_id}.{role}"
                    tensors[f"{base}.weight_packed"] = (
                        packed, "U8", [hidden, 16], "mxfp4_packed", "routed_expert",
                    )
                    tensors[f"{base}.weight_scale"] = (
                        scales, "U8", [hidden, 1], "mxfp4_e8m0_scale", "routed_expert",
                    )

            rows = []
            parts = []
            for worker_id, (name, spec) in enumerate(tensors.items()):
                raw, dtype, shape, storage, role = spec
                part = bytearray(MAGIC)
                blob, chunk = record(name, 0, 0, raw)
                chunk["archive_offset"] = len(part)
                part.extend(blob)
                row = {
                    "tensor": name,
                    "name": name,
                    "worker_id": worker_id,
                    "dtype": dtype,
                    "shape": shape,
                    "storage_kind": storage,
                    "role": role,
                    "layer": 0,
                    "source_payload_start": 0,
                    "source_payload_bytes": len(raw),
                    "source_payload_sha256": hashlib.sha256(raw).hexdigest(),
                    "chunks": [chunk],
                }
                if role == "routed_expert":
                    row["expert"] = int(name.split(".")[2])
                rows.append(row)
                parts.append(bytes(part))

            parts.extend([MAGIC + b"\\0" for _ in range(20 - len(parts))])
            worker_parts = []
            offset = 0
            for worker_id, part in enumerate(parts):
                worker_parts.append({
                    "worker_id": worker_id,
                    "file": f"worker-{worker_id}.part",
                    "bytes": len(part),
                    "sha256": hashlib.sha256(part).hexdigest(),
                    "data_offset": offset,
                })
                offset += len(part)

            manifest = {
                "schema": SCHEMA,
                "status": "PASS_SELF_CONTAINED_FULL_WEIGHT_PAYLOAD_ARCHIVE",
                "model_id": "tiny-kimi-moe",
                "source_revision": "test",
                "index_sha256": "a" * 64,
                "worker_count": 20,
                "tensor_count": len(rows),
                "raw_weight_payload_bytes": sum(len(spec[0]) for spec in tensors.values()),
                "worker_parts": worker_parts,
                "tensor_records": rows,
            }
            manifest_bytes = json.dumps(
                manifest, sort_keys=True, separators=(",", ":")
            ).encode()
            archive = root / "moe.ncpay"
            archive.write_bytes(
                MAGIC + struct.pack("<Q", len(manifest_bytes))
                + manifest_bytes + b"".join(parts)
            )

            with NCPAY2TensorRuntime(archive, cache_bytes=65536) as rt:
                catalog = {"tensors": {row["tensor"]: row for row in rows}}
                expert_runtime = KimiCpuMoERuntime.from_tensor_catalog(
                    rt, catalog, layer_index=0, expert_ids=[0, 1], top_k=2,
                )
                keys = KimiLocalLayerKeys(
                    "layer.router", "layer.bias", "layer.latent_down",
                    "layer.latent_up", "layer.norm",
                )
                block = KimiLocalMoEBlock(
                    rt, expert_runtime, keys,
                    layer_index=0, num_experts=2, top_k=2,
                    hidden_size=hidden, routed_hidden_size=hidden,
                    moe_intermediate_size=hidden, latent_moe_use_norm=True,
                )
                hidden_states = [1.0, 0.5] + [0.0] * (hidden - 2)
                result = block.forward(hidden_states)

                self.assertEqual(
                    result["status"], "PASS_KIMI_LOCAL_ROUTER_LATENT_MOE_CPU"
                )
                self.assertEqual(result["routing"]["expert_ids"], [0, 1])
                self.assertEqual(len(result["output"]), hidden)
                self.assertTrue(all(math.isfinite(x) for x in result["output"]))
                self.assertTrue(
                    result["safety"]["router_logits_computed_from_local_mapped_weights"]
                )
                self.assertTrue(result["safety"]["expert_weights_read_on_demand"])
                self.assertEqual(rt.stats()["network_calls"], 0)
                self.assertGreater(rt.stats()["payload_bytes_read"], 0)


    def test_partial_expert_map_for_896_expert_layer_and_missing_selection_guard(self):
        from neurocore_kimi_cpu_moe import (
            ExpertTensorKeys, KimiCpuMoERuntime, KimiLocalLayerKeys,
            KimiLocalMoEBlock, MoERuntimeError,
        )

        class StubRuntime:
            def native_tensor_shape(self, name):
                shapes = {
                    "router": [896, 32],
                    "bias": [896],
                    "latent_down": [32, 32],
                    "latent_up": [32, 32],
                    "norm": [32],
                }
                return shapes[name]

            def tensor_shape(self, name):
                return [32, 32]

            def native_matvec(self, name, vector):
                if name == "router":
                    return [0.0] * 896
                return [1.0] * 32

            def native_vector(self, name):
                return [0.0] * 896 if name == "bias" else [1.0] * 32

            def matvec(self, name, vector):
                return [1.0] * 32

        runtime = StubRuntime()
        keys = KimiLocalLayerKeys(
            "router", "bias", "latent_down", "latent_up", "norm",
        )
        mapped = {
            0: ExpertTensorKeys("e0.gate", "e0.up", "e0.down"),
            1: ExpertTensorKeys("e1.gate", "e1.up", "e1.down"),
        }
        expert_runtime = KimiCpuMoERuntime(runtime, mapped, top_k=2)
        block = KimiLocalMoEBlock(
            runtime, expert_runtime, keys,
            layer_index=1, num_experts=896, top_k=2,
            hidden_size=32, routed_hidden_size=32,
            moe_intermediate_size=32, latent_moe_use_norm=True,
            allow_partial_experts=True,
        )
        result = block.forward([1.0] * 32)
        self.assertEqual(result["routing"]["expert_ids"], [0, 1])
        self.assertEqual(len(result["output"]), 32)
        self.assertTrue(all(math.isfinite(x) for x in result["output"]))

        absent = KimiCpuMoERuntime(
            runtime,
            {
                2: ExpertTensorKeys("e2.gate", "e2.up", "e2.down"),
                3: ExpertTensorKeys("e3.gate", "e3.up", "e3.down"),
            },
            top_k=2,
        )
        guarded = KimiLocalMoEBlock(
            runtime, absent, keys,
            layer_index=1, num_experts=896, top_k=2,
            hidden_size=32, routed_hidden_size=32,
            moe_intermediate_size=32, latent_moe_use_norm=True,
            allow_partial_experts=True,
        )
        with self.assertRaisesRegex(MoERuntimeError, "absent from the partial"):
            guarded.forward([1.0] * 32)

        with self.assertRaisesRegex(MoERuntimeError, "expected all expert IDs"):
            KimiLocalMoEBlock(
                runtime, expert_runtime, keys,
                layer_index=1, num_experts=896, top_k=2,
                hidden_size=32, routed_hidden_size=32,
                moe_intermediate_size=32, latent_moe_use_norm=True,
            )

if __name__=="__main__": unittest.main()
