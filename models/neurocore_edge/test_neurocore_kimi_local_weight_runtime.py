from __future__ import annotations
import hashlib
import json
import math
import struct
import tempfile
import unittest
from pathlib import Path

from neurocore_kimi_local_weight_runtime import (
    LocalOnlyKimiRuntime, LocalSparseTensorPayloadRuntime, LocalWeightError, LocalWeightUnavailable,
    MODEL_ID, REVISION, INDEX_SHA256,
)

def make_shard(path: Path, packed: bytes, scale: bytes, native: bytes = b"\x01\x02",
               native_dtype: str = "U8", native_shape: list[int] | None = None):
    header = {
        "model.layers.0.experts.7.w1.weight_packed": {
            "dtype": "U8", "shape": [2, 16], "data_offsets": [0, len(packed)]
        },
        "model.layers.0.experts.7.w1.weight_scale": {
            "dtype": "U8", "shape": [2, 1], "data_offsets": [len(packed), len(packed)+len(scale)]
        },
        "model.layers.0.input_layernorm.weight": {
            "dtype": native_dtype, "shape": native_shape or [len(native)],
            "data_offsets": [len(packed)+len(scale), len(packed)+len(scale)+len(native)]
        },
    }
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * ((8 - len(raw) % 8) % 8)
    prefix = len(raw).to_bytes(8, "little")
    payload = packed + scale + native
    path.write_bytes(prefix + raw + payload)
    data_start = 8 + len(raw)
    shard_name = path.name
    catalog = {
        "schema": "neurocore.kimi.global_atom_fabric.tensor_map.v1",
        "model_id": MODEL_ID, "revision": REVISION, "index_sha256": INDEX_SHA256,
        "tensor_count": 3, "shard_count": 1,
        "indexed_payload_bytes": len(payload),
        "shards": {shard_name: {
            "data_start": data_start, "shard_size": data_start+len(payload),
            "tensor_count": 3, "payload_bytes": len(payload),
            "header_sha256": hashlib.sha256(prefix+raw).hexdigest()
        }},
        "tensors": {}
    }
    for key, item in header.items():
        start, end = item["data_offsets"]
        kind = ("mxfp4_packed" if key.endswith(".weight_packed")
                else "mxfp4_e8m0_scale" if key.endswith(".weight_scale") else "native")
        catalog["tensors"][key] = {
            "name": key, "shard": shard_name, "data_offsets": [start, end],
            "payload_start": data_start+start, "payload_end": data_start+end,
            "payload_bytes": end-start, "dtype": item["dtype"], "shape": item["shape"],
            "role": "routed_expert" if "experts.7" in key else "normalization",
            "storage_kind": kind, "layer": 0, "expert": 7 if "experts.7" in key else None,
            "shared_expert": None,
        }
    return catalog, shard_name

class LocalOnlyRuntimeTests(unittest.TestCase):
    def test_local_decode_and_matvec_exact_for_fixture(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/"model.safetensors"
            # Two rows, 32 values each; all nibbles encode +1 and scale 127 = 1.
            packed = bytes([0x22]*32)
            scales = bytes([127,127])
            catalog, name = make_shard(path, packed, scales)
            runtime = LocalOnlyKimiRuntime(catalog, {name:path})
            vector = [1.0]*32
            result = runtime.matvec("model.layers.0.experts.7.w1.weight_packed", vector)
            self.assertEqual(result, [32.0,32.0])
            self.assertEqual(runtime.tensor_shape("model.layers.0.experts.7.w1.weight_packed"), [2,32])
            stats = runtime.stats()
            self.assertEqual(stats["network_calls"], 0)
            self.assertEqual(stats["weight_bytes_written"], 0)
            self.assertEqual(stats["cache_bytes"], 0)
            self.assertEqual(stats["decoded_values_generated"], 64)

    def test_missing_local_shard_fails_without_network_fallback(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/"model.safetensors"
            catalog, name = make_shard(path, bytes(32), bytes([127,127]))
            path.unlink()
            runtime = LocalOnlyKimiRuntime(catalog, {name:path})
            with self.assertRaisesRegex(LocalWeightUnavailable, "network fallback is disabled"):
                runtime.matvec("model.layers.0.experts.7.w1.weight_packed", [0.0]*32)
            self.assertEqual(runtime.stats()["network_calls"], 0)

    def test_tampered_local_header_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/"model.safetensors"
            catalog, name = make_shard(path, bytes(32), bytes([127,127]))
            raw = bytearray(path.read_bytes())
            raw[8] ^= 1
            path.write_bytes(raw)
            runtime = LocalOnlyKimiRuntime(catalog, {name:path})
            with self.assertRaisesRegex(LocalWeightError, "header verification failed"):
                runtime.matvec("model.layers.0.experts.7.w1.weight_packed", [0.0]*32)

    def test_out_of_bounds_groups_and_wrong_vector_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/"model.safetensors"
            catalog, name = make_shard(path, bytes(32), bytes([127,127]))
            runtime = LocalOnlyKimiRuntime(catalog, {name:path})
            key = "model.layers.0.experts.7.w1.weight_packed"
            with self.assertRaises(LocalWeightError):
                list(runtime.iter_mxfp4_groups(key, 0, 1, 1))
            with self.assertRaisesRegex(ValueError, "input vector length"):
                runtime.matvec(key, [0.0]*31)

    def test_native_bf16_router_matrix_cpu_matvec(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/"model.safetensors"
            # Native matrix [[1,2],[3,4]] in little-endian BF16.
            bf16 = b"".join(value.to_bytes(2, "little")
                            for value in [0x3f80, 0x4000, 0x4040, 0x4080])
            catalog, name = make_shard(
                path, bytes(32), bytes([127,127]), native=bf16,
                native_dtype="BF16", native_shape=[2,2],
            )
            native_key = "model.layers.0.input_layernorm.weight"
            runtime = LocalOnlyKimiRuntime(catalog, {name:path})
            # The fixture bytes encode BF16 values [1,2,3,4].
            result = runtime.native_matvec(native_key, [1.0,1.0])
            self.assertEqual(result, [3.0,7.0])

    def test_map_revision_and_index_hash_are_pinned(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/"model.safetensors"
            catalog, name = make_shard(path, bytes(32), bytes([127,127]))
            catalog["revision"] = "main"
            with self.assertRaisesRegex(LocalWeightError, "pinned source revision"):
                LocalOnlyKimiRuntime(catalog, {name:path})
            catalog["revision"] = REVISION
            catalog["index_sha256"] = "0"*64
            with self.assertRaisesRegex(LocalWeightError, "index SHA-256"):
                LocalOnlyKimiRuntime(catalog, {name:path})

    def test_sparse_payload_runtime_verifies_header_and_native_tensor(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); shard='model-00001-of-000096.safetensors'
            tensor='layer.1.block_sparse_moe.gate.e_score_correction_bias'
            payload=struct.pack('<2f',0.25,-0.5)
            obj={tensor:{'dtype':'F32','shape':[2],'data_offsets':[0,len(payload)]}}
            raw=json.dumps(obj,separators=(',',':')).encode(); raw+=b' '*((8-len(raw)%8)%8)
            header=len(raw).to_bytes(8,'little')+raw
            (root/'headers').mkdir(); (root/'payloads').mkdir()
            (root/'headers'/'h').write_bytes(header); (root/'payloads'/'p').write_bytes(payload)
            catalog={'schema':'neurocore.kimi.global_atom_fabric.tensor_map.v1','model_id':'moonshotai/Kimi-K3.1-Pro',
              'revision':'c51ef0766d2cef8b78c972f97710245f9866c939',
              'index_sha256':'6500b553254ae3955e19bbf93d8cf3eee17101df4430493b33ce44d8ea1e2925',
              'tensor_count':1,'shard_count':1,
              'shards':{shard:{'data_start':len(header),'shard_size':len(header)+len(payload),'header_sha256':hashlib.sha256(header).hexdigest()}},
              'tensors':{tensor:{'name':tensor,'shard':shard,'data_offsets':[0,len(payload)],'payload_start':len(header),
                'payload_end':len(header)+len(payload),'payload_bytes':len(payload),'dtype':'F32','shape':[2],
                'role':'router','storage_kind':'native','layer':1,'expert':None}}}
            # An unrelated shard in the full-model catalog must not require a
            # header download for this one-tensor sparse runtime.
            catalog['shards']['model-00002-of-000096.safetensors']={
                'data_start':8,'shard_size':8,'header_sha256':'0'*64
            }
            catalog['shard_count']=2
            manifest={tensor:{'file':'p','bytes':len(payload),'sha256':hashlib.sha256(payload).hexdigest()}}
            rt=LocalSparseTensorPayloadRuntime(catalog,manifest,root/'payloads',{shard:root/'headers'/'h'})
            self.assertEqual(rt.native_vector(tensor),[0.25,-0.5]); self.assertEqual(rt.stats()['network_calls_by_runtime'],0)
            with self.assertRaisesRegex(LocalWeightUnavailable,'verified local header file is missing'):
                LocalSparseTensorPayloadRuntime(catalog,manifest,root/'payloads',{})
    def test_sparse_payload_runtime_rejects_bad_payload_digest(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); shard='model-00001-of-000096.safetensors'; tensor='layer.1.block_sparse_moe.gate.e_score_correction_bias'
            payload=struct.pack('<2f',0.25,-0.5); obj={tensor:{'dtype':'F32','shape':[2],'data_offsets':[0,len(payload)]}}
            raw=json.dumps(obj,separators=(',',':')).encode(); raw+=b' '*((8-len(raw)%8)%8); header=len(raw).to_bytes(8,'little')+raw
            (root/'headers').mkdir(); (root/'payloads').mkdir(); (root/'headers'/'h').write_bytes(header); (root/'payloads'/'p').write_bytes(payload)
            catalog={'schema':'neurocore.kimi.global_atom_fabric.tensor_map.v1','model_id':'moonshotai/Kimi-K3.1-Pro','revision':'c51ef0766d2cef8b78c972f97710245f9866c939','index_sha256':'6500b553254ae3955e19bbf93d8cf3eee17101df4430493b33ce44d8ea1e2925','tensor_count':1,'shard_count':1,'shards':{shard:{'data_start':len(header),'shard_size':len(header)+len(payload),'header_sha256':hashlib.sha256(header).hexdigest()}},'tensors':{tensor:{'name':tensor,'shard':shard,'data_offsets':[0,len(payload)],'payload_start':len(header),'payload_end':len(header)+len(payload),'payload_bytes':len(payload),'dtype':'F32','shape':[2],'role':'router','storage_kind':'native','layer':1,'expert':None}}}
            rt=LocalSparseTensorPayloadRuntime(catalog,{tensor:{'file':'p','bytes':len(payload),'sha256':'0'*64}},root/'payloads',{shard:root/'headers'/'h'})
            with self.assertRaisesRegex(LocalWeightError,'SHA-256 mismatch'): rt.native_vector(tensor)
if __name__ == "__main__":
    unittest.main()
