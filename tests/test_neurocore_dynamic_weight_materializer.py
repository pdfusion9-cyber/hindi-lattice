import gzip
import hashlib
import json
import math
import sqlite3
import struct
import zlib
import tempfile
import unittest
from pathlib import Path

from neurocore_dynamic_weight_materializer import (
    MODEL_ID, REVISION, INDEX_SHA256, ParameterMapResolver,
    SourcePayloadReader, DynamicWeightMaterializer,
    decode_e8m0_scale, decode_mxfp4_group, decode_mxfp4_files,
    stable_tensor_id,
)


def record(key, *, storage="native", dtype="BF16", shape=None, offsets=None,
           role="attention", layer=0, expert=None, paired=None, payload=None):
    shape = shape or [2, 2]
    offsets = offsets or [0, 8]
    payload = payload if payload is not None else offsets[1] - offsets[0]
    header_sha = hashlib.sha256(b"tiny-header").hexdigest()
    return {
        "gene_id": stable_tensor_id("NCGF1-GENE:", key),
        "atom_id": stable_tensor_id("NCGF1-ATOM:", key),
        "chromosome_id": "NCGF1-CHR:fixture",
        "chromosome_name": f"layer-{layer:03d}" if layer is not None else "shared",
        "tensor_key": key, "layer_index": layer, "source_atlas_layer_index": layer,
        "expert_index": expert, "shared_expert_index": None, "role": role,
        "operation_family": "attention.dsa_mla", "operation_node": "fixture",
        "execution_policy": "test", "stored_dtype": dtype, "stored_shape": shape,
        "storage_kind": storage, "payload_bytes": payload, "stored_elements": math.prod(shape),
        "logical_parameter_elements_estimate": math.prod(shape),
        "source_shard": "model-00001-of-000096.safetensors",
        "source_header_sha256": header_sha, "relative_data_offsets": offsets,
        "absolute_source_range": [16 + offsets[0], 16 + offsets[1]],
        "paired_tensor_key": paired, "quantization": None, "payload_embedded": False,
    }


def write_map(path, rows):
    with path.open("wb") as raw:
        with gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as out:
            for row in sorted(rows, key=lambda r: r["tensor_key"]):
                out.write(json.dumps(row, sort_keys=True, separators=(",", ":")).encode() + b"\n")


class ResolverTests(unittest.TestCase):
    def test_map_index_and_exact_lookup(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            row = record("fixture.weight")
            map_path, db_path = root / "map.jsonl.gz", root / "map.sqlite"
            write_map(map_path, [row])
            report = ParameterMapResolver.build_index(map_path, db_path, expected_record_count=1)
            self.assertEqual(report["status"], "PASS_PARAMETER_MAP_SQLITE_INDEX")
            resolver = ParameterMapResolver(db_path)
            self.assertEqual(resolver.lookup("fixture.weight"), row)
            self.assertLess(report["database_bytes"], 100000)
            with sqlite3.connect(db_path) as db:
                blob = db.execute("SELECT record_blob FROM tensors WHERE tensor_key=?", ("fixture.weight",)).fetchone()[0]
            self.assertIsInstance(blob, bytes)
            self.assertEqual(json.loads(zlib.decompress(blob)), row)
            self.assertEqual(resolver.count, 1)
            with self.assertRaises(KeyError):
                resolver.lookup("missing.weight")

    def test_map_digest_and_record_count_are_enforced(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            map_path, db_path = root / "map.jsonl.gz", root / "map.sqlite"
            write_map(map_path, [record("fixture.weight")])
            with self.assertRaises(ValueError):
                ParameterMapResolver.build_index(map_path, db_path, expected_record_count=2)
            with self.assertRaises(ValueError):
                ParameterMapResolver.build_index(map_path, db_path, expected_map_sha256="0" * 64)

    def test_dynamic_layer_plan_selects_only_requested_experts(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rows = [
                record("layers.0.attn.weight", role="attention", layer=0),
                record("layers.1.experts.7.w1.weight_packed", storage="mxfp4_packed",
                       dtype="U8", shape=[2, 16], offsets=[0, 32], payload=32,
                       role="routed_expert", layer=1, expert=7,
                       paired="layers.1.experts.7.w1.weight_scale"),
                record("layers.1.experts.7.w1.weight_scale", storage="mxfp4_e8m0_scale",
                       dtype="U8", shape=[2, 1], offsets=[32, 34], payload=2,
                       role="routed_expert", layer=1, expert=7,
                       paired="layers.1.experts.7.w1.weight_packed"),
                record("layers.1.experts.8.w1.weight_packed", storage="mxfp4_packed",
                       dtype="U8", shape=[2, 16], offsets=[34, 66], payload=32,
                       role="routed_expert", layer=1, expert=8,
                       paired="layers.1.experts.8.w1.weight_scale"),
                record("layers.1.experts.8.w1.weight_scale", storage="mxfp4_e8m0_scale",
                       dtype="U8", shape=[2, 1], offsets=[66, 68], payload=2,
                       role="routed_expert", layer=1, expert=8,
                       paired="layers.1.experts.8.w1.weight_packed"),
            ]
            map_path, db_path = root / "map.jsonl.gz", root / "map.sqlite"
            write_map(map_path, rows)
            ParameterMapResolver.build_index(map_path, db_path, expected_record_count=len(rows))
            plan = ParameterMapResolver(db_path).plan_layer(1, [7])
            keys = set(plan["tensor_keys"])
            self.assertIn("layers.1.experts.7.w1.weight_packed", keys)
            self.assertNotIn("layers.1.experts.8.w1.weight_packed", keys)
            self.assertEqual(plan["excluded_routed_expert_count"], 895)
            self.assertEqual(plan["records"][0]["tensor_key"], "layers.1.experts.7.w1.weight_packed")

    def test_layer_plan_rejects_invalid_expert_count_or_id(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); map_path=root/"map.jsonl.gz"; db_path=root/"map.sqlite"
            write_map(map_path, [record("layers.0.attn.weight")])
            ParameterMapResolver.build_index(map_path, db_path, expected_record_count=1)
            resolver=ParameterMapResolver(db_path)
            with self.assertRaises(ValueError): resolver.plan_layer(0, [])
            with self.assertRaises(ValueError): resolver.plan_layer(0, list(range(17)))
            with self.assertRaises(ValueError): resolver.plan_layer(0, [896])

    def test_native_payload_range_header_and_hash_are_verified(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            key="fixture.weight"
            raw=b"\x01\x00\x02\x00\x03\x00\x04\x00"
            header_obj={key:{"dtype":"BF16","shape":[2,2],"data_offsets":[0,8]}}
            header=json.dumps(header_obj,separators=(",",":")).encode()
            prefix=struct.pack("<Q",len(header))
            shard=prefix+header+raw
            record_row=record(key,shape=[2,2],offsets=[0,8],payload=8)
            record_row["absolute_source_range"]=[len(prefix)+len(header),len(prefix)+len(header)+8]
            record_row["source_header_sha256"]=hashlib.sha256(prefix+header).hexdigest()
            def fetch(shard_name,start,end):
                return shard[start:end+1],len(shard)
            reader=SourcePayloadReader(range_fetcher=fetch)
            dest=root/"native.raw"
            report=reader.read_payload_to_file(record_row,dest)
            self.assertEqual(dest.read_bytes(),raw)
            self.assertEqual(report["payload_sha256"],hashlib.sha256(raw).hexdigest())
            self.assertTrue(report["header_verified_against_atlas"])

    def test_header_hash_mismatch_rejects_before_payload_read(self):
        key="fixture.weight";raw=b"\x00"*8
        header=json.dumps({key:{"dtype":"BF16","shape":[2,2],"data_offsets":[0,8]}}).encode()
        shard=struct.pack("<Q",len(header))+header+raw
        row=record(key)
        def fetch(shard_name,start,end):return shard[start:end+1],len(shard)
        with self.assertRaisesRegex(ValueError,"header SHA256"):
            SourcePayloadReader(range_fetcher=fetch).verify_record(row)

    def test_mxfp4_nibble_order_and_e8m0(self):
        values=decode_mxfp4_group(bytes([0x21]*16),127)
        self.assertEqual(values[:4],(0.5,1.0,0.5,1.0))
        self.assertEqual(decode_e8m0_scale(127),1.0)
        self.assertEqual(decode_e8m0_scale(128),2.0)
        with self.assertRaises(ValueError):decode_e8m0_scale(255)

    def test_mxfp4_streamed_file_decode_and_hash(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            packed=root/"packed.u8";scale=root/"scale.u8";out=root/"decoded.f32"
            packed.write_bytes(bytes([0x21]*16))
            scale.write_bytes(bytes([127]))
            report=decode_mxfp4_files(packed,scale,[1,16],[1,1],out)
            values=struct.unpack("<32f",out.read_bytes())
            self.assertEqual(values[:4],(0.5,1.0,0.5,1.0))
            self.assertEqual(report["decoded_bytes"],128)
            self.assertEqual(report["decoded_sha256"],hashlib.sha256(out.read_bytes()).hexdigest())
            self.assertFalse(report["full_tensor_held_in_ram"])

    def test_native_materializer_preserves_stored_bytes(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);key="fixture.weight";raw=b"\x10\x00\x20\x00\x30\x00\x40\x00"
            header=json.dumps({key:{"dtype":"BF16","shape":[2,2],"data_offsets":[0,8]}}).encode()
            shard=struct.pack("<Q",len(header))+header+raw
            row=record(key);row["absolute_source_range"]=[8+len(header),8+len(header)+8]
            row["source_header_sha256"]=hashlib.sha256(shard[:8+len(header)]).hexdigest()
            map_path=root/"map.jsonl.gz";db_path=root/"map.sqlite";write_map(map_path,[row])
            ParameterMapResolver.build_index(map_path,db_path,expected_record_count=1)
            reader=SourcePayloadReader(range_fetcher=lambda name,start,end:(shard[start:end+1],len(shard)))
            output=root/"materialized.bf16"
            result=DynamicWeightMaterializer(ParameterMapResolver(db_path),reader).materialize(key,output)
            self.assertEqual(output.read_bytes(),raw)
            self.assertTrue(result["source_payload_preserved_bit_exactly"])
            self.assertFalse(result["full_checkpoint_loaded"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
