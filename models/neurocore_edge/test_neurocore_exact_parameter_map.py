#!/usr/bin/env python3
"""Exact self-contained global atom map tests; no network or model download."""
from __future__ import annotations
import hashlib
import json
import struct
import tempfile
import unittest
from pathlib import Path
from neurocore_exact_parameter_map import (
    SOURCE_SCHEMA, ExactParameterMap, ExactParameterMapError, build_archive,
)

class ExactParameterMapTests(unittest.TestCase):
    def _fixture(self, root):
        # Repeated blocks across tensors exercise cross-tensor canonical sharing.
        shared = bytes(range(256))
        a = shared + shared + b"tail-A"
        b = shared + b"tail-B" + shared
        (root / "a.bin").write_bytes(a)
        (root / "b.bin").write_bytes(b)
        manifest = {
            "schema": SOURCE_SCHEMA,
            "tensors": {
                "layer.0.attn.q": {"file":"a.bin","dtype":"U8","shape":[len(a)],"role":"attention","layer":0},
                "layer.1.mlp.w": {"file":"b.bin","dtype":"U8","shape":[len(b)],"role":"mlp","layer":1,"expert":3},
            },
        }
        (root / "manifest.json").write_text(json.dumps(manifest),encoding="utf-8")
        return a,b,root/"manifest.json"

    def test_exact_cross_tensor_atom_map_roundtrip_and_no_source_needed(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);a,b,manifest=self._fixture(root)
            report=build_archive(manifest,root/"model.ncatm",atom_bytes=256)
            self.assertEqual(report["status"],"PASS_EXACT_SELF_CONTAINED_PARAMETER_MAP")
            reader=ExactParameterMap(root/"model.ncatm",cache_bytes=256)
            # Remove source data: reconstruction must rely on map only.
            (root/"a.bin").unlink();(root/"b.bin").unlink();(root/"manifest.json").unlink()
            ra=reader.extract_tensor("layer.0.attn.q",root/"out-a.bin")
            rb=reader.extract_tensor("layer.1.mlp.w",root/"out-b.bin")
            self.assertEqual((root/"out-a.bin").read_bytes(),a)
            self.assertEqual((root/"out-b.bin").read_bytes(),b)
            self.assertTrue(ra["bit_exact"] and rb["bit_exact"])
            self.assertEqual(ra["output_sha256"],hashlib.sha256(a).hexdigest())
            self.assertEqual(rb["output_sha256"],hashlib.sha256(b).hexdigest())
            self.assertLess(report["archive_bytes"],report["raw_payload_bytes"]+10000)

    def test_corrupt_atom_is_rejected_by_hash(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);a,b,manifest=self._fixture(root)
            build_archive(manifest,root/"model.ncatm",atom_bytes=256)
            archive=root/"model.ncatm"
            data=bytearray(archive.read_bytes())
            header_len=struct.unpack_from("<Q",data,8)[0]
            header=json.loads(data[16:16+header_len])
            atom_data_offset=16+header_len+int(header["sections"]["references_bytes"])
            data[atom_data_offset]^=0x80
            archive.write_bytes(data)
            reader=ExactParameterMap(archive)
            with self.assertRaises(ExactParameterMapError):
                reader.extract_tensor("layer.0.attn.q",root/"bad.bin")

    def test_invalid_atom_size_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);_,_,manifest=self._fixture(root)
            with self.assertRaises(ExactParameterMapError):
                build_archive(manifest,root/"x.ncatm",atom_bytes=0)

if __name__=="__main__": unittest.main(verbosity=2)
