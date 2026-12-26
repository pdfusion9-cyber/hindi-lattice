#!/usr/bin/env python3
"""Offline synthetic tests for payload archive writer and manifest merge."""
from __future__ import annotations
import hashlib,json,tempfile,unittest
from pathlib import Path
import kimi_full_weight_payload_ingest as ingest

class PayloadIngestTests(unittest.TestCase):
    def test_chunk_roundtrip_zlib_and_hash(self):
        raw=(b"NeuroCore Kimi tensor bytes"*3000)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"part"; records=[]
            with p.open("wb") as f:
                f.write(ingest.MAGIC)
                records.append(ingest.write_record(f,"tensor.x",0,128,raw,6))
            self.assertEqual(zlib.decompress(read_compressed_record(p)),raw)
            self.assertEqual(records[0]["raw_sha256"],hashlib.sha256(raw).hexdigest())
    def test_merge_rejects_missing_workers(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ingest.PayloadIngestError):
                ingest.merge(Path(d),Path(d)/"out.ncpay")
    def test_pinned_model_constants(self):
        self.assertEqual(ingest.MODEL_ID,"moonshotai/Kimi-K3.1-Pro")
        self.assertEqual(len(ingest.REVISION),40)
        self.assertEqual(len(ingest.EXPECTED_INDEX_SHA256),64)

def read_compressed_record(path):
    with path.open("rb") as f:
        f.read(len(ingest.MAGIC))
        n=int.from_bytes(f.read(4),"little")
        header=json.loads(f.read(n))
        clen=int.from_bytes(f.read(8),"little")
        return zlib.decompress(f.read(clen))

if __name__=="__main__": unittest.main()
