from __future__ import annotations

import hashlib
import json
import struct
import tempfile
import unittest
from pathlib import Path

from neurocore_kimi_ondemand_loader import KimiOnDemandTensorLoader
from neurocore_kimi_ondemand_mxfp4 import (
    OnDemandMXFP4Error, decode_e2m1_nibble, decode_e8m0_scale,
    decode_mxfp4_group, decode_tensor_pair_to_file,
)


class FakeResponse:
    def __init__(self, source, start, end):
        self.status_code = 206
        self.headers = {"Content-Range": f"bytes {start}-{end}/{len(source)}"}
        self.data = source[start:end + 1]
        self.closed = False

    def iter_content(self, chunk_size):
        for start in range(0, len(self.data), 7):
            yield self.data[start:start + 7]

    def close(self):
        self.closed = True


class FakeSession:
    def __init__(self, source):
        self.source = source

    def get(self, url, *, headers, timeout, stream):
        start, end = map(int, headers["Range"].removeprefix("bytes=").split("-"))
        return FakeResponse(self.source, start, end)


def make_loader():
    packed_name = "model.layers.0.experts.7.gate_proj.weight_packed"
    scale_name = "model.layers.0.experts.7.gate_proj.weight_scale"
    packed_buffer = bytearray(16)
    packed_buffer[0] = 0x10  # low nibble 0, high nibble +0.5
    packed_buffer[7] = 0x76  # low nibble +4, high nibble +6
    packed_buffer[15] = 0xF0  # high nibble -6
    packed = bytes(packed_buffer)
    scales = bytes([127])
    header_obj = {
        packed_name: {"dtype": "U8", "shape": [1, 16], "data_offsets": [0, 16]},
        scale_name: {"dtype": "U8", "shape": [1, 1], "data_offsets": [16, 17]},
    }
    raw = json.dumps(header_obj, separators=(",", ":")).encode()
    raw += b" " * ((8 - len(raw) % 8) % 8)
    prefix = len(raw).to_bytes(8, "little")
    payload = packed + scales
    shard_bytes = prefix + raw + payload
    data_start = 8 + len(raw)
    shard = "model-00001-of-000096.safetensors"
    common = {
        "shard": shard, "dtype": "U8",
        "layer": 0, "expert": 7, "shared_expert": None,
    }
    tensors = {
        packed_name: {
            "name": packed_name, **common, "storage_kind": "mxfp4_packed",
            "shape": [1, 16], "data_offsets": [0, 16],
            "payload_start": data_start, "payload_end": data_start + 16,
            "payload_bytes": 16, "role": "routed_expert",
        },
        scale_name: {
            "name": scale_name, **common, "storage_kind": "mxfp4_e8m0_scale",
            "shape": [1, 1], "data_offsets": [16, 17],
            "payload_start": data_start + 16, "payload_end": data_start + 17,
            "payload_bytes": 1, "role": "routed_expert",
        },
    }
    catalog = {
        "schema": "neurocore.kimi.global_atom_fabric.tensor_map.v1",
        "model_id": "moonshotai/Kimi-K3.1-Pro",
        "revision": "c51ef0766d2cef8b78c972f97710245f9866c939",
        "index_sha256": "6500b553254ae3955e19bbf93d8cf3eee17101df4430493b33ce44d8ea1e2925",
        "tensor_count": 2, "shard_count": 1, "shards": {
            shard: {
                "data_start": data_start, "shard_size": len(shard_bytes),
                "tensor_count": 2, "payload_bytes": 17,
                "header_sha256": hashlib.sha256(prefix + raw).hexdigest(),
            }
        },
        "tensors": tensors,
    }
    loader = KimiOnDemandTensorLoader(
        catalog, session=FakeSession(shard_bytes),
        url_resolver=lambda model, file, revision: "https://fixture.invalid/" + file,
        cache_bytes=0,
    )
    return loader, packed_name, scale_name, packed, scales


class OnDemandMXFP4Tests(unittest.TestCase):
    def test_e2m1_nibble_and_e8m0_scale_tables(self):
        self.assertEqual(decode_e2m1_nibble(0), 0.0)
        self.assertEqual(decode_e2m1_nibble(7), 6.0)
        self.assertEqual(decode_e2m1_nibble(8), -0.0)
        self.assertEqual(decode_e8m0_scale(127), 1.0)
        with self.assertRaises(OnDemandMXFP4Error):
            decode_e8m0_scale(255)

    def test_one_group_decodes_low_nibble_first(self):
        packed_group = bytearray(16)
        packed_group[0] = 0x10
        packed_group[7] = 0x76
        packed_group[15] = 0xF0
        values = decode_mxfp4_group(bytes(packed_group), 127)

        self.assertEqual(len(values), 32)
        self.assertEqual(values[0], 0.0)
        self.assertEqual(values[1], 0.5)
        self.assertEqual(values[14], 4.0)
        self.assertEqual(values[15], 6.0)

    def test_streams_exact_pair_to_f32_file_and_hashes(self):
        loader, packed_name, scale_name, packed, scales = make_loader()
        with tempfile.TemporaryDirectory() as temp:
            target = Path(temp) / "decoded" / "matrix.f32"
            report = decode_tensor_pair_to_file(
                loader, packed_name, scale_name, target, max_output_bytes=4096
            )
            raw = target.read_bytes()
            values = struct.unpack("<32f", raw)
            self.assertEqual(len(raw), 128)
            self.assertEqual(report["status"], "PASS_ON_DEMAND_MXFP4_TENSOR_DECODE")
            self.assertEqual(report["packed_source_sha256"], hashlib.sha256(packed).hexdigest())
            self.assertEqual(report["scale_source_sha256"], hashlib.sha256(scales).hexdigest())
            self.assertEqual(report["decoded_f32_sha256"], hashlib.sha256(raw).hexdigest())
            self.assertEqual(values[1], 0.5)
            self.assertEqual(values[31], -6.0)

    def test_rejects_wrong_scale_pair_and_shape(self):
        loader, packed_name, scale_name, _, _ = make_loader()
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaisesRegex(OnDemandMXFP4Error, "paired key"):
                decode_tensor_pair_to_file(loader, packed_name, "other.weight_scale", Path(temp) / "x")
            loader.catalog["tensors"][scale_name]["shape"] = [1, 2]
            with self.assertRaisesRegex(OnDemandMXFP4Error, "scale shape"):
                decode_tensor_pair_to_file(loader, packed_name, scale_name, Path(temp) / "x")

    def test_rejects_excessive_decoded_output_limit(self):
        loader, packed_name, scale_name, _, _ = make_loader()
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaisesRegex(OnDemandMXFP4Error, "exceeds configured limit"):
                decode_tensor_pair_to_file(loader, packed_name, scale_name, Path(temp) / "x", max_output_bytes=1)


if __name__ == "__main__":
    unittest.main()
