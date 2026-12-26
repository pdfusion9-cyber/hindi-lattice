from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from neurocore_kimi_ondemand_loader import KimiOnDemandTensorLoader, TensorRangeError
from kimi_full_model_map_codec import encode_full_model_map


class FakeResponse:
    def __init__(self, status_code, headers, payload):
        self.status_code, self.headers, self.payload = status_code, headers, payload
        self.closed = False

    def iter_content(self, chunk_size):
        step = max(1, min(chunk_size, 3))
        for start in range(0, len(self.payload), step):
            yield self.payload[start:start + step]

    def close(self):
        self.closed = True


class FakeSession:
    def __init__(self, source, status_code=206, range_override=None):
        self.source, self.status_code, self.range_override = source, status_code, range_override
        self.calls, self.responses = [], []

    def get(self, url, *, headers, timeout, stream):
        self.calls.append((url, dict(headers), timeout, stream))
        start, end = map(int, headers["Range"].removeprefix("bytes=").split("-"))
        payload = self.source[start:end + 1]
        content_range = (
            self.range_override(start, end, len(self.source))
            if self.range_override else f"bytes {start}-{end}/{len(self.source)}"
        )
        response = FakeResponse(self.status_code, {"Content-Range": content_range}, payload)
        self.responses.append(response)
        return response


def make_catalog():
    payload = b"\x10\x20\x30\x40"
    header = {"layer.0.attn.q.weight": {
        "dtype": "U8", "shape": [4], "data_offsets": [0, 4],
    }}
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * ((8 - len(raw) % 8) % 8)
    prefix = len(raw).to_bytes(8, "little")
    shard_bytes = prefix + raw + payload
    data_start = len(prefix) + len(raw)
    tensor_name = "layer.0.attn.q.weight"
    catalog = {
        "schema": "neurocore.kimi.global_atom_fabric.tensor_map.v1",
        "model_id": "moonshotai/Kimi-K3.1-Pro",
        "revision": "c51ef0766d2cef8b78c972f97710245f9866c939",
        "index_sha256": "6500b553254ae3955e19bbf93d8cf3eee17101df4430493b33ce44d8ea1e2925",
        "tensor_count": 1, "shard_count": 1,
        "indexed_payload_bytes": len(payload),
        "role_counts": {"attention": 1},
        "shards": {"model-00001-of-000096.safetensors": {
            "data_start": data_start, "shard_size": len(shard_bytes), "tensor_count": 1,
            "payload_bytes": len(payload),
            "header_sha256": hashlib.sha256(prefix + raw).hexdigest(),
        }},
        "tensors": {tensor_name: {
            "name": tensor_name, "shard": "model-00001-of-000096.safetensors",
            "data_offsets": [0, len(payload)], "payload_start": data_start,
            "payload_end": data_start + len(payload), "payload_bytes": len(payload),
            "dtype": "U8", "shape": [4], "role": "attention",
            "storage_kind": "native", "layer": 0, "expert": None, "shared_expert": None,
        }},
    }
    return catalog, shard_bytes, payload


class OnDemandTensorLoaderTests(unittest.TestCase):
    def make_loader(self, status_code=206, range_override=None, cache_bytes=1024):
        catalog, shard_bytes, payload = make_catalog()
        session = FakeSession(shard_bytes, status_code, range_override)
        loader = KimiOnDemandTensorLoader(
            catalog, session=session,
            url_resolver=lambda model, shard, revision: "https://fixture.invalid/" + shard,
            cache_bytes=cache_bytes, chunk_bytes=3,
        )
        return loader, session, payload

    def test_rejects_catalog_with_wrong_index_hash(self):
        catalog, _, _ = make_catalog()
        catalog["index_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "index SHA-256"):
            KimiOnDemandTensorLoader(catalog)

    def test_exact_tensor_range_and_header_hash_validation(self):
        loader, session, payload = self.make_loader()
        self.assertEqual(loader.fetch_tensor_bytes("layer.0.attn.q.weight"), payload)
        self.assertEqual(len(session.calls), 2)
        self.assertTrue(all(response.closed for response in session.responses))
        self.assertEqual(session.calls[1][1]["Range"],
                         f"bytes={loader.catalog['tensors']['layer.0.attn.q.weight']['payload_start']}-"
                         f"{loader.catalog['tensors']['layer.0.attn.q.weight']['payload_end'] - 1}")

    def test_repeated_read_uses_lru_cache(self):
        loader, session, payload = self.make_loader()
        self.assertEqual(loader.fetch_tensor_bytes("layer.0.attn.q.weight"), payload)
        request_count = len(session.calls)
        self.assertEqual(loader.fetch_tensor_bytes("layer.0.attn.q.weight"), payload)
        self.assertEqual(len(session.calls), request_count)
        self.assertEqual(loader.cache_stats()["hits"], 1)

    def test_http_200_full_shard_fallback_is_rejected(self):
        loader, _, _ = self.make_loader(status_code=200)
        with self.assertRaisesRegex(TensorRangeError, "full-shard fallback is disabled"):
            loader.fetch_tensor_bytes("layer.0.attn.q.weight")

    def test_wrong_content_range_is_rejected(self):
        loader, _, _ = self.make_loader(
            range_override=lambda start, end, total: f"bytes {start + 1}-{end + 1}/{total}"
        )
        with self.assertRaisesRegex(TensorRangeError, "Content-Range"):
            loader.fetch_tensor_bytes("layer.0.attn.q.weight")

    def test_truncated_response_is_rejected(self):
        loader, _, _ = self.make_loader()
        original = loader.session.get
        def truncated(*args, **kwargs):
            response = original(*args, **kwargs)
            if len(loader.session.calls) == 1:
                response.payload = response.payload[:-1]
            return response
        loader.session.get = truncated
        with self.assertRaisesRegex(TensorRangeError, "truncated range"):
            loader.fetch_tensor_bytes("layer.0.attn.q.weight")

    def test_unknown_tensor_and_inconsistent_absolute_offset_are_rejected(self):
        loader, _, _ = self.make_loader()
        with self.assertRaises(KeyError):
            loader.fetch_tensor_bytes("missing.weight")
        loader.catalog["tensors"]["layer.0.attn.q.weight"]["payload_start"] += 1
        with self.assertRaisesRegex(TensorRangeError, "inconsistent relative/absolute"):
            loader.fetch_tensor_bytes("layer.0.attn.q.weight")

    def test_stream_to_file_is_atomic_and_reports_digest(self):
        loader, _, payload = self.make_loader(cache_bytes=0)
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "weights" / "tensor.bin"
            report = loader.fetch_tensor_to_file("layer.0.attn.q.weight", output)
            self.assertEqual(output.read_bytes(), payload)
            self.assertEqual(report["bytes"], len(payload))
            self.assertEqual(report["sha256"], hashlib.sha256(payload).hexdigest())

    def test_map_survives_ncmap_archive_roundtrip(self):
        catalog, shard_bytes, _ = make_catalog()
        with tempfile.TemporaryDirectory() as temp:
            archive = Path(temp) / "fixture.ncmap"
            encode_full_model_map(catalog, archive)
            loader = KimiOnDemandTensorLoader.from_archive(
                archive, session=FakeSession(shard_bytes),
                url_resolver=lambda model, shard, revision: "https://fixture.invalid/" + shard,
            )
            self.assertEqual(loader.catalog, catalog)


if __name__ == "__main__":
    unittest.main()
