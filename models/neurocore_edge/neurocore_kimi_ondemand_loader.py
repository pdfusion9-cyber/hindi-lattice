#!/usr/bin/env python3
"""Pinned-revision byte-range loader for NeuroCore's Kimi tensor map.

Only requested tensor payload ranges are fetched. A full-shard HTTP fallback is
explicitly forbidden. This returns stored bytes; it is not an MXFP4
dequantizer or a complete transformer forward-pass runtime.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import tempfile
from collections import OrderedDict
from pathlib import Path
from typing import Any, Iterator

import requests

MODEL_ID = "moonshotai/Kimi-K3.1-Pro"
REVISION = "c51ef0766d2cef8b78c972f97710245f9866c939"
EXPECTED_INDEX_SHA256 = "6500b553254ae3955e19bbf93d8cf3eee17101df4430493b33ce44d8ea1e2925"
_CONTENT_RANGE = re.compile(r"^bytes (\d+)-(\d+)/(\d+)$")
_MAX_HEADER_BYTES = 128 * 1024 * 1024


class TensorRangeError(RuntimeError):
    """Remote range is incomplete, inconsistent, or unsafe."""


class ByteLRU:
    """Byte-bounded LRU cache for recently fetched tensors."""
    def __init__(self, capacity_bytes: int):
        if isinstance(capacity_bytes, bool) or not isinstance(capacity_bytes, int) or capacity_bytes < 0:
            raise ValueError("cache capacity must be a nonnegative integer")
        self.capacity_bytes = capacity_bytes
        self.current_bytes = 0
        self.items: OrderedDict[str, bytes] = OrderedDict()
        self.hits = self.misses = self.evictions = 0

    def get(self, key: str) -> bytes | None:
        value = self.items.get(key)
        if value is None:
            self.misses += 1
            return None
        self.hits += 1
        self.items.move_to_end(key)
        return value

    def put(self, key: str, value: bytes) -> None:
        if self.capacity_bytes == 0 or len(value) > self.capacity_bytes:
            return
        old = self.items.pop(key, None)
        if old is not None:
            self.current_bytes -= len(old)
        while self.items and self.current_bytes + len(value) > self.capacity_bytes:
            _, old = self.items.popitem(last=False)
            self.current_bytes -= len(old)
            self.evictions += 1
        self.items[key] = value
        self.current_bytes += len(value)

    def stats(self) -> dict[str, int]:
        return {
            "capacity_bytes": self.capacity_bytes, "current_bytes": self.current_bytes,
            "entries": len(self.items), "hits": self.hits,
            "misses": self.misses, "evictions": self.evictions,
        }


class KimiOnDemandTensorLoader:
    """Read exact Safetensors tensor payloads from a pinned Hugging Face revision."""

    def __init__(
        self, catalog: dict[str, Any], *, token: str | None = None,
        session: requests.Session | None = None, url_resolver=None,
        cache_bytes: int = 256 * 1024 * 1024,
        max_tensor_bytes: int = 2 * 1024 * 1024 * 1024,
        chunk_bytes: int = 8 * 1024 * 1024,
        verify_header_sha256: bool = True,
    ):
        if not isinstance(catalog, dict) or catalog.get("schema") != "neurocore.kimi.global_atom_fabric.tensor_map.v1":
            raise ValueError("unsupported NeuroCore tensor-map schema")
        if catalog.get("model_id") != MODEL_ID or catalog.get("revision") != REVISION:
            raise ValueError("catalog does not match the pinned Kimi source revision")
        if catalog.get("index_sha256") != EXPECTED_INDEX_SHA256:
            raise ValueError("catalog Safetensors index SHA-256 does not match the pinned source")
        if not isinstance(catalog.get("tensors"), dict) or not isinstance(catalog.get("shards"), dict):
            raise ValueError("catalog is missing tensor/shard inventories")
        if max_tensor_bytes <= 0 or chunk_bytes <= 0:
            raise ValueError("max_tensor_bytes and chunk_bytes must be positive")
        self.catalog = catalog
        self.token = token or os.environ.get("HF_TOKEN")
        self.session = session or requests.Session()
        self.url_resolver = url_resolver or self._default_url
        self.max_tensor_bytes = int(max_tensor_bytes)
        self.chunk_bytes = int(chunk_bytes)
        self.verify_header_sha256 = verify_header_sha256
        self.cache = ByteLRU(cache_bytes)
        self._verified_headers: set[str] = set()

    @classmethod
    def from_archive(cls, archive_path: Path, **kwargs) -> "KimiOnDemandTensorLoader":
        try:
            from kimi_full_model_map_codec import decode_full_model_map
        except ImportError:
            from .kimi_full_model_map_codec import decode_full_model_map
        return cls(decode_full_model_map(Path(archive_path)), **kwargs)

    @staticmethod
    def _default_url(model_id: str, shard: str, revision: str) -> str:
        from huggingface_hub import hf_hub_url
        return hf_hub_url(model_id, shard, revision=revision)

    def _record(self, tensor_name: str) -> tuple[dict[str, Any], dict[str, Any]]:
        if not isinstance(tensor_name, str) or not tensor_name:
            raise ValueError("tensor_name must be non-empty")
        record = self.catalog["tensors"].get(tensor_name)
        if not isinstance(record, dict) or record.get("name") != tensor_name:
            raise KeyError(f"tensor is not in the map: {tensor_name}")
        shard_name = record.get("shard")
        if (not isinstance(shard_name, str) or Path(shard_name).name != shard_name
                or not shard_name.endswith(".safetensors")):
            raise TensorRangeError(f"{tensor_name}: unsafe shard name")
        shard = self.catalog["shards"].get(shard_name)
        if not isinstance(shard, dict):
            raise TensorRangeError(f"{tensor_name}: referenced shard is missing")
        try:
            data_start, shard_size = int(shard["data_start"]), int(shard["shard_size"])
            start, end = map(int, record["data_offsets"])
            absolute_start, absolute_end = int(record["payload_start"]), int(record["payload_end"])
            payload_bytes = int(record["payload_bytes"])
        except (KeyError, TypeError, ValueError) as exc:
            raise TensorRangeError(f"{tensor_name}: incomplete byte locator") from exc
        if data_start < 8 or shard_size <= data_start:
            raise TensorRangeError(f"{shard_name}: invalid Safetensors boundaries")
        if (start < 0 or end <= start or absolute_start != data_start + start
                or absolute_end != data_start + end):
            raise TensorRangeError(f"{tensor_name}: inconsistent relative/absolute offsets")
        if payload_bytes != end - start or absolute_end > shard_size:
            raise TensorRangeError(f"{tensor_name}: payload size or shard boundary mismatch")
        if payload_bytes > self.max_tensor_bytes:
            raise TensorRangeError(
                f"{tensor_name}: {payload_bytes} bytes exceeds max_tensor_bytes="
                f"{self.max_tensor_bytes}; increase the explicit limit or stream to disk"
            )
        return record, shard

    def _iter_range(self, shard_name: str, shard: dict[str, Any],
                    start: int, end_exclusive: int) -> Iterator[bytes]:
        total_size = int(shard["shard_size"])
        if start < 0 or end_exclusive <= start or end_exclusive > total_size:
            raise TensorRangeError("requested range is outside the source shard")
        expected = end_exclusive - start
        url = self.url_resolver(MODEL_ID, shard_name, REVISION)
        headers = {
            "Range": f"bytes={start}-{end_exclusive - 1}",
            "Accept-Encoding": "identity",
            "User-Agent": "NeuroCore-OnDemandTensorLoader/1.0",
        }
        if self.token:
            headers["Authorization"] = "Bearer " + self.token
        response = self.session.get(url, headers=headers, timeout=(20, 180), stream=True)
        received = 0
        try:
            if response.status_code != 206:
                raise TensorRangeError(
                    f"{shard_name}: HTTP {response.status_code}; full-shard fallback is disabled"
                )
            match = _CONTENT_RANGE.fullmatch(response.headers.get("Content-Range", ""))
            if not match:
                raise TensorRangeError(f"{shard_name}: malformed or absent Content-Range")
            got_start, got_end, got_total = map(int, match.groups())
            if (got_start, got_end, got_total) != (start, end_exclusive - 1, total_size):
                raise TensorRangeError(f"{shard_name}: Content-Range differs from requested locator")
            for block in response.iter_content(chunk_size=self.chunk_bytes):
                if not block:
                    continue
                received += len(block)
                if received > expected:
                    raise TensorRangeError(f"{shard_name}: server sent excess bytes")
                yield block
            if received != expected:
                raise TensorRangeError(
                    f"{shard_name}: truncated range ({received} of {expected} bytes)"
                )
        finally:
            response.close()

    def _verify_shard_header(self, shard_name: str, shard: dict[str, Any]) -> None:
        if not self.verify_header_sha256 or shard_name in self._verified_headers:
            return
        expected_hash = shard.get("header_sha256")
        data_start = int(shard["data_start"])
        if not isinstance(expected_hash, str) or not re.fullmatch(r"[0-9a-f]{64}", expected_hash):
            raise TensorRangeError(f"{shard_name}: map has no valid header SHA-256")
        if data_start > _MAX_HEADER_BYTES + 8:
            raise TensorRangeError(f"{shard_name}: header exceeds safety limit")
        digest, prefix, received = hashlib.sha256(), bytearray(), 0
        for block in self._iter_range(shard_name, shard, 0, data_start):
            digest.update(block)
            if len(prefix) < 8:
                prefix.extend(block[:8 - len(prefix)])
            received += len(block)
        if received != data_start:
            raise TensorRangeError(f"{shard_name}: incomplete header verification")
        if int.from_bytes(prefix, "little") + 8 != data_start:
            raise TensorRangeError(f"{shard_name}: Safetensors header length prefix mismatch")
        if digest.hexdigest() != expected_hash:
            raise TensorRangeError(f"{shard_name}: remote header SHA-256 does not match map")
        self._verified_headers.add(shard_name)

    def iter_tensor_bytes(self, tensor_name: str) -> Iterator[bytes]:
        record, shard = self._record(tensor_name)
        self._verify_shard_header(record["shard"], shard)
        yield from self._iter_range(
            record["shard"], shard, int(record["payload_start"]), int(record["payload_end"])
        )

    def fetch_tensor_bytes(self, tensor_name: str) -> bytes:
        record, _ = self._record(tensor_name)
        cache_key = self.catalog["model_id"] + "@" + self.catalog["revision"] + ":" + tensor_name
        cached = self.cache.get(cache_key)
        if cached is not None:
            return cached
        payload = b"".join(self.iter_tensor_bytes(tensor_name))
        if len(payload) != int(record["payload_bytes"]):
            raise TensorRangeError(f"{tensor_name}: reconstructed byte count mismatch")
        self.cache.put(cache_key, payload)
        return payload

    def fetch_tensor_to_file(self, tensor_name: str, output_path: Path) -> dict[str, Any]:
        """Stream one tensor to a temporary file, verify length, then atomically replace."""
        record, _ = self._record(tensor_name)
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fd, temp_name = tempfile.mkstemp(
            prefix=output_path.name + ".", suffix=".part", dir=str(output_path.parent)
        )
        digest, written = hashlib.sha256(), 0
        try:
            with os.fdopen(fd, "wb") as stream:
                for block in self.iter_tensor_bytes(tensor_name):
                    stream.write(block)
                    digest.update(block)
                    written += len(block)
                stream.flush()
                os.fsync(stream.fileno())
            if written != int(record["payload_bytes"]):
                raise TensorRangeError(f"{tensor_name}: file byte count mismatch")
            os.replace(temp_name, output_path)
        except Exception:
            try:
                os.unlink(temp_name)
            except FileNotFoundError:
                pass
            raise
        return {
            "tensor_name": tensor_name, "path": str(output_path), "bytes": written,
            "sha256": digest.hexdigest(), "dtype": record["dtype"], "shape": record["shape"],
            "source_model": self.catalog["model_id"], "source_revision": self.catalog["revision"],
            "source_shard": record["shard"],
            "source_byte_range": [record["payload_start"], record["payload_end"]],
        }

    def fetch_plan(self, tensor_names: list[str]) -> dict[str, bytes]:
        """Fetch only keys explicitly supplied by a runtime/router load plan."""
        if not isinstance(tensor_names, list):
            raise TypeError("tensor_names must be a list")
        if len(set(tensor_names)) != len(tensor_names):
            raise ValueError("load plan contains duplicate tensor names")
        return {name: self.fetch_tensor_bytes(name) for name in tensor_names}

    def cache_stats(self) -> dict[str, int]:
        return self.cache.stats()


def live_remote_range_smoke(token: str | None = None,
                            max_smoke_bytes: int = 1024 * 1024) -> dict[str, Any]:
    """Fetch one small real tensor from the pinned checkpoint, never a whole shard."""
    from huggingface_hub import HfApi, hf_hub_download
    try:
        from kimi_checkpoint_inventory import (
            MODEL_ID as SOURCE_MODEL, REVISION as SOURCE_REVISION,
            EXPECTED_INDEX_SHA256 as SOURCE_INDEX_SHA,
            read_safetensors_header, validate_shard_header, sha256_bytes,
        )
    except ImportError:
        from .kimi_checkpoint_inventory import (
            MODEL_ID as SOURCE_MODEL, REVISION as SOURCE_REVISION,
            EXPECTED_INDEX_SHA256 as SOURCE_INDEX_SHA,
            read_safetensors_header, validate_shard_header, sha256_bytes,
        )
    if max_smoke_bytes < 1:
        raise ValueError("max_smoke_bytes must be positive")
    info = HfApi(token=token).model_info(MODEL_ID, revision=REVISION)
    if info.sha != REVISION or SOURCE_MODEL != MODEL_ID or SOURCE_REVISION != REVISION:
        raise TensorRangeError("Hub revision differs from the pinned tensor map")
    index_path = Path(hf_hub_download(
        MODEL_ID, "model.safetensors.index.json", revision=REVISION, token=token
    ))
    index_raw = index_path.read_bytes()
    index_sha = sha256_bytes(index_raw)
    if index_sha != EXPECTED_INDEX_SHA256 or index_sha != SOURCE_INDEX_SHA:
        raise TensorRangeError("remote checkpoint index SHA-256 mismatch")
    weight_map = json.loads(index_raw).get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise TensorRangeError("checkpoint index has no weight_map")
    grouped: dict[str, set[str]] = {}
    for key, shard_name in weight_map.items():
        grouped.setdefault(shard_name, set()).add(key)

    catalog = None
    for shard_name in sorted(grouped):
        header, data_start, shard_size, raw_header = read_safetensors_header(
            MODEL_ID, REVISION, shard_name, token
        )
        descriptors, _ = validate_shard_header(
            model_id=MODEL_ID, revision=REVISION, index_sha256=index_sha,
            shard=shard_name, expected_keys=grouped[shard_name], header=header,
            data_start=data_start, shard_size=shard_size,
        )
        candidates = [row for row in descriptors
                      if 0 < int(row["stored_bytes"]) <= max_smoke_bytes]
        if not candidates:
            continue
        row = min(candidates, key=lambda item: (int(item["stored_bytes"]), item["tensor_key"]))
        start, end = row["data_offsets"]
        catalog = {
            "schema": "neurocore.kimi.global_atom_fabric.tensor_map.v1",
            "model_id": MODEL_ID, "revision": REVISION, "index_sha256": index_sha,
            "tensor_count": 1, "shard_count": 1,
            "shards": {shard_name: {
                "data_start": data_start, "shard_size": shard_size,
                "tensor_count": len(descriptors),
                "payload_bytes": sum(int(item["stored_bytes"]) for item in descriptors),
                "header_sha256": sha256_bytes(raw_header),
            }},
            "tensors": {row["tensor_key"]: {
                "name": row["tensor_key"], "shard": shard_name,
                "data_offsets": [start, end], "payload_start": data_start + start,
                "payload_end": data_start + end, "payload_bytes": int(row["stored_bytes"]),
                "dtype": row["stored_dtype"], "shape": row["shape"],
                "role": "remote_smoke", "storage_kind": "native",
                "layer": row["layer_index"], "expert": row["expert_index"],
                "shared_expert": None,
            }},
        }
        break
    if catalog is None:
        raise TensorRangeError(f"no tensor <= {max_smoke_bytes} bytes found in scanned shard headers")
    tensor_name = next(iter(catalog["tensors"]))
    loader = KimiOnDemandTensorLoader(
        catalog, token=token, cache_bytes=0, max_tensor_bytes=max_smoke_bytes
    )
    payload = loader.fetch_tensor_bytes(tensor_name)
    return {
        "status": "PASS_PINNED_REMOTE_TENSOR_RANGE_READ",
        "source_model": MODEL_ID, "source_revision": REVISION, "index_sha256": index_sha,
        "tensor_name": tensor_name, "tensor_bytes": len(payload),
        "tensor_sha256": hashlib.sha256(payload).hexdigest(),
        "source_shard": catalog["tensors"][tensor_name]["shard"],
        "source_byte_range": [
            catalog["tensors"][tensor_name]["payload_start"],
            catalog["tensors"][tensor_name]["payload_end"],
        ],
        "header_sha256_verified": True, "http_range_only": True,
        "full_shard_downloaded": False, "remote_model_code_executed": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live-smoke", action="store_true")
    parser.add_argument("--max-smoke-bytes", type=int, default=1024 * 1024)
    parser.add_argument("--map-archive", type=Path)
    parser.add_argument("--tensor-name")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--token", default=os.environ.get("HF_TOKEN"))
    args = parser.parse_args()
    if args.live_smoke:
        report = live_remote_range_smoke(args.token, args.max_smoke_bytes)
    elif args.map_archive and args.tensor_name and args.output:
        loader = KimiOnDemandTensorLoader.from_archive(args.map_archive, token=args.token)
        report = loader.fetch_tensor_to_file(args.tensor_name, args.output)
    else:
        parser.error("use --live-smoke or --map-archive, --tensor-name and --output")
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
