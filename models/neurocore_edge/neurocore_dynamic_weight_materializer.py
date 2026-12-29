#!/usr/bin/env python3
"""Exact, metadata-driven on-demand weight materialization for NeuroCore.

The parameter atlas remains metadata-only. This runtime resolves tensor records,
verifies pinned Safetensors headers, reads only requested byte ranges, preserves
native payload bytes, and decodes MXFP4/E8M0 tensors row-by-row to FP32 files.
It never loads a complete checkpoint or executes remote model code.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import shutil
import sqlite3
import struct
import tempfile
import zlib
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable, Iterable

MODEL_ID = "moonshotai/Kimi-K3.1-Pro"
REVISION = "c51ef0766d2cef8b78c972f97710245f9866c939"
INDEX_SHA256 = "6500b553254ae3955e19bbf93d8cf3eee17101df4430493b33ce44d8ea1e2925"
ATLAS_SCHEMA = "neurocore.kimi.full_internal_parameter_atlas.v1"
SQLITE_SCHEMA = "neurocore.kimi.parameter_map.sqlite.v2"
GROUP_SIZE = 32
MAX_HEADER_BYTES = 64 * 1024 * 1024
MAX_F32 = 3.4028234663852886e38
E2M1_MAGNITUDES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def sha256_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(chunk_bytes), b""):
            digest.update(block)
    return digest.hexdigest()


def stable_tensor_id(prefix: str, tensor_key: str) -> str:
    raw = f"{MODEL_ID}\0{REVISION}\0{tensor_key}".encode("utf-8")
    return prefix + hashlib.sha256(raw).hexdigest()


def _json_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def _validate_record(record: dict[str, Any]) -> None:
    key = record.get("tensor_key")
    if not isinstance(key, str) or not key:
        raise ValueError("atlas record is missing tensor_key")
    if record.get("gene_id") != stable_tensor_id("NCGF1-GENE:", key):
        raise ValueError(f"{key}: gene_id does not match the pinned tensor identity")
    if record.get("atom_id") != stable_tensor_id("NCGF1-ATOM:", key):
        raise ValueError(f"{key}: atom_id does not match the pinned tensor identity")
    if record.get("payload_embedded") is not False:
        raise ValueError(f"{key}: atlas must remain metadata-only")
    if record.get("storage_kind") not in ("native", "mxfp4_packed", "mxfp4_e8m0_scale"):
        raise ValueError(f"{key}: unsupported storage kind")
    dtype = record.get("stored_dtype")
    if dtype not in ("U8", "BF16", "F32"):
        raise ValueError(f"{key}: unsupported stored dtype {dtype!r}")
    shape = record.get("stored_shape")
    if not isinstance(shape, list) or not shape or any(type(v) is not int or v <= 0 for v in shape):
        raise ValueError(f"{key}: invalid stored_shape")
    offsets = record.get("relative_data_offsets")
    absolute = record.get("absolute_source_range")
    if (not isinstance(offsets, list) or len(offsets) != 2
            or any(type(v) is not int for v in offsets)
            or not isinstance(absolute, list) or len(absolute) != 2
            or any(type(v) is not int for v in absolute)):
        raise ValueError(f"{key}: invalid tensor byte locators")
    if offsets[0] < 0 or offsets[1] < offsets[0] or absolute[0] < 8 or absolute[1] <= absolute[0]:
        raise ValueError(f"{key}: invalid tensor byte range")
    if absolute[1] - absolute[0] != int(record.get("payload_bytes", -1)):
        raise ValueError(f"{key}: payload_bytes do not match absolute range")
    if offsets[1] - offsets[0] != int(record.get("payload_bytes", -1)):
        raise ValueError(f"{key}: payload_bytes do not match relative range")
    if not isinstance(record.get("source_shard"), str) or not record["source_shard"].endswith(".safetensors"):
        raise ValueError(f"{key}: unsafe or missing source shard name")
    if Path(record["source_shard"]).name != record["source_shard"]:
        raise ValueError(f"{key}: source shard must be a basename")
    digest = record.get("source_header_sha256")
    if not isinstance(digest, str) or len(digest) != 64:
        raise ValueError(f"{key}: missing source header SHA256")
    if record["storage_kind"] == "mxfp4_packed":
        if not isinstance(record.get("paired_tensor_key"), str) or not record["paired_tensor_key"].endswith(".weight_scale"):
            raise ValueError(f"{key}: missing E8M0 scale pair")
        if len(shape) < 2 or shape[-1] * 2 % GROUP_SIZE:
            raise ValueError(f"{key}: MXFP4 logical row width is not divisible by 32")
    elif record["storage_kind"] == "mxfp4_e8m0_scale":
        if not isinstance(record.get("paired_tensor_key"), str) or not record["paired_tensor_key"].endswith(".weight_packed"):
            raise ValueError(f"{key}: missing MXFP4 packed pair")


class ParameterMapResolver:
    """Build/query a compact SQLite index with per-record compressed metadata blobs."""

    def __init__(self, database_path: Path):
        self.database_path = Path(database_path).expanduser().resolve()
        if not self.database_path.is_file():
            raise FileNotFoundError(self.database_path)
        self._check_metadata()

    @classmethod
    def build_index(
        cls,
        map_path: Path,
        database_path: Path,
        *,
        expected_record_count: int | None = None,
        expected_map_sha256: str | None = None,
        batch_size: int = 5000,
    ) -> dict[str, Any]:
        map_path = Path(map_path).expanduser().resolve()
        database_path = Path(database_path).expanduser().resolve()
        if not map_path.is_file():
            raise FileNotFoundError(map_path)
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        map_hash = sha256_file(map_path)
        if expected_map_sha256 and map_hash != expected_map_sha256:
            raise ValueError("compressed parameter map SHA256 mismatch")
        database_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = database_path.with_name(database_path.name + ".tmp")
        temporary.unlink(missing_ok=True)
        inserted = 0
        db = sqlite3.connect(temporary)
        try:
            db.execute("PRAGMA journal_mode=OFF")
            db.execute("PRAGMA synchronous=OFF")
            db.execute("PRAGMA temp_store=MEMORY")
            db.execute("CREATE TABLE metadata (name TEXT PRIMARY KEY, value TEXT NOT NULL)")
            db.execute("""CREATE TABLE tensors (
                tensor_key TEXT PRIMARY KEY,
                layer_index INTEGER,
                expert_index INTEGER,
                role TEXT NOT NULL,
                operation_family TEXT NOT NULL,
                operation_node TEXT NOT NULL,
                chromosome_name TEXT NOT NULL,
                storage_kind TEXT NOT NULL,
                stored_dtype TEXT NOT NULL,
                payload_bytes INTEGER NOT NULL,
                source_shard TEXT NOT NULL,
                paired_tensor_key TEXT,
                record_blob BLOB NOT NULL
            )""")
            pending = []
            with gzip.open(map_path, "rb") as stream:
                for line_number, raw in enumerate(stream, 1):
                    if not raw.strip():
                        continue
                    record = json.loads(raw)
                    _validate_record(record)
                    pending.append((
                        record["tensor_key"], record.get("layer_index"), record.get("expert_index"),
                        record["role"], record["operation_family"], record["operation_node"],
                        record["chromosome_name"], record["storage_kind"], record["stored_dtype"],
                        int(record["payload_bytes"]), record["source_shard"],
                        record.get("paired_tensor_key"), zlib.compress(_json_bytes(record), level=3),
                    ))
                    if len(pending) >= batch_size:
                        db.executemany("INSERT INTO tensors VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)", pending)
                        inserted += len(pending)
                        pending.clear()
            if pending:
                db.executemany("INSERT INTO tensors VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)", pending)
                inserted += len(pending)
            if expected_record_count is not None and inserted != expected_record_count:
                raise ValueError(f"parameter map record count mismatch: {inserted} != {expected_record_count}")
            db.execute("CREATE INDEX by_layer_role ON tensors(layer_index, role)")
            db.execute("CREATE INDEX by_layer_expert ON tensors(layer_index, expert_index)")
            db.execute("CREATE INDEX by_operation ON tensors(operation_family)")
            db.execute("CREATE INDEX by_chromosome ON tensors(chromosome_name)")
            metadata = {
                "schema": SQLITE_SCHEMA,
                "atlas_schema": ATLAS_SCHEMA,
                "model_id": MODEL_ID,
                "revision": REVISION,
                "index_sha256": INDEX_SHA256,
                "map_sha256": map_hash,
                "record_count": str(inserted),
            }
            db.executemany("INSERT INTO metadata(name,value) VALUES (?,?)", metadata.items())
            db.commit()
        except Exception:
            db.rollback()
            db.close()
            temporary.unlink(missing_ok=True)
            raise
        finally:
            try:
                db.close()
            except Exception:
                pass
        os.replace(temporary, database_path)
        return {
            "status": "PASS_PARAMETER_MAP_SQLITE_INDEX",
            "model_id": MODEL_ID,
            "revision": REVISION,
            "index_sha256": INDEX_SHA256,
            "map_sha256": map_hash,
            "tensor_records": inserted,
            "database_bytes": database_path.stat().st_size,
            "database_sha256": sha256_file(database_path),
            "weight_payload_bytes_indexed_only": True,
        }

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(f"file:{self.database_path}?mode=ro", uri=True)
        connection.row_factory = sqlite3.Row
        return connection

    def _check_metadata(self) -> None:
        with self._connect() as db:
            values = {row["name"]: row["value"] for row in db.execute("SELECT name,value FROM metadata")}
        if values.get("schema") != SQLITE_SCHEMA or values.get("atlas_schema") != ATLAS_SCHEMA:
            raise ValueError("SQLite index schema mismatch")
        if values.get("model_id") != MODEL_ID or values.get("revision") != REVISION:
            raise ValueError("SQLite index source model/revision mismatch")
        if values.get("index_sha256") != INDEX_SHA256:
            raise ValueError("SQLite index source index SHA256 mismatch")
        self.metadata = values

    @property
    def count(self) -> int:
        return int(self.metadata["record_count"])

    def lookup(self, tensor_key: str) -> dict[str, Any]:
        if not isinstance(tensor_key, str) or not tensor_key:
            raise ValueError("tensor_key must be a non-empty string")
        with self._connect() as db:
            row = db.execute("SELECT record_blob FROM tensors WHERE tensor_key=?", (tensor_key,)).fetchone()
        if row is None:
            raise KeyError(tensor_key)
        return json.loads(zlib.decompress(row["record_blob"]))

    def by_operation(self, operation_family: str, limit: int = 1000) -> list[dict[str, Any]]:
        if not operation_family or type(limit) is not int or limit < 1:
            raise ValueError("operation_family and a positive limit are required")
        with self._connect() as db:
            rows = db.execute(
                "SELECT record_blob FROM tensors WHERE operation_family=? ORDER BY tensor_key LIMIT ?",
                (operation_family, limit),
            ).fetchall()
        return [json.loads(zlib.decompress(row["record_blob"])) for row in rows]

    def plan_layer(self, layer_index: int, active_expert_ids: Iterable[int]) -> dict[str, Any]:
        """Resolve common layer tensors plus only the selected routed experts."""
        if type(layer_index) is not int or not 0 <= layer_index < 93:
            raise ValueError("layer_index must be in [0, 92]")
        experts = list(active_expert_ids)
        if not experts or len(experts) > 16 or len(set(experts)) != len(experts):
            raise ValueError("pass 1..16 unique active expert IDs")
        if any(type(value) is not int or not 0 <= value < 896 for value in experts):
            raise ValueError("expert IDs must be integers in [0, 895]")
        placeholders = ",".join("?" for _ in experts)
        with self._connect() as db:
            common = db.execute(
                """SELECT record_blob FROM tensors
                   WHERE layer_index=? AND role!='routed_expert'
                   ORDER BY operation_family, tensor_key""", (layer_index,)
            ).fetchall()
            routed = db.execute(
                f"""SELECT record_blob FROM tensors
                    WHERE layer_index=? AND role='routed_expert'
                    AND expert_index IN ({placeholders})
                    ORDER BY expert_index, tensor_key""",
                (layer_index, *experts),
            ).fetchall()
        records = [json.loads(zlib.decompress(row["record_blob"])) for row in common + routed]
        found_experts = {r.get("expert_index") for r in records if r.get("role") == "routed_expert"}
        missing = sorted(set(experts) - found_experts)
        if missing:
            raise ValueError(f"layer {layer_index} has no indexed tensors for experts {missing}")
        return {
            "schema": "neurocore.dynamic_layer_weight_plan.v1",
            "model_id": MODEL_ID,
            "revision": REVISION,
            "index_sha256": INDEX_SHA256,
            "layer_index": layer_index,
            "active_expert_ids": sorted(experts),
            "selected_tensor_count": len(records),
            "selected_routed_expert_tensor_count": sum(r["role"] == "routed_expert" for r in records),
            "excluded_routed_expert_count": 896 - len(experts),
            "tensor_keys": [r["tensor_key"] for r in records],
            "source_shards": sorted({r["source_shard"] for r in records}),
            "records": records,
            "payload_bytes_to_fetch": sum(int(r["payload_bytes"]) for r in records),
            "whole_checkpoint_loaded": False,
        }


class SourcePayloadReader:
    """Strict HTTP/local range reader pinned to one immutable Kimi revision."""

    def __init__(
        self,
        *,
        token: str | None = None,
        range_fetcher: Callable[[str, int, int], tuple[bytes, int]] | None = None,
        local_shard_dir: Path | None = None,
        model_id: str = MODEL_ID,
        revision: str = REVISION,
        header_cache_size: int = 2,
    ):
        if model_id != MODEL_ID or revision != REVISION:
            raise ValueError("this atlas reader is pinned to the declared Kimi checkpoint")
        self.token = token
        self.range_fetcher = range_fetcher
        self.local_shard_dir = Path(local_shard_dir).expanduser().resolve() if local_shard_dir else None
        if self.range_fetcher is None and self.local_shard_dir is None:
            self._network_fetcher_ready = False
        else:
            self._network_fetcher_ready = True
        if type(header_cache_size) is not int or header_cache_size < 0:
            raise ValueError("header_cache_size must be non-negative")
        self.header_cache_size = header_cache_size
        self._header_cache: OrderedDict[str, tuple[dict[str, Any], int, int]] = OrderedDict()

    def _fetch_range(self, shard: str, start: int, end_inclusive: int) -> tuple[bytes, int]:
        if self.range_fetcher is not None:
            data, total = self.range_fetcher(shard, start, end_inclusive)
            expected = end_inclusive - start + 1
            if len(data) != expected:
                raise ValueError(f"{shard}: range fetch returned {len(data)} bytes, expected {expected}")
            return data, total
        if self.local_shard_dir is not None:
            path = self.local_shard_dir / shard
            if not path.is_file():
                raise FileNotFoundError(path)
            total = path.stat().st_size
            if start < 0 or end_inclusive < start or end_inclusive >= total:
                raise ValueError(f"{shard}: local range outside shard")
            with path.open("rb") as stream:
                stream.seek(start)
                data = stream.read(end_inclusive - start + 1)
            if len(data) != end_inclusive - start + 1:
                raise ValueError(f"{shard}: short local range read")
            return data, total
        try:
            from huggingface_hub import hf_hub_url
            from kimi_live_checkpoint_probe import request_range
        except ImportError as exc:
            raise RuntimeError("install requests and huggingface_hub or provide a local shard mirror") from exc
        url = hf_hub_url(MODEL_ID, shard, revision=REVISION)
        return request_range(url, start, end_inclusive, self.token)

    def _header(self, record: dict[str, Any]) -> tuple[dict[str, Any], int, int]:
        shard = record["source_shard"]
        cached = self._header_cache.get(shard)
        if cached is not None:
            self._header_cache.move_to_end(shard)
            return cached
        prefix, total = self._fetch_range(shard, 0, 7)
        if len(prefix) != 8:
            raise ValueError(f"{shard}: malformed Safetensors length prefix")
        header_length = struct.unpack("<Q", prefix)[0]
        if not 2 <= header_length <= MAX_HEADER_BYTES or 8 + header_length > total:
            raise ValueError(f"{shard}: unsafe Safetensors header length {header_length}")
        raw, second_total = self._fetch_range(shard, 8, 7 + header_length)
        if second_total != total:
            raise ValueError(f"{shard}: shard size changed during header read")
        if hashlib.sha256(prefix + raw).hexdigest() != record["source_header_sha256"]:
            raise ValueError(f"{shard}: actual Safetensors header SHA256 differs from atlas")
        header = json.loads(raw.decode("utf-8").rstrip(" "))
        if not isinstance(header, dict):
            raise ValueError(f"{shard}: Safetensors header is not an object")
        data_start = 8 + header_length
        value = (header, data_start, total)
        if self.header_cache_size:
            self._header_cache[shard] = value
            self._header_cache.move_to_end(shard)
            while len(self._header_cache) > self.header_cache_size:
                self._header_cache.popitem(last=False)
        return value

    def verify_record(self, record: dict[str, Any]) -> tuple[int, int]:
        _validate_record(record)
        header, data_start, total = self._header(record)
        key = record["tensor_key"]
        metadata = header.get(key)
        if not isinstance(metadata, dict):
            raise KeyError(f"{record['source_shard']}: tensor absent from actual Safetensors header: {key}")
        if metadata.get("dtype") != record["stored_dtype"]:
            raise ValueError(f"{key}: dtype differs from actual Safetensors header")
        if metadata.get("shape") != record["stored_shape"]:
            raise ValueError(f"{key}: shape differs from actual Safetensors header")
        if metadata.get("data_offsets") != record["relative_data_offsets"]:
            raise ValueError(f"{key}: data_offsets differ from actual Safetensors header")
        start, end = record["relative_data_offsets"]
        expected = [data_start + start, data_start + end]
        if expected != record["absolute_source_range"]:
            raise ValueError(f"{key}: absolute range does not reconcile with Safetensors header")
        if expected[1] > total or expected[0] < data_start:
            raise ValueError(f"{key}: payload range exceeds shard boundaries")
        return expected[0], expected[1]

    def read_payload_to_file(
        self,
        record: dict[str, Any],
        destination: Path,
        *,
        chunk_bytes: int = 8 * 1024 * 1024,
        max_source_bytes: int = 2 * 1024**3,
    ) -> dict[str, Any]:
        if type(chunk_bytes) is not int or chunk_bytes < 1 or chunk_bytes > 64 * 1024**2:
            raise ValueError("chunk_bytes must be between 1 byte and 64 MiB")
        if int(record["payload_bytes"]) > max_source_bytes:
            raise ValueError(f"{record['tensor_key']}: source payload exceeds configured per-tensor safety limit")
        start, end = self.verify_record(record)
        destination = Path(destination).expanduser().resolve()
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(destination.name + ".tmp")
        digest = hashlib.sha256()
        bytes_written = 0
        try:
            with temporary.open("wb") as output:
                cursor = start
                total_size = None
                while cursor < end:
                    last = min(end - 1, cursor + chunk_bytes - 1)
                    data, total = self._fetch_range(record["source_shard"], cursor, last)
                    if total_size is None:
                        total_size = total
                    elif total != total_size:
                        raise ValueError(f"{record['source_shard']}: shard length changed during payload fetch")
                    if len(data) != last - cursor + 1:
                        raise ValueError(f"{record['tensor_key']}: short tensor payload range")
                    output.write(data)
                    digest.update(data)
                    bytes_written += len(data)
                    cursor = last + 1
                output.flush()
                os.fsync(output.fileno())
            if bytes_written != int(record["payload_bytes"]):
                raise ValueError(f"{record['tensor_key']}: fetched payload byte count mismatch")
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)
        return {
            "tensor_key": record["tensor_key"],
            "source_shard": record["source_shard"],
            "source_absolute_range": [start, end],
            "stored_dtype": record["stored_dtype"],
            "stored_shape": record["stored_shape"],
            "payload_bytes": bytes_written,
            "payload_sha256": digest.hexdigest(),
            "raw_payload_file": str(destination),
            "header_verified_against_atlas": True,
        }


def decode_e8m0_scale(code: int) -> float:
    if isinstance(code, bool) or not isinstance(code, int) or not 0 <= code <= 255:
        raise ValueError("E8M0 scale must be a U8 value")
    if code == 255:
        raise ValueError("E8M0 code 255 is reserved for NaN")
    return math.ldexp(1.0, code - 127)


def decode_mxfp4_group(packed_16_bytes: bytes, scale_code: int) -> tuple[float, ...]:
    if len(packed_16_bytes) != 16:
        raise ValueError("one MXFP4 group requires exactly 16 packed bytes")
    scale = decode_e8m0_scale(scale_code)
    values = []
    for byte in packed_16_bytes:
        for nibble in (byte & 0x0F, (byte >> 4) & 0x0F):
            value = E2M1_MAGNITUDES[nibble & 0x07] * scale
            if nibble & 0x08:
                value = -value
            if not math.isfinite(value) or abs(value) > MAX_F32:
                raise ValueError("decoded MXFP4 value cannot be represented as finite float32")
            values.append(value)
    return tuple(values)


def decode_mxfp4_files(
    packed_path: Path,
    scale_path: Path,
    packed_shape: list[int],
    scale_shape: list[int],
    output_path: Path,
    *,
    max_output_bytes: int = 2 * 1024**3,
) -> dict[str, Any]:
    if len(packed_shape) < 2 or not scale_shape:
        raise ValueError("MXFP4 packed/scale shapes must be non-empty and packed rank >= 2")
    if any(type(v) is not int or v < 1 for v in packed_shape + scale_shape):
        raise ValueError("MXFP4 shapes must contain positive integers")
    logical_width = packed_shape[-1] * 2
    if logical_width % GROUP_SIZE:
        raise ValueError("MXFP4 logical width must be divisible by 32")
    expected_scale_shape = packed_shape[:-1] + [logical_width // GROUP_SIZE]
    if scale_shape != expected_scale_shape:
        raise ValueError(f"scale shape {scale_shape} differs from expected {expected_scale_shape}")
    rows = math.prod(packed_shape[:-1])
    packed_row_bytes, scale_row_bytes = packed_shape[-1], scale_shape[-1]
    packed_path, scale_path = Path(packed_path), Path(scale_path)
    expected_packed_bytes = rows * packed_row_bytes
    expected_scale_bytes = rows * scale_row_bytes
    if packed_path.stat().st_size != expected_packed_bytes or scale_path.stat().st_size != expected_scale_bytes:
        raise ValueError("MXFP4 raw payload file sizes do not match declared shapes")
    decoded_bytes = rows * logical_width * 4
    if decoded_bytes > max_output_bytes:
        raise ValueError(f"decoded output {decoded_bytes} exceeds configured limit {max_output_bytes}")
    output_path = Path(output_path).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(output_path.name + ".tmp")
    packed_hash, scale_hash, decoded_hash = hashlib.sha256(), hashlib.sha256(), hashlib.sha256()
    written = 0
    try:
        with packed_path.open("rb") as packed, scale_path.open("rb") as scales, temporary.open("wb") as output:
            for row in range(rows):
                packed_row = packed.read(packed_row_bytes)
                scale_row = scales.read(scale_row_bytes)
                if len(packed_row) != packed_row_bytes or len(scale_row) != scale_row_bytes:
                    raise ValueError(f"MXFP4 truncated at row {row}")
                packed_hash.update(packed_row)
                scale_hash.update(scale_row)
                for group_index, scale_code in enumerate(scale_row):
                    group = packed_row[group_index * 16:(group_index + 1) * 16]
                    encoded = struct.pack("<32f", *decode_mxfp4_group(group, scale_code))
                    output.write(encoded)
                    decoded_hash.update(encoded)
                    written += len(encoded)
            output.flush()
            os.fsync(output.fileno())
        if written != decoded_bytes or temporary.stat().st_size != decoded_bytes:
            raise ValueError("MXFP4 decoded output byte count mismatch")
        os.replace(temporary, output_path)
    finally:
        temporary.unlink(missing_ok=True)
    return {
        "decoded_shape": packed_shape[:-1] + [logical_width],
        "decoded_dtype": "little-endian-float32",
        "decoded_bytes": written,
        "packed_sha256": packed_hash.hexdigest(),
        "scale_sha256": scale_hash.hexdigest(),
        "decoded_sha256": decoded_hash.hexdigest(),
        "decoded_file": str(output_path),
        "full_tensor_held_in_ram": False,
    }


class DynamicWeightMaterializer:
    """Create only requested weights into local files, never load the whole model."""

    def __init__(self, resolver: ParameterMapResolver, reader: SourcePayloadReader | None = None):
        self.resolver = resolver
        self.reader = reader or SourcePayloadReader()

    def materialize(
        self,
        tensor_key: str,
        output_path: Path,
        *,
        chunk_bytes: int = 8 * 1024 * 1024,
        max_source_bytes: int = 2 * 1024**3,
        max_output_bytes: int = 2 * 1024**3,
    ) -> dict[str, Any]:
        record = self.resolver.lookup(tensor_key)
        if record["storage_kind"] == "mxfp4_e8m0_scale":
            raise ValueError("request the paired .weight_packed tensor; scales are materialized with it")
        output_path = Path(output_path).expanduser().resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if record["storage_kind"] == "native":
            raw = self.reader.read_payload_to_file(
                record, output_path, chunk_bytes=chunk_bytes, max_source_bytes=max_source_bytes
            )
            return {
                "status": "PASS_NATIVE_WEIGHT_MATERIALIZED",
                "tensor_key": tensor_key,
                "stored_dtype": record["stored_dtype"],
                "shape": record["stored_shape"],
                "output_dtype": record["stored_dtype"],
                "output_file": str(output_path),
                "output_bytes": raw["payload_bytes"],
                "output_sha256": raw["payload_sha256"],
                "source": raw,
                "source_payload_preserved_bit_exactly": True,
                "full_checkpoint_loaded": False,
            }
        if record["storage_kind"] != "mxfp4_packed":
            raise ValueError(f"unsupported request storage kind: {record['storage_kind']}")
        scale = self.resolver.lookup(record["paired_tensor_key"])
        if scale["storage_kind"] != "mxfp4_e8m0_scale":
            raise ValueError("paired scale record has an unexpected storage kind")
        if scale["paired_tensor_key"] != tensor_key:
            raise ValueError("MXFP4 packed/scale tensor links are not reciprocal")
        expected_scale_shape = record["stored_shape"][:-1] + [record["stored_shape"][-1] * 2 // GROUP_SIZE]
        if scale["stored_shape"] != expected_scale_shape:
            raise ValueError("MXFP4 scale tensor shape does not match packed tensor")
        source_total = int(record["payload_bytes"]) + int(scale["payload_bytes"])
        if source_total > max_source_bytes:
            raise ValueError("MXFP4 packed/scale pair exceeds configured source byte limit")
        with tempfile.TemporaryDirectory(prefix="neurocore-materialize-", dir=output_path.parent) as work:
            packed_path = Path(work) / "packed.u8"
            scale_path = Path(work) / "scale.u8"
            packed_source = self.reader.read_payload_to_file(
                record, packed_path, chunk_bytes=chunk_bytes, max_source_bytes=max_source_bytes
            )
            scale_source = self.reader.read_payload_to_file(
                scale, scale_path, chunk_bytes=chunk_bytes, max_source_bytes=max_source_bytes
            )
            decoded = decode_mxfp4_files(
                packed_path, scale_path, record["stored_shape"], scale["stored_shape"], output_path,
                max_output_bytes=max_output_bytes,
            )
        return {
            "status": "PASS_MXFP4_WEIGHT_MATERIALIZED",
            "tensor_key": tensor_key,
            "paired_scale_tensor_key": scale["tensor_key"],
            "stored_dtype": "U8+E8M0",
            "stored_shape": record["stored_shape"],
            "output_dtype": decoded["decoded_dtype"],
            "output_shape": decoded["decoded_shape"],
            "output_file": decoded["decoded_file"],
            "output_bytes": decoded["decoded_bytes"],
            "output_sha256": decoded["decoded_sha256"],
            "packed_source": packed_source,
            "scale_source": scale_source,
            "decoded": decoded,
            "source_payload_preserved": True,
            "full_checkpoint_loaded": False,
        }


def _parse_expert_ids(value: str) -> list[int]:
    try:
        return [int(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("experts must be comma-separated integer IDs") from exc


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    index = sub.add_parser("build-index")
    index.add_argument("--map", type=Path, required=True)
    index.add_argument("--database", type=Path, required=True)
    index.add_argument("--expected-record-count", type=int, default=None)
    index.add_argument("--expected-map-sha256", default=None)
    plan = sub.add_parser("plan-layer")
    plan.add_argument("--database", type=Path, required=True)
    plan.add_argument("--layer", type=int, required=True)
    plan.add_argument("--experts", type=_parse_expert_ids, required=True)
    plan.add_argument("--output", type=Path, required=True)
    materialize = sub.add_parser("materialize")
    materialize.add_argument("--database", type=Path, required=True)
    materialize.add_argument("--tensor-key", required=True)
    materialize.add_argument("--output", type=Path, required=True)
    materialize.add_argument("--token", default=os.environ.get("HF_TOKEN"))
    materialize.add_argument("--local-shard-dir", type=Path, default=None)
    materialize.add_argument("--chunk-mib", type=int, default=8)
    args = parser.parse_args()
    if args.command == "build-index":
        report = ParameterMapResolver.build_index(
            args.map, args.database,
            expected_record_count=args.expected_record_count,
            expected_map_sha256=args.expected_map_sha256,
        )
    elif args.command == "plan-layer":
        resolver = ParameterMapResolver(args.database)
        report = resolver.plan_layer(args.layer, args.experts)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        report = {k: v for k, v in report.items() if k != "records"}
        report["report_file"] = str(args.output)
    else:
        if args.chunk_mib < 1 or args.chunk_mib > 64:
            raise ValueError("--chunk-mib must be between 1 and 64")
        resolver = ParameterMapResolver(args.database)
        reader = SourcePayloadReader(token=args.token, local_shard_dir=args.local_shard_dir)
        report = DynamicWeightMaterializer(resolver, reader).materialize(
            args.tensor_key, args.output, chunk_bytes=args.chunk_mib * 1024 * 1024
        )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
