#!/usr/bin/env python3
"""Local-only bounded-memory MXFP4 tensor access; no network and no weight writes."""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

try:
    from kimi_mxfp4_decoder import PACKED_SUFFIX, SCALE_SUFFIX, decode_mxfp4_group
except ImportError:
    from .kimi_mxfp4_decoder import PACKED_SUFFIX, SCALE_SUFFIX, decode_mxfp4_group

MODEL_ID = "moonshotai/Kimi-K3.1-Pro"
REVISION = "c51ef0766d2cef8b78c972f97710245f9866c939"
INDEX_SHA256 = "6500b553254ae3955e19bbf93d8cf3eee17101df4430493b33ce44d8ea1e2925"
CATALOG_SCHEMA = "neurocore.kimi.global_atom_fabric.tensor_map.v1"
GROUP_VALUES = 32
PACKED_BYTES_PER_GROUP = 16
DTYPE_BYTES = {
    "U8": 1, "I8": 1, "BOOL": 1,
    "U16": 2, "I16": 2, "F16": 2, "BF16": 2,
    "U32": 4, "I32": 4, "F32": 4,
    "U64": 8, "I64": 8, "F64": 8,
}


class LocalWeightError(RuntimeError):
    """Invalid local tensor map, shard, tensor pair, or byte range."""


class LocalWeightUnavailable(LocalWeightError):
    """Required local shard is absent; remote fallback is deliberately disabled."""


def _shape(value: Any, name: str) -> list[int]:
    if (not isinstance(value, list) or not value
            or any(type(x) is not int or x <= 0 for x in value)):
        raise LocalWeightError(f"{name}: shape must contain positive integer dimensions")
    return value


class LocalOnlyKimiRuntime:
    """Read local Safetensors byte ranges and decode only requested MXFP4 groups."""

    def __init__(self, catalog: dict[str, Any], shard_paths: Mapping[str, Path | str],
                 *, max_groups_per_read: int = 256,
                 max_output_elements: int = 1_000_000) -> None:
        if not isinstance(catalog, dict) or catalog.get("schema") != CATALOG_SCHEMA:
            raise LocalWeightError("unsupported tensor-map catalog schema")
        if catalog.get("model_id") != MODEL_ID or catalog.get("revision") != REVISION:
            raise LocalWeightError("catalog does not match pinned source revision")
        if catalog.get("index_sha256") != INDEX_SHA256:
            raise LocalWeightError("catalog source index SHA-256 mismatch")
        if not isinstance(catalog.get("tensors"), dict) or not isinstance(catalog.get("shards"), dict):
            raise LocalWeightError("catalog is missing tensor/shard inventory")
        if type(max_groups_per_read) is not int or not 1 <= max_groups_per_read <= 4096:
            raise ValueError("max_groups_per_read must be in 1..4096")
        if type(max_output_elements) is not int or max_output_elements < 1:
            raise ValueError("max_output_elements must be positive")
        self.catalog = catalog
        self.shard_paths = {str(k): Path(v) for k, v in shard_paths.items()}
        self.max_groups_per_read = max_groups_per_read
        self.max_output_elements = max_output_elements
        self._verified: set[str] = set()
        self._headers: dict[str, dict[str, Any]] = {}
        self._bytes_read = self._range_reads = self._decoded_values = self._header_bytes = 0

    @classmethod
    def from_shard_directory(cls, catalog: dict[str, Any], directory: Path | str,
                             **kwargs: Any) -> "LocalOnlyKimiRuntime":
        root = Path(directory)
        shards = catalog.get("shards", {}) if isinstance(catalog, dict) else {}
        if not isinstance(shards, dict):
            raise LocalWeightError("catalog shard inventory is invalid")
        paths = {}
        for name in shards:
            if not isinstance(name, str) or Path(name).name != name or not name.endswith(".safetensors"):
                raise LocalWeightError("catalog contains unsafe shard filename")
            paths[name] = root / name
        return cls(catalog, paths, **kwargs)

    def _local_shard(self, name: str) -> tuple[Path, dict[str, Any]]:
        if not isinstance(name, str) or Path(name).name != name:
            raise LocalWeightError("unsafe shard name")
        shard = self.catalog["shards"].get(name)
        path = self.shard_paths.get(name)
        if not isinstance(shard, dict):
            raise LocalWeightError(f"{name}: shard absent from tensor map")
        if path is None or not path.is_file():
            raise LocalWeightUnavailable(f"{name}: local shard missing; network fallback is disabled")
        try:
            total = int(shard["shard_size"])
            header_bytes = int(shard["data_start"])
            expected_hash = shard["header_sha256"]
        except (KeyError, TypeError, ValueError) as exc:
            raise LocalWeightError(f"{name}: incomplete shard locator") from exc
        if total <= 0 or header_bytes < 8 or header_bytes > total or path.stat().st_size != total:
            raise LocalWeightError(f"{name}: local shard size/header boundaries mismatch")
        if name not in self._verified:
            if not isinstance(expected_hash, str) or len(expected_hash) != 64:
                raise LocalWeightError(f"{name}: missing header SHA-256")
            with path.open("rb") as stream:
                header = stream.read(header_bytes)
            if (len(header) != header_bytes
                    or int.from_bytes(header[:8], "little") + 8 != header_bytes
                    or hashlib.sha256(header).hexdigest() != expected_hash):
                raise LocalWeightError(f"{name}: local Safetensors header verification failed")
            try:
                parsed = json.loads(header[8:])
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise LocalWeightError(f"{name}: Safetensors header is not valid JSON") from exc
            if not isinstance(parsed, dict):
                raise LocalWeightError(f"{name}: Safetensors header root must be an object")
            for key, item in parsed.items():
                if key == "__metadata__":
                    if not isinstance(item, dict):
                        raise LocalWeightError(f"{name}: Safetensors metadata must be an object")
                elif not isinstance(key, str) or not isinstance(item, dict):
                    raise LocalWeightError(f"{name}: malformed Safetensors tensor header")
            self._headers[name] = parsed
            self._header_bytes += len(header)
            self._verified.add(name)
        return path, shard

    def _record(self, name: str) -> dict[str, Any]:
        row = self.catalog["tensors"].get(name)
        if not isinstance(row, dict) or row.get("name") != name:
            raise KeyError(f"tensor not present in local map: {name}")
        shard_name = row.get("shard")
        shard = self.catalog["shards"].get(shard_name) if isinstance(shard_name, str) else None
        if not isinstance(shard, dict) or Path(shard_name).name != shard_name:
            raise LocalWeightError(f"{name}: invalid shard locator")
        try:
            data_start, shard_size = int(shard["data_start"]), int(shard["shard_size"])
            start, end = row["data_offsets"]
            payload_start, payload_end = int(row["payload_start"]), int(row["payload_end"])
            payload_bytes = int(row["payload_bytes"])
        except (KeyError, TypeError, ValueError) as exc:
            raise LocalWeightError(f"{name}: incomplete byte locator") from exc
        if (type(start) is not int or type(end) is not int or start < 0 or end <= start
                or end - start != payload_bytes or payload_start != data_start + start
                or payload_end != data_start + end or payload_end > shard_size):
            raise LocalWeightError(f"{name}: relative/absolute offsets do not reconcile")
        shape = _shape(row.get("shape"), name)
        dtype = row.get("dtype")
        width = DTYPE_BYTES.get(dtype)
        if width is None or math.prod(shape) * width != payload_bytes:
            raise LocalWeightError(f"{name}: dtype/shape byte count does not match payload")
        return row

    def _read_range(self, name: str, offset: int, length: int) -> bytes:
        row = self._record(name)
        size = int(row["payload_bytes"])
        if type(offset) is not int or type(length) is not int or offset < 0 or length <= 0 or offset + length > size:
            raise LocalWeightError(f"{name}: byte range outside tensor payload")
        path, _ = self._local_shard(row["shard"])
        header_row = self._headers.get(row["shard"], {}).get(name)
        if not isinstance(header_row, dict):
            raise LocalWeightError(f"{name}: tensor is absent from verified Safetensors header")
        if (header_row.get("dtype") != row.get("dtype")
                or header_row.get("shape") != row.get("shape")
                or header_row.get("data_offsets") != row.get("data_offsets")):
            raise LocalWeightError(f"{name}: catalog dtype/shape/offsets do not match Safetensors header")
        with path.open("rb") as stream:
            stream.seek(int(row["payload_start"]) + offset)
            data = stream.read(length)
        if len(data) != length:
            raise LocalWeightError(f"{name}: truncated local byte range")
        self._bytes_read += len(data)
        self._range_reads += 1
        return data

    def _pair(self, packed_name: str) -> tuple[dict[str, Any], dict[str, Any], int, int]:
        if not isinstance(packed_name, str) or not packed_name.endswith(PACKED_SUFFIX):
            raise LocalWeightError("MXFP4 key must end with .weight_packed")
        scale_name = packed_name[:-len(PACKED_SUFFIX)] + SCALE_SUFFIX
        packed = self._record(packed_name)
        scale = self._record(scale_name)
        if packed.get("storage_kind") != "mxfp4_packed" or scale.get("storage_kind") != "mxfp4_e8m0_scale":
            raise LocalWeightError(f"{packed_name}: packed/scale storage-kind mismatch")
        if packed.get("layer") != scale.get("layer") or packed.get("expert") != scale.get("expert"):
            raise LocalWeightError(f"{packed_name}: packed/scale layer/expert mismatch")
        ps, ss = _shape(packed.get("shape"), packed_name), _shape(scale.get("shape"), scale_name)
        if len(ps) < 2 or len(ss) != len(ps) or packed.get("dtype") != "U8" or scale.get("dtype") != "U8":
            raise LocalWeightError(f"{packed_name}: invalid MXFP4 pair rank/dtype")
        rows, row_bytes = math.prod(ps[:-1]), ps[-1]
        if row_bytes % PACKED_BYTES_PER_GROUP:
            raise LocalWeightError(f"{packed_name}: packed width is not group aligned")
        groups = row_bytes // PACKED_BYTES_PER_GROUP
        if ss != ps[:-1] + [groups]:
            raise LocalWeightError(f"{packed_name}: scale shape does not match packed width")
        if (int(packed["payload_bytes"]) != rows * row_bytes
                or int(scale["payload_bytes"]) != rows * groups):
            raise LocalWeightError(f"{packed_name}: packed/scale payload sizes mismatch")
        return packed, scale, rows, groups

    def tensor_shape(self, packed_name: str) -> list[int]:
        packed, _, _, _ = self._pair(packed_name)
        shape = list(packed["shape"])
        shape[-1] *= 2
        return shape

    def iter_mxfp4_groups(self, packed_name: str, row_index: int,
                          group_start: int, group_count: int) -> Iterable[tuple[float, ...]]:
        packed, scale, rows, groups = self._pair(packed_name)
        if any(type(x) is not int for x in (row_index, group_start, group_count)):
            raise ValueError("row/group coordinates must be integers")
        if not 0 <= row_index < rows or group_start < 0 or group_count <= 0 or group_start + group_count > groups:
            raise LocalWeightError("requested MXFP4 group range outside tensor bounds")
        row_bytes = int(packed["shape"][-1])
        cursor = 0
        while cursor < group_count:
            take = min(self.max_groups_per_read, group_count - cursor)
            group_id = group_start + cursor
            packed_offset = row_index * row_bytes + group_id * PACKED_BYTES_PER_GROUP
            scale_offset = row_index * groups + group_id
            packed_data = self._read_range(packed_name, packed_offset, take * PACKED_BYTES_PER_GROUP)
            scale_data = self._read_range(scale["name"], scale_offset, take)
            for i, scale_code in enumerate(scale_data):
                left = i * PACKED_BYTES_PER_GROUP
                decoded = decode_mxfp4_group(
                    packed_data[left:left + PACKED_BYTES_PER_GROUP], scale_code
                )
                self._decoded_values += GROUP_VALUES
                yield decoded
            cursor += take

    def iter_matvec(self, packed_name: str, vector: Sequence[float]) -> Iterable[float]:
        _, _, rows, groups = self._pair(packed_name)
        columns = groups * GROUP_VALUES
        if len(vector) != columns:
            raise ValueError(f"input vector length {len(vector)} != tensor columns {columns}")
        values = []
        for item in vector:
            if isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(float(item)):
                raise ValueError("input vector must contain finite numeric values")
            values.append(float(item))
        for row in range(rows):
            total = 0.0
            col = 0
            for decoded_group in self.iter_mxfp4_groups(packed_name, row, 0, groups):
                for weight in decoded_group:
                    total += weight * values[col]
                    col += 1
            yield total

    def matvec(self, packed_name: str, vector: Sequence[float]) -> list[float]:
        _, _, rows, _ = self._pair(packed_name)
        if rows > self.max_output_elements:
            raise LocalWeightError(f"output elements {rows} exceed limit {self.max_output_elements}")
        return list(self.iter_matvec(packed_name, vector))

    def read_native_bytes(self, tensor_name: str, byte_offset: int, byte_length: int) -> bytes:
        row = self._record(tensor_name)
        if row.get("storage_kind", "native") != "native":
            raise LocalWeightError(f"{tensor_name}: not a native tensor")
        return self._read_range(tensor_name, byte_offset, byte_length)

    @staticmethod
    def _decode_native_values(raw: bytes, dtype: str) -> list[float]:
        import struct
        formats = {"F16": "e", "F32": "f", "F64": "d",
                   "I8": "b", "U8": "B", "I16": "h", "U16": "H",
                   "I32": "i", "U32": "I", "I64": "q", "U64": "Q"}
        if dtype == "BF16":
            if len(raw) % 2:
                raise LocalWeightError("BF16 byte span has an odd length")
            words = struct.unpack("<" + "H" * (len(raw) // 2), raw)
            return [struct.unpack("<f", struct.pack("<I", word << 16))[0] for word in words]
        code = formats.get(dtype)
        if code is None:
            raise LocalWeightError(f"native dtype {dtype!r} is not supported by CPU decoder")
        width = DTYPE_BYTES[dtype]
        if len(raw) % width:
            raise LocalWeightError(f"{dtype} byte span is not element aligned")
        return [float(x) for x in struct.unpack("<" + code * (len(raw) // width), raw)]

    def native_tensor_shape(self, tensor_name: str) -> list[int]:
        """Return the rank/shape from the validated local tensor-map record."""
        row = self._record(tensor_name)
        if row.get("storage_kind", "native") != "native":
            raise LocalWeightError(f"{tensor_name}: expected native tensor storage")
        shape = _shape(row.get("shape"), tensor_name)
        return list(shape)

    def native_vector(self, tensor_name: str) -> list[float]:
        """Read one complete local native rank-1 tensor as finite CPU values."""
        row = self._record(tensor_name)
        if row.get("storage_kind", "native") != "native":
            raise LocalWeightError(f"{tensor_name}: expected native tensor storage")
        shape = _shape(row.get("shape"), tensor_name)
        if len(shape) != 1:
            raise LocalWeightError(f"{tensor_name}: native_vector requires a rank-1 tensor")
        elements = shape[0]
        if elements > self.max_output_elements:
            raise LocalWeightError(
                f"{tensor_name}: {elements} vector elements exceed limit {self.max_output_elements}"
            )
        dtype = row["dtype"]
        width = DTYPE_BYTES[dtype]
        raw = self._read_range(tensor_name, 0, elements * width)
        values = self._decode_native_values(raw, dtype)
        if len(values) != elements or any(not math.isfinite(value) for value in values):
            raise LocalWeightError(f"{tensor_name}: native vector contains invalid values")
        return values

    def native_matvec(self, tensor_name: str, vector: Sequence[float]) -> list[float]:
        """Execute a bounded-memory CPU matvec for a native BF16/F16/F32 matrix."""
        row = self._record(tensor_name)
        if row.get("storage_kind", "native") != "native":
            raise LocalWeightError(f"{tensor_name}: router matrix must use native storage")
        shape = _shape(row.get("shape"), tensor_name)
        if len(shape) != 2:
            raise LocalWeightError(f"{tensor_name}: native matvec requires a rank-2 matrix")
        rows, columns = shape
        dtype = row["dtype"]
        width = DTYPE_BYTES[dtype]
        if len(vector) != columns:
            raise ValueError(f"input vector length {len(vector)} != matrix columns {columns}")
        values = []
        for item in vector:
            if isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(float(item)):
                raise ValueError("input vector must contain finite numeric values")
            values.append(float(item))
        if rows > self.max_output_elements:
            raise LocalWeightError(f"output elements {rows} exceed limit {self.max_output_elements}")
        output = []
        for row_index in range(rows):
            raw = self._read_range(tensor_name, row_index * columns * width, columns * width)
            weights = self._decode_native_values(raw, dtype)
            output.append(math.fsum(weight * value for weight, value in zip(weights, values)))
        if any(not math.isfinite(value) for value in output):
            raise LocalWeightError("native matvec produced non-finite router logits")
        return output

    def stats(self) -> dict[str, int]:
        return {
            "network_calls": 0, "weight_bytes_written": 0, "cache_bytes": 0,
            "local_payload_bytes_read": self._bytes_read,
            "local_range_reads": self._range_reads,
            "local_header_bytes_verified": self._header_bytes,
            "decoded_values_generated": self._decoded_values,
            "verified_local_shards": len(self._verified),
        }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--local-shard-dir", type=Path, required=True)
    parser.add_argument("--tensor-key", required=True)
    parser.add_argument("--vector-json", type=Path, required=True)
    args = parser.parse_args()
    catalog = json.loads(args.catalog.read_text(encoding="utf-8"))
    vector = json.loads(args.vector_json.read_text(encoding="utf-8"))
    if not isinstance(vector, list):
        raise ValueError("vector JSON must contain an array")
    runtime = LocalOnlyKimiRuntime.from_shard_directory(catalog, args.local_shard_dir)
    output = runtime.matvec(args.tensor_key, vector)
    print(json.dumps({
        "status": "PASS_LOCAL_ONLY_MXFP4_CPU_MATVEC",
        "tensor_key": args.tensor_key,
        "decoded_shape": runtime.tensor_shape(args.tensor_key),
        "output": output,
        "runtime": runtime.stats(),
        "full_transformer_generation": False,
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
