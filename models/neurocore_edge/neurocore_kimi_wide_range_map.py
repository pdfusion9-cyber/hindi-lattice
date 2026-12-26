#!/usr/bin/env python3
"""Build an executable wide-range tensor genome from the full Kimi NCMAP catalog.

The genome stores no checkpoint payload. It stores a deterministic recipe for
addressing native byte tiles and MXFP4 32-value groups, including the paired
scale-byte address. A runtime can fetch only the exact ranges it needs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import struct
import tempfile
import zlib
from pathlib import Path
from typing import Any, Iterable

from neurocore_kimi_ondemand_loader import EXPECTED_INDEX_SHA256, MODEL_ID, REVISION

MAGIC = b"NCWIDE1\0"
SCHEMA = "neurocore.kimi.wide_range_tensor_genome.v1"
GROUP_SIZE = 32
PACKED_SUFFIX = ".weight_packed"
SCALE_SUFFIX = ".weight_scale"
DTYPE_BYTES = {\n    "BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1, "F8_E8M0": 1,\n    "U16": 2, "I16": 2, "F16": 2, "BF16": 2,\n    "U32": 4, "I32": 4, "F32": 4,\n    "U64": 8, "I64": 8, "F64": 8,\n}
E2M1_MAGNITUDES = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


class WideRangeMapError(ValueError):
    """Invalid source catalog, tensor locator or wide-range genome."""


def canonical_json(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True,
        separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def stable_id(prefix: str, *parts: str) -> str:
    return prefix + hashlib.sha256("\0".join(parts).encode("utf-8")).hexdigest()


def _shape_numel(shape: Any, name: str) -> int:
    if not isinstance(shape, list) or not shape:
        raise WideRangeMapError(f"{name}: shape must be a non-empty list")
    if any(type(x) is not int or x <= 0 for x in shape):
        raise WideRangeMapError(f"{name}: dimensions must be positive integers")
    return math.prod(shape)


def _locator(catalog: dict[str, Any], name: str, record: dict[str, Any]) -> dict[str, Any]:
    shard_name = record.get("shard")
    shard = catalog["shards"].get(shard_name)
    if not isinstance(shard, dict):
        raise WideRangeMapError(f"{name}: missing shard record")
    start_end = record.get("data_offsets")
    if not isinstance(start_end, list) or len(start_end) != 2 or any(type(x) is not int for x in start_end):
        raise WideRangeMapError(f"{name}: invalid relative data offsets")
    start, end = start_end
    data_start = int(shard["data_start"])
    shard_size = int(shard["shard_size"])
    absolute_start, absolute_end = int(record["payload_start"]), int(record["payload_end"])
    size = int(record["payload_bytes"])
    if (start < 0 or end <= start or end - start != size
            or absolute_start != data_start + start
            or absolute_end != data_start + end
            or absolute_end > shard_size):
        raise WideRangeMapError(f"{name}: relative and absolute byte locators do not reconcile")
    return {
        "shard": shard_name,
        "relative_start": start,
        "relative_end_exclusive": end,
        "absolute_start": absolute_start,
        "absolute_end_exclusive": absolute_end,
        "payload_bytes": size,
        "shard_size": shard_size,
        "header_bytes": data_start,
        "header_sha256": shard.get("header_sha256"),
    }


def _validate_mxfp4_pair(catalog: dict[str, Any], packed_name: str, packed: dict[str, Any]) -> tuple[str, dict[str, Any], dict[str, Any]]:
    scale_name = packed_name[:-len(PACKED_SUFFIX)] + SCALE_SUFFIX
    scale = catalog["tensors"].get(scale_name)
    if not isinstance(scale, dict):
        raise WideRangeMapError(f"{packed_name}: paired E8M0 scale tensor is missing")
    packed_shape = packed.get("shape")
    scale_shape = scale.get("shape")
    if packed.get("storage_kind") != "mxfp4_packed" or scale.get("storage_kind") != "mxfp4_e8m0_scale":
        raise WideRangeMapError(f"{packed_name}: storage-kind pairing mismatch")
    if packed.get("dtype") != "U8" or scale.get("dtype") != "U8":
        raise WideRangeMapError(f"{packed_name}: MXFP4 packed and scale storage must both be U8")
    if packed.get("layer") != scale.get("layer") or packed.get("expert") != scale.get("expert"):
        raise WideRangeMapError(f"{packed_name}: packed/scale layer or expert identity mismatch")
    if len(packed_shape) < 2 or len(scale_shape) != len(packed_shape):
        raise WideRangeMapError(f"{packed_name}: MXFP4 matrix pair rank mismatch")
    logical_columns = packed_shape[-1] * 2
    if logical_columns % GROUP_SIZE:
        raise WideRangeMapError(f"{packed_name}: logical width is not divisible by group size 32")
    expected_scale_shape = packed_shape[:-1] + [logical_columns // GROUP_SIZE]
    if scale_shape != expected_scale_shape:
        raise WideRangeMapError(
            f"{packed_name}: scale shape {scale_shape} != expected {expected_scale_shape}"
        )
    rows = math.prod(packed_shape[:-1])
    groups_per_row = logical_columns // GROUP_SIZE
    if int(packed["payload_bytes"]) != rows * packed_shape[-1]:
        raise WideRangeMapError(f"{packed_name}: packed byte count does not match shape")
    if int(scale["payload_bytes"]) != rows * groups_per_row:
        raise WideRangeMapError(f"{packed_name}: scale byte count does not match shape")
    return scale_name, packed, scale


def _wide_tensor_record(catalog: dict[str, Any], name: str, record: dict[str, Any],
                        tile_bytes: int) -> dict[str, Any]:
    locator = _locator(catalog, name, record)
    shape = list(record["shape"])
    dtype = str(record["dtype"])
    if dtype not in DTYPE_BYTES:
        raise WideRangeMapError(f"{name}: unsupported dtype {dtype}")
    numel = _shape_numel(shape, name)
    if numel * DTYPE_BYTES[dtype] != locator["payload_bytes"]:
        raise WideRangeMapError(f"{name}: dtype/shape/payload byte mismatch")
    gene_id = stable_id("NCGF1-GENE:", MODEL_ID, REVISION, name)
    common = {
        "gene_id": gene_id,
        "tensor_key": name,
        "role": record.get("role"),
        "layer": record.get("layer"),
        "expert": record.get("expert"),
        "shared_expert": record.get("shared_expert"),
        "stored_dtype": dtype,
        "stored_shape": shape,
        "stored_elements": numel,
        "storage_kind": record.get("storage_kind", "native"),
        "source": locator,
    }
    tile_count = (locator["payload_bytes"] + tile_bytes - 1) // tile_bytes
    common["native_byte_tile_formula"] = {
        "scheme": "row-major-flat-byte-spans",
        "tile_bytes": tile_bytes,
        "tile_count": tile_count,
        "tile_start": "payload_start + tile_index * tile_bytes",
        "tile_length": "min(tile_bytes, payload_bytes - tile_index * tile_bytes)",
        "no_tile_payload_embedded": True,
    }

    if name.endswith(PACKED_SUFFIX):
        scale_name, packed, scale = _validate_mxfp4_pair(catalog, name, record)
        logical_shape = shape[:-1] + [shape[-1] * 2]
        rows = math.prod(shape[:-1])
        groups_per_row = logical_shape[-1] // GROUP_SIZE
        scale_locator = _locator(catalog, scale_name, scale)
        common["quantized_tensor"] = {
            "format": "MXFP4_E2M1_with_E8M0_scales",
            "quant_method": "compressed-tensors",
            "group_size": GROUP_SIZE,
            "logical_shape": logical_shape,
            "logical_elements": rows * logical_shape[-1],
            "group_count": rows * groups_per_row,
            "groups_per_row": groups_per_row,
            "packed_row_bytes": shape[-1],
            "scale_row_bytes": groups_per_row,
            "packed_bytes_per_group": 16,
            "scale_bytes_per_group": 1,
            "values_per_group": GROUP_SIZE,
            "values_per_packed_byte": 2,
            "nibble_order": "low_nibble_first_then_high_nibble",
            "e2m1_magnitudes": E2M1_MAGNITUDES,
            "sign_bit": 8,
            "e8m0_scale_formula": "2 ** (scale_code - 127)",
            "e8m0_reserved_code": 255,
            "paired_scale_gene_id": stable_id("NCGF1-GENE:", MODEL_ID, REVISION, scale_name),
            "paired_scale_tensor_key": scale_name,
            "paired_scale_source": scale_locator,
            "group_address_formula": {
                "input": ["row_index", "group_index"],
                "packed_relative_byte_start": "row_index * packed_row_bytes + group_index * 16",
                "packed_relative_byte_end_exclusive": "packed_relative_byte_start + 16",
                "scale_relative_byte_start": "row_index * groups_per_row + group_index",
                "scale_relative_byte_end_exclusive": "scale_relative_byte_start + 1",
                "bounds": "0 <= row_index < rows; 0 <= group_index < groups_per_row",
                "decode_output": "32 little-endian float32 values",
            },
            "tile_address_formula": {
                "input": ["row_index", "group_start", "group_count"],
                "packed_range_bytes": "16 * group_count",
                "scale_range_bytes": "group_count",
                "one_scale_byte_per_32_logical_values": True,
            },
            "payload_materialization": "range_fetch_packed_and_scale_then_decode_group",
        }
        common["native_byte_tile_formula"]["used_for_quantized_source"] = False
    elif name.endswith(SCALE_SUFFIX):
        packed_name = name[:-len(SCALE_SUFFIX)] + PACKED_SUFFIX
        packed = catalog["tensors"].get(packed_name)
        if not isinstance(packed, dict):
            raise WideRangeMapError(f"{name}: scale tensor has no paired packed tensor")
        _validate_mxfp4_pair(catalog, packed_name, packed)
        common["scale_for_gene_id"] = stable_id("NCGF1-GENE:", MODEL_ID, REVISION, packed_name)
        common["scale_semantics"] = "one E8M0 scale byte per contiguous group of 32 MXFP4 values"
        common["native_byte_tile_formula"]["used_for_quantized_source"] = False
    else:
        common["native_decode"] = {
            "decode": "little-endian Safetensors native dtype; dtype is preserved",
            "native_element_bytes": DTYPE_BYTES[dtype],
            "flat_element_address_formula": "payload_start + flat_element_index * native_element_bytes",
            "logical_shape": shape,
        }
    return common


def iter_wide_tensor_records(catalog: dict[str, Any], tile_bytes: int = 1024 * 1024) -> Iterable[dict[str, Any]]:
    if type(tile_bytes) is not int or tile_bytes < 4096:
        raise WideRangeMapError("tile_bytes must be an integer >= 4096")
    tensors = catalog["tensors"]
    for name in sorted(tensors):
        yield _wide_tensor_record(catalog, name, tensors[name], tile_bytes)


def build_wide_range_bundle(catalog: dict[str, Any], output_path: Path,
                            *, tile_bytes: int = 1024 * 1024) -> dict[str, Any]:
    if not isinstance(catalog, dict) or catalog.get("schema") != "neurocore.kimi.global_atom_fabric.tensor_map.v1":
        raise WideRangeMapError("unsupported input tensor map schema")
    if catalog.get("model_id") != MODEL_ID or catalog.get("revision") != REVISION:
        raise WideRangeMapError("source model or immutable revision mismatch")
    if catalog.get("index_sha256") != EXPECTED_INDEX_SHA256 or catalog.get("headers_validated") is not True:
        raise WideRangeMapError("source index fingerprint or shard-header validation gate failed")
    tensors, shards = catalog.get("tensors"), catalog.get("shards")
    if not isinstance(tensors, dict) or not isinstance(shards, dict):
        raise WideRangeMapError("input map has no tensor or shard inventory")
    if len(tensors) != int(catalog.get("tensor_count", -1)) or len(shards) != int(catalog.get("shard_count", -1)):
        raise WideRangeMapError("tensor/shard inventory counts do not reconcile")

    quant_pairs = quant_groups = native_count = total_payload = 0
    raw_digest = hashlib.sha256()
    raw_bytes = records = 0
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(prefix="ncwide-records-", suffix=".z", delete=False) as temp:
        temp_name = temp.name
        compressor = zlib.compressobj(level=9)
        try:
            for row in iter_wide_tensor_records(catalog, tile_bytes):
                encoded = canonical_json(row) + b"\n"
                raw_digest.update(encoded)
                raw_bytes += len(encoded)
                block = compressor.compress(encoded)
                if block:
                    temp.write(block)
                records += 1
                total_payload += int(row["source"]["payload_bytes"])
                q = row.get("quantized_tensor")
                if q:
                    quant_pairs += 1
                    quant_groups += int(q["group_count"])
                elif row.get("native_decode"):
                    native_count += 1
            tail = compressor.flush()
            if tail:
                temp.write(tail)
            temp.flush()
            os.fsync(temp.fileno())
        except Exception:
            try:
                os.unlink(temp_name)
            except FileNotFoundError:
                pass
            raise

    compressed_path = Path(temp_name)
    try:
        compressed_bytes = compressed_path.stat().st_size
        if records != len(tensors) or quant_pairs * 2 + native_count != len(tensors):
            raise WideRangeMapError("wide-range record coverage is incomplete")
        if total_payload != int(catalog.get("indexed_payload_bytes", -1)):
            raise WideRangeMapError("tensor payload byte total does not match source inventory")
        architecture = catalog["architecture"]
        if int(architecture.get("num_hidden_layers", 0)) != 93 or int(architecture.get("num_experts", 0)) != 896:
            raise WideRangeMapError("source architecture is not the expected Kimi 93-layer/896-expert profile")
        header = {
            "schema": SCHEMA,
            "model_id": MODEL_ID,
            "revision": REVISION,
            "config_sha256": catalog["config_sha256"],
            "index_sha256": EXPECTED_INDEX_SHA256,
            "genome_root_id": catalog.get("neurocore_internal_atlas", {}).get("genome_root_id"),
            "architecture": architecture,
            "quantization": {
                "format": "MXFP4 E2M1 + E8M0",
                "group_size": GROUP_SIZE,
                "nibble_order": "low_nibble_first_then_high_nibble",
                "e8m0_scale_formula": "2 ** (scale_code - 127)",
            },
            "tensor_count": records,
            "shard_count": len(shards),
            "mxfp4_packed_tensor_count": quant_pairs,
            "mxfp4_scale_tensor_count": quant_pairs,
            "mxfp4_pair_count": quant_pairs,
            "mxfp4_virtual_group_count": quant_groups,
            "native_tensor_count": native_count,
            "indexed_payload_bytes": total_payload,
            "record_tile_bytes": tile_bytes,
            "record_stream_uncompressed_bytes": raw_bytes,
            "record_stream_compressed_bytes": compressed_bytes,
            "record_stream_sha256": raw_digest.hexdigest(),
            "shards": shards,
            "layers": catalog.get("layers", {}),
            "payload_policy": {
                "weight_payload_embedded": False,
                "weight_payload_downloaded_during_map_build": False,
                "exact_weight_recreation": "fetch pinned byte ranges then decode using per-tensor recipe",
                "offline_recreation_without_source_or_payload": False,
            },
            "neurocore_integration": {
                "backend_profile": "Kimi-compatible external architecture path",
                "source_architecture": "93 layers / 896 experts / Top-16",
                "native_neurocore_architecture_is_unchanged": True,
                "native_neurocore_current_profile": "24 effective layers / 20 experts / Top-2",
                "direct_tensor_transplant": "not shape/semantic compatible; use Kimi backend or distillation",
            },
        }
        header_raw = canonical_json(header)
        with output_path.open("wb") as out, compressed_path.open("rb") as src:
            out.write(MAGIC)
            out.write(struct.pack("<I", len(header_raw)))
            out.write(header_raw)
            while True:
                chunk = src.read(8 * 1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
            out.flush()
            os.fsync(out.fileno())
    finally:
        try:
            compressed_path.unlink()
        except FileNotFoundError:
            pass

    validation = validate_wide_range_bundle(output_path)
    report = {
        "status": "PASS_WIDE_RANGE_KIMI_TENSOR_GENOME",
        "archive": str(output_path),
        "archive_bytes": output_path.stat().st_size,
        "archive_sha256": sha256_hex(output_path.read_bytes()),
        "source_model": MODEL_ID,
        "source_revision": REVISION,
        "source_index_sha256": EXPECTED_INDEX_SHA256,
        "tensor_count": records,
        "shard_count": len(shards),
        "mxfp4_pair_count": quant_pairs,
        "mxfp4_virtual_group_count": quant_groups,
        "native_tensor_count": native_count,
        "source_payload_bytes_referenced_not_embedded": total_payload,
        "record_stream_sha256": raw_digest.hexdigest(),
        "exact_record_stream_validation": validation,
        "weight_payload_embedded": False,
        "all_virtual_groups_enumerated": False,
        "virtual_groups_are_formula_addressable": True,
        "offline_reconstruction_without_source_payload": False,
    }
    report_path = output_path.with_suffix(output_path.suffix + ".report.json")
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def _read_header(stream) -> dict[str, Any]:
    if stream.read(len(MAGIC)) != MAGIC:
        raise WideRangeMapError("invalid NCWIDE magic")
    raw_len = stream.read(4)
    if len(raw_len) != 4:
        raise WideRangeMapError("truncated NCWIDE header length")
    length = struct.unpack("<I", raw_len)[0]
    if length <= 0 or length > 64 * 1024 * 1024:
        raise WideRangeMapError("invalid NCWIDE header length")
    raw = stream.read(length)
    if len(raw) != length:
        raise WideRangeMapError("truncated NCWIDE header")
    header = json.loads(raw)
    if header.get("schema") != SCHEMA:
        raise WideRangeMapError("unsupported NCWIDE schema")
    return header


def validate_wide_range_bundle(path: Path) -> dict[str, Any]:
    digest = hashlib.sha256()
    decompressor = zlib.decompressobj()
    pending = bytearray()
    record_count = raw_bytes = 0
    with Path(path).open("rb") as stream:
        header = _read_header(stream)
        while True:
            block = stream.read(8 * 1024 * 1024)
            if not block:
                break
            raw = decompressor.decompress(block)
            if not raw:
                continue
            digest.update(raw)
            raw_bytes += len(raw)
            pending.extend(raw)
            while True:
                pos = pending.find(b"\n")
                if pos < 0:
                    break
                line = bytes(pending[:pos])
                del pending[:pos + 1]
                if not line:
                    raise WideRangeMapError("empty record line in wide-range map")
                item = json.loads(line)
                if not item.get("gene_id") or not item.get("tensor_key") or not item.get("source"):
                    raise WideRangeMapError("malformed tensor gene record")
                record_count += 1
        tail = decompressor.flush()
        if tail:
            digest.update(tail)
            raw_bytes += len(tail)
            pending.extend(tail)
    if pending:
        raise WideRangeMapError("record stream does not end with a newline")
    if record_count != int(header["tensor_count"]):
        raise WideRangeMapError("wide-range record count mismatch")
    if raw_bytes != int(header["record_stream_uncompressed_bytes"]):
        raise WideRangeMapError("wide-range uncompressed byte count mismatch")
    if digest.hexdigest() != header["record_stream_sha256"]:
        raise WideRangeMapError("wide-range record stream SHA-256 mismatch")
    return {"status": "PASS_EXACT_WIDE_RANGE_RECORD_STREAM", "records": record_count,
            "uncompressed_bytes": raw_bytes, "record_stream_sha256": digest.hexdigest()}


def plan_mxfp4_group_ranges(catalog: dict[str, Any], packed_name: str,
                            row_index: int, group_start: int, group_count: int) -> dict[str, Any]:
    packed = catalog["tensors"].get(packed_name)
    if not isinstance(packed, dict) or not packed_name.endswith(PACKED_SUFFIX):
        raise WideRangeMapError("packed tensor key is absent or has invalid suffix")
    scale_name, packed, scale = _validate_mxfp4_pair(catalog, packed_name, packed)
    logical_cols = packed["shape"][-1] * 2
    groups_per_row = logical_cols // GROUP_SIZE
    rows = math.prod(packed["shape"][:-1])
    if any(type(x) is not int for x in (row_index, group_start, group_count)):
        raise WideRangeMapError("row/group coordinates must be integers")
    if (not 0 <= row_index < rows or group_start < 0 or group_count <= 0
            or group_start + group_count > groups_per_row):
        raise WideRangeMapError("requested MXFP4 group range is outside tensor bounds")
    packed_relative = row_index * packed["shape"][-1] + group_start * 16
    scale_relative = row_index * groups_per_row + group_start
    packed_abs = int(packed["payload_start"]) + packed_relative
    scale_abs = int(scale["payload_start"]) + scale_relative
    return {
        "status": "PASS_MXFP4_VIRTUAL_GROUP_LOCATOR",
        "packed_tensor": packed_name,
        "scale_tensor": scale_name,
        "row_index": row_index,
        "group_start": group_start,
        "group_count": group_count,
        "logical_values": group_count * GROUP_SIZE,
        "packed_range": {"shard": packed["shard"], "start": packed_abs,
                         "end_exclusive": packed_abs + group_count * 16,
                         "bytes": group_count * 16},
        "scale_range": {"shard": scale["shard"], "start": scale_abs,
                        "end_exclusive": scale_abs + group_count,
                        "bytes": group_count},
        "decoder": {"nibble_order": "low_then_high", "group_size": 32,
                    "scale_formula": "2 ** (scale_code - 127)"},
    }


def plan_native_byte_range(catalog: dict[str, Any], tensor_name: str,
                           byte_start: int, byte_length: int) -> dict[str, Any]:
    record = catalog["tensors"].get(tensor_name)
    if not isinstance(record, dict) or record.get("storage_kind") != "native":
        raise WideRangeMapError("native range request must reference a native tensor")
    size = int(record["payload_bytes"])
    if type(byte_start) is not int or type(byte_length) is not int or byte_start < 0 or byte_length <= 0 or byte_start + byte_length > size:
        raise WideRangeMapError("native byte range is outside tensor bounds")
    start = int(record["payload_start"]) + byte_start
    return {"tensor_key": tensor_name, "shard": record["shard"], "start": start,
            "end_exclusive": start + byte_length, "bytes": byte_length,
            "dtype": record["dtype"], "shape": record["shape"]}


def plan_router_selected_layer(catalog: dict[str, Any], layer_index: int,
                                expert_ids: list[int], router_output_sha256: str) -> dict[str, Any]:
    if type(layer_index) is not int or not 0 <= layer_index < 93:
        raise WideRangeMapError("layer index must be in 0..92")
    if (not isinstance(expert_ids, list) or len(expert_ids) != 16
            or len(set(expert_ids)) != 16
            or any(type(x) is not int or not 0 <= x < 896 for x in expert_ids)):
        raise WideRangeMapError("actual Kimi router output must contain 16 unique IDs in 0..895")
    if (not isinstance(router_output_sha256, str) or len(router_output_sha256) != 64):
        raise WideRangeMapError("router output digest must be a 64-character SHA-256")
    try:
        int(router_output_sha256, 16)
    except ValueError as exc:
        raise WideRangeMapError("router output digest must be hexadecimal") from exc
    selected = []
    allowed = set(expert_ids)
    for name, rec in catalog["tensors"].items():
        if rec.get("layer") != layer_index:
            continue
        if rec.get("role") == "routed_expert" and rec.get("expert") not in allowed:
            continue
        selected.append(name)
    return {"status": "PASS_ROUTER_GATED_LAYER_PLAN", "layer_index": layer_index,
            "selected_expert_ids": sorted(expert_ids), "router_output_sha256": router_output_sha256,
            "routing_source": "actual_model_router_output_only",
            "tensor_keys": sorted(selected), "tensor_count": len(selected)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True,
                        help="full kimi-full-global-atom-map.json from the 20-runner merge")
    parser.add_argument("--output", type=Path, default=Path("artifacts/neurocore-kimi-wide-range.ncwide"))
    parser.add_argument("--tile-bytes", type=int, default=1024 * 1024)
    args = parser.parse_args()
    catalog = json.loads(args.catalog.read_text(encoding="utf-8"))
    report = build_wide_range_bundle(catalog, args.output, tile_bytes=args.tile_bytes)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
