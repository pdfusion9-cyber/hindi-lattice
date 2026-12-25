#!/usr/bin/env python3
"""Compact, losslessly reconstructable metadata map for a full Kimi checkpoint.

The NCMAP archive preserves every tensor name, tensor-to-shard byte range,
dtype, shape, role, layer and expert locator. It does not embed/recompress
the actual Safetensors weight payloads; those remain in their source shards.
Repeated tensor layout signatures are globally interned and hierarchical-
pattern-coded across the full inventory.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import zlib
from pathlib import Path
from typing import Any

from hierarchical_block_patterns import (
    BlockPatternError,
    bits_required,
    build_hierarchical_patterns,
    decode_hierarchical_sequence,
    deserialize_pattern_dictionaries,
    pack_unsigned,
    serialize_pattern_dictionaries,
    unpack_unsigned,
)

MAGIC = b"NCMAP1\0\0"
VERSION = 1


class FullMapCodecError(ValueError):
    """Invalid full-model tensor map or NCMAP archive."""


def _canonical_json(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":")).encode("utf-8")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _uvarint(value: int) -> bytes:
    if type(value) is not int or value < 0:
        raise FullMapCodecError("unsigned varint value must be nonnegative")
    out = bytearray()
    while value >= 0x80:
        out.append((value & 0x7F) | 0x80)
        value >>= 7
    out.append(value)
    return bytes(out)


def _read_uvarint(data: bytes, cursor: int) -> tuple[int, int]:
    value = 0
    shift = 0
    while True:
        if cursor >= len(data) or shift > 63:
            raise FullMapCodecError("truncated or oversized varint")
        byte = data[cursor]
        cursor += 1
        value |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return value, cursor
        shift += 7


def _nullable_code(value: Any, label: str) -> int:
    if value is None:
        return 0
    if type(value) is not int or value < 0:
        raise FullMapCodecError(f"{label} must be null or a nonnegative integer")
    return value + 1


def _decode_nullable_code(value: int) -> int | None:
    return None if value == 0 else value - 1


def _shape_key(shape: Any) -> tuple[int, ...]:
    if not isinstance(shape, list) or not shape:
        raise FullMapCodecError("tensor shape must be a non-empty integer list")
    if any(type(value) is not int or value < 1 for value in shape):
        raise FullMapCodecError("tensor shape dimensions must be positive integers")
    return tuple(shape)


def _validate_inventory(document: dict) -> tuple[list[str], list[dict], dict]:
    if document.get("schema") != "neurocore.kimi.global_atom_fabric.tensor_map.v1":
        raise FullMapCodecError("unsupported full tensor-map schema")
    tensors = document.get("tensors")
    shards = document.get("shards")
    if not isinstance(tensors, dict) or not tensors or not isinstance(shards, dict) or not shards:
        raise FullMapCodecError("tensor and shard inventories must be non-empty objects")
    shard_names = sorted(shards)
    shard_id = {name: index for index, name in enumerate(shard_names)}
    for name, shard in shards.items():
        if not isinstance(shard, dict):
            raise FullMapCodecError(f"{name}: invalid shard metadata")
        data_start = int(shard["data_start"])
        shard_size = int(shard["shard_size"])
        if data_start < 0 or shard_size < data_start:
            raise FullMapCodecError(f"{name}: invalid shard byte boundaries")

    tensor_names = sorted(tensors)
    signatures = set()
    checked = []
    observed_per_shard = {name: 0 for name in shard_names}
    observed_payload_per_shard = {name: 0 for name in shard_names}
    role_counts: dict[str, int] = {}
    for name in tensor_names:
        item = tensors[name]
        if not isinstance(item, dict) or item.get("name") != name:
            raise FullMapCodecError(f"{name}: tensor key/name mismatch")
        shard_name = item.get("shard")
        if shard_name not in shard_id:
            raise FullMapCodecError(f"{name}: source shard is missing")
        shard = shards[shard_name]
        offsets = item.get("data_offsets")
        if (not isinstance(offsets, list) or len(offsets) != 2
                or any(type(value) is not int for value in offsets)):
            raise FullMapCodecError(f"{name}: invalid safetensors data_offsets")
        offset_start, offset_end = offsets
        if offset_start < 0 or offset_end < offset_start:
            raise FullMapCodecError(f"{name}: invalid tensor data range")
        payload_bytes = int(item["payload_bytes"])
        if payload_bytes != offset_end - offset_start:
            raise FullMapCodecError(f"{name}: payload byte count disagrees with data_offsets")
        data_start = int(shard["data_start"])
        payload_start = int(item["payload_start"])
        payload_end = int(item["payload_end"])
        if (payload_start != data_start + offset_start
                or payload_end != data_start + offset_end
                or payload_end > int(shard["shard_size"])):
            raise FullMapCodecError(f"{name}: absolute tensor range disagrees with shard")
        shape = _shape_key(item.get("shape"))
        role = item.get("role")
        dtype = item.get("dtype")
        storage = item.get("storage_kind")
        if not all(isinstance(value, str) and value for value in (role, dtype, storage)):
            raise FullMapCodecError(f"{name}: dtype, role and storage kind are required")
        layer = item.get("layer")
        expert = item.get("expert")
        shared_expert = item.get("shared_expert")
        for label, value in (("layer", layer), ("expert", expert), ("shared_expert", shared_expert)):
            if value is not None and (type(value) is not int or value < 0):
                raise FullMapCodecError(f"{name}: invalid {label} locator")
        signature = (dtype, role, storage, shape)
        signatures.add(signature)
        observed_per_shard[shard_name] += 1
        observed_payload_per_shard[shard_name] += payload_bytes
        role_counts[role] = role_counts.get(role, 0) + 1
        checked.append({
            "name": name,
            "shard_id": shard_id[shard_name],
            "data_offset_start": offset_start,
            "payload_bytes": payload_bytes,
            "layer_code": _nullable_code(layer, "layer"),
            "expert_code": _nullable_code(expert, "expert"),
            "shared_expert_code": _nullable_code(shared_expert, "shared_expert"),
            "signature": signature,
        })
    for shard_name, shard in shards.items():
        if observed_per_shard[shard_name] != int(shard["tensor_count"]):
            raise FullMapCodecError(f"{shard_name}: tensor count does not reconcile")
        if observed_payload_per_shard[shard_name] != int(shard["payload_bytes"]):
            raise FullMapCodecError(f"{shard_name}: payload bytes do not reconcile")
    if sum(observed_per_shard.values()) != int(document["tensor_count"]):
        raise FullMapCodecError("global tensor count does not reconcile")
    if sum(observed_payload_per_shard.values()) != int(document["indexed_payload_bytes"]):
        raise FullMapCodecError("global indexed payload bytes do not reconcile")
    if role_counts != document.get("role_counts"):
        raise FullMapCodecError("global role counts do not reconcile")
    signature_table = sorted(signatures, key=lambda row: _canonical_json([row[0], row[1], row[2], row[3]]))
    return tensor_names, checked, {
        "shard_names": shard_names,
        "signature_table": signature_table,
        "shard_id": shard_id,
    }


def encode_full_model_map(document: dict, output_path: str | Path,
                          compression_level: int = 9) -> dict:
    """Encode the complete metadata inventory into an exact NCMAP archive."""
    if not 0 <= compression_level <= 9:
        raise ValueError("compression_level must be between 0 and 9")
    if not isinstance(document, dict):
        raise FullMapCodecError("input map must be a JSON object")
    tensor_names, checked, tables = _validate_inventory(document)
    signature_table = tables["signature_table"]
    signature_id = {signature: index for index, signature in enumerate(signature_table)}
    signature_sequence = [signature_id[row["signature"]] for row in checked]
    try:
        hierarchical = build_hierarchical_patterns(
            {"tensor_layout_signature": signature_sequence},
            len(signature_table),
            group_width=4,
            max_levels=8,
            minimum_saving_bytes=4,
        )
        pattern_raw = serialize_pattern_dictionaries(hierarchical["levels"])
        encoded_signature_ids = hierarchical["encoded_sequences"]["tensor_layout_signature"]
        signature_bits = bits_required(hierarchical["encoded_vocab_size"])
        signature_ref_raw = pack_unsigned(encoded_signature_ids, signature_bits)
    except BlockPatternError as exc:
        raise FullMapCodecError("failed to encode full-model layout patterns") from exc

    records_raw = bytearray()
    for row in checked:
        for value in (
            row["shard_id"],
            row["data_offset_start"],
            row["payload_bytes"],
            row["layer_code"],
            row["expert_code"],
            row["shared_expert_code"],
        ):
            records_raw.extend(_uvarint(value))

    meta = {key: value for key, value in document.items()
            if key not in ("tensors", "shards")}
    meta["shards"] = document["shards"]
    sections_raw = {
        "meta": _canonical_json(meta),
        "names": _canonical_json(tensor_names),
        "records": bytes(records_raw),
        "patterns": pattern_raw,
        "signature_refs": signature_ref_raw,
    }
    sections = {name: zlib.compress(raw, compression_level)
                for name, raw in sections_raw.items()}
    level_meta = [{
        "width": int(level["width"]),
        "previous_vocab_size": int(level["previous_vocab_size"]),
        "pattern_count": int(level["pattern_count"]),
        "packed_pattern_bytes": int(level["packed_pattern_bytes"]),
    } for level in hierarchical["levels"]]
    header = {
        "format": "neurocore.full_model_tensor_map",
        "version": VERSION,
        "tensor_count": len(tensor_names),
        "shard_count": len(tables["shard_names"]),
        "signature_count": len(signature_table),
        "signature_table": [[dtype, role, storage, list(shape)]
                            for dtype, role, storage, shape in signature_table],
        "signature_bits": signature_bits,
        "signature_encoded_count": len(encoded_signature_ids),
        "signature_pattern_levels": level_meta,
        "pattern_statistics": hierarchical["statistics"],
        "sections": {
            name: {
                "raw_bytes": len(sections_raw[name]),
                "compressed_bytes": len(sections[name]),
                "sha256": _sha(sections_raw[name]),
            } for name in sections
        },
    }
    header_raw = _canonical_json(header)
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("wb") as handle:
        handle.write(MAGIC)
        handle.write(struct.pack("<I", len(header_raw)))
        handle.write(header_raw)
        for name in ("meta", "names", "records", "patterns", "signature_refs"):
            handle.write(sections[name])
    archive_bytes = destination.stat().st_size
    source_payload_bytes = int(document["indexed_payload_bytes"])
    return {
        "status": "COMPLETE_TENSOR_MAP_ARCHIVE_NOT_WEIGHT_COMPRESSION",
        "archive_path": str(destination),
        "archive_bytes": archive_bytes,
        "source_indexed_payload_bytes": source_payload_bytes,
        "archive_to_source_index_ratio": archive_bytes / max(source_payload_bytes, 1),
        "metadata_map_compression_ratio": (
            len(_canonical_json(document)) / max(archive_bytes, 1)
        ),
        "ten_thousand_x_weight_target_bytes": math.ceil(source_payload_bytes / 10_000),
        "one_gb_hard_cap_bytes": 1_000_000_000,
        "within_one_gb_metadata_archive": archive_bytes <= 1_000_000_000,
        "within_10k_weight_target_as_metadata_only": (
            archive_bytes <= math.ceil(source_payload_bytes / 10_000)
        ),
        "tensor_count": len(tensor_names),
        "shard_count": len(tables["shard_names"]),
        "signature_count": len(signature_table),
        "signature_pattern_statistics": hierarchical["statistics"],
        "pattern_dictionary_raw_bytes": len(pattern_raw),
        "signature_reference_raw_bytes": len(signature_ref_raw),
        "section_compressed_bytes": {
            name: len(value) for name, value in sections.items()
        },
        "weight_payload_embedded": False,
    }


def decode_full_model_map(archive_path: str | Path) -> dict:
    """Reconstruct the exact tensor metadata map from an NCMAP archive."""
    source = Path(archive_path)
    with source.open("rb") as handle:
        prefix = handle.read(12)
        if len(prefix) != 12 or prefix[:8] != MAGIC:
            raise FullMapCodecError("invalid or truncated NCMAP archive")
        header_length = struct.unpack_from("<I", prefix, 8)[0]
        if header_length > 64 * 1024 * 1024:
            raise FullMapCodecError("NCMAP header exceeds safety limit")
        try:
            header = json.loads(handle.read(header_length))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise FullMapCodecError("invalid NCMAP header JSON") from exc
        if header.get("format") != "neurocore.full_model_tensor_map" or header.get("version") != VERSION:
            raise FullMapCodecError("unsupported NCMAP format")
        sections = {}
        for name in ("meta", "names", "records", "patterns", "signature_refs"):
            spec = header["sections"][name]
            compressed = handle.read(int(spec["compressed_bytes"]))
            if len(compressed) != int(spec["compressed_bytes"]):
                raise FullMapCodecError(f"truncated NCMAP {name} section")
            try:
                raw = zlib.decompress(compressed)
            except zlib.error as exc:
                raise FullMapCodecError(f"corrupt NCMAP {name} section") from exc
            if len(raw) != int(spec["raw_bytes"]) or _sha(raw) != spec["sha256"]:
                raise FullMapCodecError(f"NCMAP {name} section length/digest mismatch")
            sections[name] = raw
        if handle.read(1):
            raise FullMapCodecError("NCMAP archive has trailing bytes")

    try:
        meta = json.loads(sections["meta"])
        names = json.loads(sections["names"])
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise FullMapCodecError("invalid NCMAP metadata/name table") from exc
    count = int(header["tensor_count"])
    if (not isinstance(names, list) or len(names) != count or len(set(names)) != count
            or any(not isinstance(name, str) or not name for name in names)):
        raise FullMapCodecError("invalid NCMAP tensor name inventory")

    try:
        signature_table = tuple(
            (row[0], row[1], row[2], tuple(row[3]))
            for row in header["signature_table"]
        )
        levels = deserialize_pattern_dictionaries(
            sections["patterns"], header.get("signature_pattern_levels", [])
        )
        encoded_signature_ids = unpack_unsigned(
            sections["signature_refs"],
            int(header["signature_encoded_count"]),
            int(header["signature_bits"]),
        )
        signature_ids = decode_hierarchical_sequence(
            encoded_signature_ids, count, levels
        )
    except (BlockPatternError, KeyError, TypeError, ValueError) as exc:
        raise FullMapCodecError("invalid NCMAP hierarchical signature stream") from exc
    if len(signature_ids) != count or any(
        value < 0 or value >= len(signature_table) for value in signature_ids
    ):
        raise FullMapCodecError("NCMAP signature reference outside table")

    raw_records = sections["records"]
    cursor = 0
    tensors = {}
    shard_names = sorted(meta["shards"])
    for index, name in enumerate(names):
        values = []
        for _ in range(6):
            value, cursor = _read_uvarint(raw_records, cursor)
            values.append(value)
        shard_id, data_offset_start, payload_bytes, layer_code, expert_code, shared_expert_code = values
        if shard_id >= len(shard_names):
            raise FullMapCodecError("NCMAP source shard ID outside table")
        signature = signature_table[signature_ids[index]]
        dtype, role, storage, shape = signature
        shard_name = shard_names[shard_id]
        shard = meta["shards"][shard_name]
        data_start = int(shard["data_start"])
        payload_start = data_start + data_offset_start
        payload_end = payload_start + payload_bytes
        if payload_end > int(shard["shard_size"]):
            raise FullMapCodecError(f"{name}: reconstructed source byte range exceeds shard")
        tensors[name] = {
            "data_offsets": [data_offset_start, data_offset_start + payload_bytes],
            "dtype": dtype,
            "expert": _decode_nullable_code(expert_code),
            "layer": _decode_nullable_code(layer_code),
            "name": name,
            "payload_bytes": payload_bytes,
            "payload_end": payload_end,
            "payload_start": payload_start,
            "role": role,
            "shard": shard_name,
            "shared_expert": _decode_nullable_code(shared_expert_code),
            "shape": list(shape),
            "storage_kind": storage,
        }
    if cursor != len(raw_records):
        raise FullMapCodecError("NCMAP record stream contains trailing bytes")
    meta["tensors"] = tensors
    if len(tensors) != int(meta["tensor_count"]):
        raise FullMapCodecError("NCMAP tensor count does not reconcile")
    return meta


def load_json(path: str | Path) -> dict:
    try:
        with Path(path).open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise FullMapCodecError(f"cannot read input tensor map: {path}") from exc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    report = encode_full_model_map(load_json(args.input), args.output)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n",
                               encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
