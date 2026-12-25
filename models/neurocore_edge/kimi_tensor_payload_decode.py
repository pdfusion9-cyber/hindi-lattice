#!/usr/bin/env python3
"""Decode only complete native BF16/F32 tensors from verified Kimi payload chunks.

Partial tensors and packed U8/MXFP4 tensors are never interpreted as floats.
Decoded blobs are source-staging records only; no NeuroCore parameters are changed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import struct
from collections import defaultdict
from pathlib import Path
from typing import Any

DEFAULT_MODEL_ID = "moonshotai/Kimi-K3.1-Pro"
DEFAULT_REVISION = "c51ef0766d2cef8b78c972f97710245f9866c939"
ATOM_RE = __import__("re").compile(r"^[0-9a-f]{32}$")
SHA_RE = __import__("re").compile(r"^[0-9a-f]{64}$")
DTYPE_BYTES = {"BF16": 2, "F32": 4}


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _safe_child(root: Path, relative: str) -> Path:
    candidate = Path(relative)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise ValueError("unsafe relative path")
    base = root.resolve()
    resolved = (base / candidate).resolve()
    if resolved == base or base not in resolved.parents:
        raise ValueError("path escaped payload root")
    return resolved


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number}: expected JSON object")
            rows.append(value)
    return rows


def _load_shards(path: Path) -> dict[str, dict[str, int]]:
    values = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(values, list) or not values:
        raise ValueError("shard manifest must be a non-empty JSON array")
    result = {}
    for row in values:
        name = row.get("source_shard")
        size, header = row.get("shard_size_bytes"), row.get("header_bytes")
        if not isinstance(name, str) or Path(name).name != name:
            raise ValueError("invalid source shard name")
        if any(isinstance(v, bool) or not isinstance(v, int) for v in (size, header)):
            raise ValueError(f"{name}: invalid shard geometry")
        if size <= 0 or header < 8 or header >= size or name in result:
            raise ValueError(f"{name}: impossible or duplicate shard geometry")
        result[name] = {"shard_size_bytes": size, "header_bytes": header}
    return result


def _tensor_elements(shape: list[int]) -> int:
    if not isinstance(shape, list) or not shape:
        raise ValueError("tensor shape must be a non-empty list")
    count = 1
    for dim in shape:
        if isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0:
            raise ValueError("tensor shape dimensions must be positive integers")
        count *= dim
    return count


def _decode_bf16_to_f32(payload: bytes) -> bytes:
    if len(payload) % 2:
        raise ValueError("BF16 payload byte length must be even")
    out = bytearray(len(payload) * 2)
    pos = 0
    for (bits,) in struct.iter_unpack("<H", payload):
        struct.pack_into("<I", out, pos, bits << 16)
        pos += 4
    return bytes(out)


def _validate_f32(payload: bytes) -> tuple[float, float, float, int]:
    if len(payload) % 4:
        raise ValueError("F32 payload byte length must be divisible by four")
    values = [x[0] for x in struct.iter_unpack("<f", payload)]
    finite = [x for x in values if math.isfinite(x)]
    if len(finite) != len(values):
        raise ValueError("native F32 tensor contains NaN or infinity")
    if not values:
        raise ValueError("empty F32 tensor")
    return min(values), max(values), sum(values) / len(values), len(values)


def decode_complete_tensors(
    tensor_manifest: Path,
    chunks_manifest: Path,
    shard_manifest: Path,
    payload_root: Path,
    output_dir: Path,
    *,
    model_id: str = DEFAULT_MODEL_ID,
    revision: str = DEFAULT_REVISION,
    target_hidden_size: int = 2048,
    source_hidden_size: int = 7168,
    max_tensor_bytes: int = 64 * 1024 * 1024,
) -> dict[str, Any]:
    if target_hidden_size <= 0 or source_hidden_size <= 0 or max_tensor_bytes <= 0:
        raise ValueError("hidden sizes and max_tensor_bytes must be positive")
    shards = _load_shards(shard_manifest)
    chunk_rows = _read_jsonl(chunks_manifest)
    if not chunk_rows:
        raise ValueError("chunk manifest is empty")

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in chunk_rows:
        atom = row.get("atom_id")
        if not isinstance(atom, str) or not ATOM_RE.fullmatch(atom):
            raise ValueError("chunk manifest contains invalid atom ID")
        grouped[atom].append(row)

    wanted = set(grouped)
    tensor_by_atom: dict[str, dict[str, Any]] = {}
    with tensor_manifest.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            item = json.loads(line)
            atom = item.get("atlas_atom_id")
            if atom not in wanted:
                continue
            if atom in tensor_by_atom:
                raise ValueError(f"tensor manifest duplicates atom ID {atom}")
            if item.get("source_model") != model_id or item.get("source_revision") != revision:
                raise ValueError(f"tensor manifest line {line_number}: source provenance mismatch")
            tensor_by_atom[atom] = item
    if set(tensor_by_atom) != wanted:
        missing = sorted(wanted - set(tensor_by_atom))
        raise ValueError(f"chunk atoms missing from pinned tensor manifest: {missing[:4]}")

    output = output_dir.resolve()
    decoded_dir = output / "decoded"
    records_dir = output / "records"
    decoded_dir.mkdir(parents=True, exist_ok=True)
    records_dir.mkdir(parents=True, exist_ok=True)

    decoded_count = 0
    partial_count = 0
    unsupported_count = 0
    decoded_bytes = 0
    records = []

    for atom in sorted(grouped):
        meta = tensor_by_atom[atom]
        rows = sorted(grouped[atom], key=lambda x: x.get("relative_offset", -1))
        key = meta.get("tensor_key")
        shard_name = meta.get("source_shard")
        dtype = meta.get("stored_dtype")
        shape = meta.get("shape")
        offsets = meta.get("data_offsets")
        stored_bytes = meta.get("stored_bytes")
        if not isinstance(key, str) or not key:
            raise ValueError(f"{atom}: missing tensor key")
        if shard_name not in shards:
            raise ValueError(f"{atom}: tensor source shard missing from shard manifest")
        if not isinstance(offsets, list) or len(offsets) != 2:
            raise ValueError(f"{atom}: invalid tensor offsets")
        start_offset, end_offset = offsets
        if any(isinstance(v, bool) or not isinstance(v, int) for v in offsets):
            raise ValueError(f"{atom}: offsets must be integers")
        if end_offset < start_offset or end_offset - start_offset != stored_bytes:
            raise ValueError(f"{atom}: stored byte count does not match offsets")
        if not isinstance(stored_bytes, int) or stored_bytes < 0:
            raise ValueError(f"{atom}: invalid stored byte count")

        expected_relative = 0
        payload_parts = []
        actual_total = 0
        expected_header = shards[shard_name]["header_bytes"]
        shard_size = shards[shard_name]["shard_size_bytes"]
        for chunk_index, row in enumerate(rows):
            if row.get("atom_id") != atom or row.get("tensor_key") != key:
                raise ValueError(f"{atom}: chunk identity mismatch")
            if row.get("source_shard") != shard_name:
                raise ValueError(f"{atom}: chunk shard mismatch")
            rel = row.get("relative_offset")
            nbytes = row.get("nbytes")
            source_start = row.get("source_start")
            if any(isinstance(v, bool) or not isinstance(v, int) for v in (rel, nbytes, source_start)):
                raise ValueError(f"{atom}: invalid chunk geometry")
            if row.get("chunk_index") != chunk_index or rel != expected_relative or nbytes <= 0:
                raise ValueError(f"{atom}: chunk sequence contains a gap, overlap, or bad index")
            expected_source_start = expected_header + start_offset + rel
            if source_start != expected_source_start:
                raise ValueError(f"{atom}: source byte offset does not match Safetensors metadata")
            if source_start < expected_header or source_start + nbytes > shard_size:
                raise ValueError(f"{atom}: source range outside pinned shard")
            if rel + nbytes > stored_bytes:
                raise ValueError(f"{atom}: chunk extends beyond tensor payload")
            blob_path = _safe_child(payload_root, row.get("blob_relpath", ""))
            if not blob_path.is_file() or blob_path.stat().st_size != nbytes:
                raise ValueError(f"{atom}: payload blob missing or wrong size")
            chunk = blob_path.read_bytes()
            digest = _sha(chunk)
            if not SHA_RE.fullmatch(str(row.get("sha256", ""))) or digest != row["sha256"]:
                raise ValueError(f"{atom}: payload chunk SHA-256 mismatch")
            payload_parts.append(chunk)
            actual_total += nbytes
            expected_relative += nbytes

        if actual_total < stored_bytes:
            partial_count += 1
            records.append({
                "atom_id": atom, "tensor_key": key, "stored_dtype": dtype,
                "stored_shape": shape, "stored_bytes": stored_bytes,
                "downloaded_bytes": actual_total, "status": "SKIPPED_INCOMPLETE_TENSOR",
                "reason": "verified chunks do not cover the complete tensor payload",
            })
            continue
        if actual_total != stored_bytes:
            raise ValueError(f"{atom}: chunk bytes do not equal full tensor size")
        if dtype not in DTYPE_BYTES:
            unsupported_count += 1
            records.append({
                "atom_id": atom, "tensor_key": key, "stored_dtype": dtype,
                "stored_shape": shape, "stored_bytes": stored_bytes,
                "downloaded_bytes": actual_total, "status": "SKIPPED_UNSUPPORTED_PACKED_DTYPE",
                "reason": "native BF16/F32 decoder will not reinterpret packed U8 or other quantized storage",
            })
            continue

        elements = _tensor_elements(shape)
        if elements * DTYPE_BYTES[dtype] != stored_bytes:
            raise ValueError(f"{atom}: tensor shape/dtype does not match stored byte count")
        if stored_bytes > max_tensor_bytes:
            unsupported_count += 1
            records.append({
                "atom_id": atom, "tensor_key": key, "stored_dtype": dtype,
                "stored_shape": shape, "stored_bytes": stored_bytes,
                "downloaded_bytes": actual_total, "status": "SKIPPED_SIZE_LIMIT",
                "reason": f"complete tensor exceeds decode cap of {max_tensor_bytes} bytes",
            })
            continue

        raw = b"".join(payload_parts)
        if dtype == "BF16":
            decoded = _decode_bf16_to_f32(raw)
            values = [v[0] for v in struct.iter_unpack("<f", decoded)]
            if not values or any(not math.isfinite(v) for v in values):
                raise ValueError(f"{atom}: decoded BF16 tensor contains NaN or infinity")
            minimum, maximum, mean = min(values), max(values), sum(values) / len(values)
        else:
            minimum, maximum, mean, checked_count = _validate_f32(raw)
            if checked_count != elements:
                raise ValueError(f"{atom}: F32 decoded element count mismatch")
            decoded = raw
        decoded_hash = _sha(decoded)
        destination = decoded_dir / f"{atom}.f32"
        temporary = destination.with_name(destination.name + ".tmp")
        try:
            with temporary.open("wb") as stream:
                stream.write(decoded)
                stream.flush()
                os.fsync(stream.fileno())
            if temporary.stat().st_size != elements * 4 or _sha(temporary.read_bytes()) != decoded_hash:
                raise ValueError(f"{atom}: staged FP32 output failed verification")
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)

        shape_matches_hidden = shape == [target_hidden_size]
        mapping_status = (
            "SHAPE_MATCH_REVIEW_REQUIRED_NO_DIRECT_COPY"
            if shape_matches_hidden else "DISTILLATION_REQUIRED_SHAPE_MISMATCH"
        )
        record = {
            "status": "DECODED_COMPLETE_NATIVE_TENSOR",
            "atom_id": atom,
            "source_model": model_id,
            "source_revision": revision,
            "source_tensor_key": key,
            "source_shard": shard_name,
            "source_stored_dtype": dtype,
            "source_shape": shape,
            "source_payload_bytes": stored_bytes,
            "source_payload_sha256": _sha(raw),
            "decoded_dtype": "little-endian-float32",
            "decoded_shape": shape,
            "decoded_value_count": elements,
            "decoded_bytes": len(decoded),
            "decoded_sha256": decoded_hash,
            "decoded_file": f"decoded/{atom}.f32",
            "finite_value_count": elements,
            "min": minimum,
            "max": maximum,
            "mean": mean,
            "target_hidden_size": target_hidden_size,
            "source_hidden_size": source_hidden_size,
            "mapping_status": mapping_status,
            "direct_weight_copy_allowed": False,
            "neurocore_parameters_modified": False,
            "weight_transfer_performed": False,
            "training_started": False,
        }
        record_path = records_dir / f"{atom}.json"
        record_path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n",
                               encoding="utf-8")
        records.append(record)
        decoded_count += 1
        decoded_bytes += len(decoded)

    summary = {
        "status": "COMPLETE_NATIVE_TENSOR_DECODE_PASS" if decoded_count else "NO_COMPLETE_NATIVE_TENSORS",
        "source_model": model_id,
        "source_revision": revision,
        "target_hidden_size": target_hidden_size,
        "source_hidden_size": source_hidden_size,
        "input_chunk_count": len(chunk_rows),
        "decoded_complete_tensor_count": decoded_count,
        "incomplete_tensor_count": partial_count,
        "unsupported_tensor_count": unsupported_count,
        "decoded_fp32_bytes": decoded_bytes,
        "all_input_chunk_hashes_verified": True,
        "only_complete_native_tensors_decoded": True,
        "packed_quantized_tensors_decoded": False,
        "direct_weight_copy_allowed": False,
        "neurocore_parameters_modified": False,
        "weight_transfer_performed": False,
        "training_started": False,
    }
    (output / "kimi-native-tensor-decode-summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    with (output / "kimi-native-tensor-decode-records.jsonl").open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tensor-manifest", type=Path, required=True)
    parser.add_argument("--chunks-manifest", type=Path, required=True)
    parser.add_argument("--shard-manifest", type=Path, required=True)
    parser.add_argument("--payload-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--revision", default=DEFAULT_REVISION)
    parser.add_argument("--target-hidden-size", type=int, default=2048)
    parser.add_argument("--source-hidden-size", type=int, default=7168)
    parser.add_argument("--max-tensor-mib", type=int, default=64)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.max_tensor_mib < 1:
        raise ValueError("max-tensor-mib must be positive")
    result = decode_complete_tensors(
        args.tensor_manifest, args.chunks_manifest, args.shard_manifest,
        args.payload_root, args.output_dir, model_id=args.model_id, revision=args.revision,
        target_hidden_size=args.target_hidden_size, source_hidden_size=args.source_hidden_size,
        max_tensor_bytes=args.max_tensor_mib * 1024 * 1024,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
