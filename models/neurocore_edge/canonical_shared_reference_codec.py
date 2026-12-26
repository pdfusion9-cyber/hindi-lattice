#!/usr/bin/env python3
"""NeuroCore shared-reference sample codec.

NCSB v3 stores packed sub-atom IDs, packed coefficient-vector IDs and
quantized residuals only. The FP16 dictionaries are kept once in the shared
model artifact. NCSO v2 wraps this stream with sparse FP16 outlier corrections.
This is a lossy sampled-weight experiment, not a full-checkpoint codec.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import struct
import zipfile
import zlib
from pathlib import Path
from typing import Any

import numpy as np

from canonical_coefficient_vector_codebook import _pack_ids, _unpack_ids, _nearest_labels
from canonical_subatom_factorization import (
    _HEADER as SUBATOM_HEADER,
    _SUPPORTED_RESIDUAL_BITS,
    _assign_subatoms,
    _pack_residuals,
    _read_sample_archive,
    _unpack_residuals,
    _unpack_unsigned,
    _pack_unsigned,
    canonical_subatom_ids,
    load_model,
    _codebook_digest,
)

RESIDUAL_WIDTHS = (2, 3)
SCALE_GROUP_SIZES = (32, 16, 8)
SCALE_PERCENTILES = (60.0, 70.0, 80.0, 90.0, 95.0, 98.0, 100.0)
SPARSE_MAGIC = b"NCSO"
SPARSE_HEADER = struct.Struct("<4sBBHIIIIII")
SHARED_BASE_VERSION = 3
SHARED_SPARSE_VERSION = 2
WORKER_SCHEMA = "neurocore.shared_reference_worker.v1"
REPORT_SCHEMA = "neurocore.shared_reference_global.v1"
BUNDLE_SCHEMA = "neurocore.shared_reference_sample_bundle.v1"


class SharedReferenceCodecError(ValueError):
    """Invalid shared-reference stream, model, worker artifact, or bundle."""


def _json_bytes(value: dict) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")


def _key(bits: int, group: int, percentile: float) -> str:
    return f"rb{bits}_g{group}_p{int(percentile)}"


def _finite_table(value: np.ndarray, name: str) -> np.ndarray:
    table = np.asarray(value, dtype="<f2").astype(np.float32)
    if table.ndim != 2 or not len(table) or not table.shape[1] or not np.isfinite(table).all():
        raise SharedReferenceCodecError(f"{name} must be a non-empty finite rank-2 table")
    if len(table) > 256:
        raise SharedReferenceCodecError(f"{name} may contain at most 256 entries")
    return table


def encode_shared_reference_tiles(
    tiles: np.ndarray,
    dictionary: np.ndarray,
    coefficient_codebook: np.ndarray,
    residual_bits: int = 3,
    residual_scale_group_size: int = 8,
    residual_scale_percentile: float = 80.0,
) -> tuple[bytes, dict]:
    """Encode a base stream referencing the shared decoder tables by stable digest."""
    values = np.asarray(tiles, dtype=np.float32)
    if values.ndim != 2 or not len(values) or not values.shape[1] or not np.isfinite(values).all():
        raise SharedReferenceCodecError("tiles must be a non-empty finite rank-2 matrix")
    centers = _finite_table(dictionary, "sub-atom dictionary")
    coefficient_table = _finite_table(coefficient_codebook, "coefficient codebook")
    if residual_bits not in _SUPPORTED_RESIDUAL_BITS:
        raise SharedReferenceCodecError("unsupported residual bit width")
    if type(residual_scale_group_size) is not int or residual_scale_group_size < 1:
        raise SharedReferenceCodecError("residual scale group size must be a positive integer")
    if values.shape[1] % residual_scale_group_size:
        raise SharedReferenceCodecError("residual scale group size must divide tile width")
    if values.shape[1] % centers.shape[1]:
        raise SharedReferenceCodecError("shared dictionary dimension must divide tile width")
    segments = values.shape[1] // centers.shape[1]
    if coefficient_table.shape[1] != segments:
        raise SharedReferenceCodecError("coefficient codebook width does not match sub-atom segments")
    if not 0.0 < float(residual_scale_percentile) <= 100.0:
        raise SharedReferenceCodecError("residual scale percentile must be in (0, 100]")

    # These checks establish canonical uniqueness before writing any IDs.
    canonical_subatom_ids(centers)
    subatom_ids, raw_coefficients, _ = _assign_subatoms(values, centers)
    coefficient_ids = _nearest_labels(
        raw_coefficients.astype(np.float64), coefficient_table.astype(np.float64)
    ).astype(np.uint16)
    coefficient_bits = max(1, (len(coefficient_table) - 1).bit_length())
    coefficient_payload = _pack_ids(coefficient_ids, coefficient_bits)
    decoded_coefficients = coefficient_table[coefficient_ids]

    base = np.empty_like(values)
    subdim = centers.shape[1]
    for segment in range(segments):
        base[:, segment * subdim:(segment + 1) * subdim] = (
            decoded_coefficients[:, segment, None] * centers[subatom_ids[:, segment]]
        )
    residual = values - base

    tile_count, tile_dim = values.shape
    scale_group_count = tile_dim // residual_scale_group_size
    qmax = (1 << (residual_bits - 1)) - 1
    groups = residual.reshape(tile_count, scale_group_count, residual_scale_group_size)
    scale32 = np.percentile(
        np.abs(groups), float(residual_scale_percentile), axis=2
    ) / qmax
    scales = scale32.astype("<f2")
    underflow = (scale32 > 0.0) & (scales == 0.0)
    if np.any(underflow):
        scales[underflow] = np.nextafter(np.float16(0), np.float16(1), dtype=np.float16)
    decoded_scales = scales.astype(np.float32)
    codes_grouped = np.zeros_like(groups, dtype=np.int16)
    for index in range(scale_group_count):
        nz = decoded_scales[:, index] > 0.0
        if np.any(nz):
            codes_grouped[nz, index, :] = np.rint(
                groups[nz, index, :] / decoded_scales[nz, index, None]
            ).clip(-qmax, qmax).astype(np.int16)
    residual_payload = _pack_residuals(codes_grouped.reshape(tile_count, tile_dim), residual_bits)
    scale_payload = scales.tobytes(order="C")

    subatom_bits = max(1, (len(centers) - 1).bit_length())
    subatom_payload = _pack_unsigned(subatom_ids, subatom_bits)
    scale_groups_field = 0 if scale_group_count == 1 else scale_group_count
    header = SUBATOM_HEADER.pack(
        b"NCSB", SHARED_BASE_VERSION, residual_bits, tile_dim, subdim, len(centers),
        segments, tile_count, subatom_bits, scale_groups_field,
        0, len(subatom_payload), len(coefficient_payload), len(scale_payload),
        len(residual_payload),
    )
    digest = bytes.fromhex(_codebook_digest(centers, coefficient_table))[:16]
    stream = header + digest + subatom_payload + coefficient_payload + scale_payload + residual_payload

    restored = decode_shared_reference_tiles(stream, centers, coefficient_table)
    error = values.astype(np.float64) - restored.astype(np.float64)
    error_energy = float(np.sum(error * error))
    signal_energy = float(np.sum(values.astype(np.float64) ** 2))
    meta = {
        "schema": "neurocore.shared_reference_base.v1",
        "tile_count": int(tile_count),
        "tile_dimension": int(tile_dim),
        "dictionary_count": int(len(centers)),
        "coefficient_codebook_size": int(len(coefficient_table)),
        "subatom_id_bits": int(subatom_bits),
        "coefficient_id_bits": int(coefficient_bits),
        "shared_dictionary_embedded": False,
        "shared_coefficient_codebook_embedded": False,
        "shared_codebook_sha256": _codebook_digest(centers, coefficient_table),
        "shared_fingerprint_bytes": len(digest),
        "dictionary_bytes_embedded": 0,
        "coefficient_table_bytes_embedded": 0,
        "subatom_id_bytes": len(subatom_payload),
        "coefficient_id_bytes": len(coefficient_payload),
        "residual_scale_bytes": len(scale_payload),
        "residual_value_bytes": len(residual_payload),
        "stream_bytes": len(stream),
        "input_fp32_bytes": int(values.nbytes),
        "squared_error_sum": error_energy,
        "signal_energy_sum": signal_energy,
        "relative_rmse": math.sqrt(error_energy / max(signal_energy, 1e-30)),
    }
    return stream, meta


def decode_shared_reference_tiles(
    stream: bytes,
    dictionary: np.ndarray,
    coefficient_codebook: np.ndarray,
) -> np.ndarray:
    """Decode NCSB v3 with one separately loaded shared decoder."""
    if not isinstance(stream, bytes) or len(stream) < SUBATOM_HEADER.size + 16:
        raise SharedReferenceCodecError("shared-reference base stream is truncated")
    (
        magic, version, residual_bits, tile_dim, subdim, dictionary_count,
        segments, tile_count, id_bits, reserved, dictionary_bytes, id_bytes,
        coefficient_bytes, scale_bytes, residual_bytes,
    ) = SUBATOM_HEADER.unpack_from(stream)
    if magic != b"NCSB" or version != SHARED_BASE_VERSION:
        raise SharedReferenceCodecError("unsupported shared-reference base stream")
    centers = _finite_table(dictionary, "sub-atom dictionary")
    coefficient_table = _finite_table(coefficient_codebook, "coefficient codebook")
    if len(centers) != dictionary_count or centers.shape[1] != subdim:
        raise SharedReferenceCodecError("shared dictionary dimensions do not match stream")
    if coefficient_table.shape[1] != segments:
        raise SharedReferenceCodecError("shared coefficient codebook dimensions do not match stream")
    if stream[SUBATOM_HEADER.size:SUBATOM_HEADER.size + 16] != (
        bytes.fromhex(_codebook_digest(centers, coefficient_table))[:16]
    ):
        raise SharedReferenceCodecError("shared decoder fingerprint mismatch")
    if residual_bits not in _SUPPORTED_RESIDUAL_BITS or tile_dim < 1 or subdim < 1:
        raise SharedReferenceCodecError("invalid shared-reference base dimensions")
    if tile_dim % subdim or segments != tile_dim // subdim or tile_count < 1:
        raise SharedReferenceCodecError("shared-reference tile/segment dimensions mismatch")
    if reserved == 0:
        scale_group_count = 1
    else:
        if reserved < 2 or tile_dim % reserved:
            raise SharedReferenceCodecError("invalid shared-reference residual scale grouping")
        scale_group_count = reserved
    if id_bits != max(1, (dictionary_count - 1).bit_length()):
        raise SharedReferenceCodecError("shared sub-atom ID width mismatch")
    if dictionary_bytes != 0:
        raise SharedReferenceCodecError("shared-reference stream must not embed dictionary bytes")
    coefficient_bits = max(1, (len(coefficient_table) - 1).bit_length())
    if id_bytes != (tile_count * segments * id_bits + 7) // 8:
        raise SharedReferenceCodecError("shared sub-atom ID byte count mismatch")
    if coefficient_bytes != (tile_count * coefficient_bits + 7) // 8:
        raise SharedReferenceCodecError("shared coefficient ID byte count mismatch")
    if scale_bytes != tile_count * scale_group_count * 2:
        raise SharedReferenceCodecError("shared residual scale byte count mismatch")
    if residual_bytes != (tile_count * tile_dim * residual_bits + 7) // 8:
        raise SharedReferenceCodecError("shared residual value byte count mismatch")
    expected = SUBATOM_HEADER.size + 16 + id_bytes + coefficient_bytes + scale_bytes + residual_bytes
    if len(stream) != expected:
        raise SharedReferenceCodecError("shared-reference stream length mismatch")

    cursor = SUBATOM_HEADER.size + 16
    id_raw = stream[cursor:cursor + id_bytes]
    cursor += id_bytes
    ids = _unpack_unsigned(id_raw, tile_count * segments, id_bits).reshape(tile_count, segments)
    if np.any(ids >= dictionary_count):
        raise SharedReferenceCodecError("shared sub-atom ID is outside decoder dictionary")
    coefficient_raw = stream[cursor:cursor + coefficient_bytes]
    cursor += coefficient_bytes
    coefficient_ids = _unpack_ids(coefficient_raw, tile_count, coefficient_bits)
    if np.any(coefficient_ids >= len(coefficient_table)):
        raise SharedReferenceCodecError("shared coefficient ID is outside decoder codebook")
    coefficients = coefficient_table[coefficient_ids]
    scale_raw = stream[cursor:cursor + scale_bytes]
    cursor += scale_bytes
    scales = np.frombuffer(scale_raw, dtype="<f2").astype(np.float32).reshape(tile_count, scale_group_count)
    if not np.isfinite(scales).all() or np.any(scales < 0):
        raise SharedReferenceCodecError("shared residual scales are invalid")
    residual_raw = stream[cursor:cursor + residual_bytes]
    codes = _unpack_residuals(residual_raw, tile_count * tile_dim, residual_bits).reshape(tile_count, tile_dim)
    qmax = (1 << (residual_bits - 1)) - 1
    if np.any(codes < -qmax) or np.any(codes > qmax):
        raise SharedReferenceCodecError("shared residual code outside declared range")

    output = np.empty((tile_count, tile_dim), dtype=np.float32)
    for segment in range(segments):
        output[:, segment * subdim:(segment + 1) * subdim] = (
            coefficients[:, segment, None] * centers[ids[:, segment]]
        )
    group_size = tile_dim // scale_group_count
    residual_values = codes.astype(np.float32).reshape(tile_count, scale_group_count, group_size)
    residual_values *= scales[:, :, None]
    output += residual_values.reshape(tile_count, tile_dim)
    if not np.isfinite(output).all():
        raise SharedReferenceCodecError("shared-reference decoded values are non-finite")
    return output


def _encode_delta_indices(indices: np.ndarray) -> bytes:
    values = np.asarray(indices, dtype=np.int64)
    if values.ndim != 1 or (len(values) and (np.any(values < 0) or np.any(values[1:] <= values[:-1]))):
        raise SharedReferenceCodecError("correction indices must be sorted, unique and non-negative")
    output = bytearray()
    previous = -1
    for value in values.tolist():
        delta = int(value) - previous
        while delta >= 0x80:
            output.append((delta & 0x7F) | 0x80)
            delta >>= 7
        output.append(delta)
        previous = int(value)
    return bytes(output)


def _decode_delta_indices(payload: bytes, count: int, max_values: int) -> np.ndarray:
    decoded = np.empty(count, dtype=np.int64)
    cursor = 0
    previous = -1
    for index in range(count):
        delta = 0
        shift = 0
        while True:
            if cursor >= len(payload) or shift > 63:
                raise SharedReferenceCodecError("truncated correction index varint")
            byte = payload[cursor]
            cursor += 1
            delta |= (byte & 0x7F) << shift
            if not byte & 0x80:
                break
            shift += 7
        if delta <= 0:
            raise SharedReferenceCodecError("correction index delta must be positive")
        current = previous + delta
        if current >= max_values:
            raise SharedReferenceCodecError("correction index is outside tile payload")
        decoded[index] = current
        previous = current
    if cursor != len(payload):
        raise SharedReferenceCodecError("correction-index stream has trailing bytes")
    return decoded


def encode_shared_sparse_stream(
    tiles: np.ndarray,
    base_stream: bytes,
    dictionary: np.ndarray,
    coefficient_codebook: np.ndarray,
    outlier_fraction: float,
) -> tuple[bytes, dict]:
    values = np.asarray(tiles, dtype=np.float32)
    base = decode_shared_reference_tiles(base_stream, dictionary, coefficient_codebook)
    if values.shape != base.shape or not np.isfinite(values).all():
        raise SharedReferenceCodecError("shared sparse source/base shape or values are invalid")
    if not 0.0 <= float(outlier_fraction) < 1.0:
        raise SharedReferenceCodecError("outlier fraction must be in [0, 1)")
    error = values.astype(np.float64) - base.astype(np.float64)
    flat = error.reshape(-1)
    total = int(flat.size)
    count = min(total, int(math.ceil(total * float(outlier_fraction))))
    if count:
        chosen = np.argpartition(np.abs(flat), total - count)[-count:]
        indices = np.sort(chosen.astype(np.int64))
        corrections = flat[indices].astype("<f2")
        if not np.isfinite(corrections).all():
            raise SharedReferenceCodecError("FP16 sparse corrections are not finite")
    else:
        indices = np.empty(0, dtype=np.int64)
        corrections = np.empty(0, dtype="<f2")
    index_raw = _encode_delta_indices(indices)
    correction_raw = corrections.tobytes(order="C")
    base_z = zlib.compress(base_stream, level=9)
    index_z = zlib.compress(index_raw, level=9)
    correction_z = zlib.compress(correction_raw, level=9)
    header = SPARSE_HEADER.pack(
        SPARSE_MAGIC, SHARED_SPARSE_VERSION, 0, 0, values.shape[0], values.shape[1],
        count, len(base_z), len(index_z), len(correction_z),
    )
    stream = header + base_z + index_z + correction_z
    restored = decode_shared_sparse_stream(stream, dictionary, coefficient_codebook)
    final = values.astype(np.float64) - restored.astype(np.float64)
    error_energy = float(np.sum(final * final))
    signal_energy = float(np.sum(values.astype(np.float64) ** 2))
    return stream, {
        "encoded_stream_bytes": len(stream),
        "base_stream_bytes": len(base_stream),
        "base_zlib_bytes": len(base_z),
        "delta_index_zlib_bytes": len(index_z),
        "correction_zlib_bytes": len(correction_z),
        "outlier_count": count,
        "outlier_fraction_actual": count / max(1, total),
        "squared_error_sum": error_energy,
        "signal_energy_sum": signal_energy,
        "relative_rmse": math.sqrt(error_energy / max(signal_energy, 1e-30)),
        "index_encoding": "sorted_delta_varint",
        "correction_value_dtype": "float16",
    }


def decode_shared_sparse_stream(
    stream: bytes,
    dictionary: np.ndarray,
    coefficient_codebook: np.ndarray,
) -> np.ndarray:
    if not isinstance(stream, bytes) or len(stream) < SPARSE_HEADER.size:
        raise SharedReferenceCodecError("shared sparse stream is truncated")
    magic, version, reserved_byte, reserved_word, tile_count, tile_dim, outliers, base_len, index_len, correction_len = (
        SPARSE_HEADER.unpack_from(stream)
    )
    if magic != SPARSE_MAGIC or version != SHARED_SPARSE_VERSION or reserved_byte or reserved_word:
        raise SharedReferenceCodecError("unsupported shared sparse stream header")
    if tile_count < 1 or tile_dim < 1 or outliers > tile_count * tile_dim:
        raise SharedReferenceCodecError("invalid shared sparse dimensions")
    if len(stream) != SPARSE_HEADER.size + base_len + index_len + correction_len:
        raise SharedReferenceCodecError("shared sparse stream length mismatch")
    if min(base_len, index_len, correction_len) < 8:
        raise SharedReferenceCodecError("shared sparse compressed section is truncated")
    cursor = SPARSE_HEADER.size
    try:
        base_raw = zlib.decompress(stream[cursor:cursor + base_len])
        cursor += base_len
        index_raw = zlib.decompress(stream[cursor:cursor + index_len])
        cursor += index_len
        correction_raw = zlib.decompress(stream[cursor:cursor + correction_len])
    except zlib.error as exc:
        raise SharedReferenceCodecError("shared sparse compressed section is corrupt") from exc
    base = decode_shared_reference_tiles(base_raw, dictionary, coefficient_codebook)
    if base.shape != (tile_count, tile_dim):
        raise SharedReferenceCodecError("shared sparse base shape mismatch")
    indices = _decode_delta_indices(index_raw, outliers, tile_count * tile_dim)
    if len(correction_raw) != outliers * 2:
        raise SharedReferenceCodecError("shared sparse correction length mismatch")
    corrections = np.frombuffer(correction_raw, dtype="<f2").astype(np.float32)
    if not np.isfinite(corrections).all():
        raise SharedReferenceCodecError("shared sparse corrections are not finite")
    restored = base.copy().reshape(-1)
    if outliers:
        restored[indices] += corrections
    output = restored.reshape(tile_count, tile_dim)
    if not np.isfinite(output).all():
        raise SharedReferenceCodecError("shared sparse decoded values are non-finite")
    return output


def _encode_worker(input_zip: Path, model_path: Path, worker_id: int, output_zip: Path) -> dict:
    manifest, tiles = _read_sample_archive(Path(input_zip))
    dictionary, coefficient_table, model_meta = load_model(Path(model_path))
    for field in ("model_id", "revision", "plan_sha256"):
        if model_meta.get(field) != manifest.get(field):
            raise SharedReferenceCodecError(f"shared decoder {field} does not match worker sample")
    if int(manifest["worker_id"]) != worker_id or int(manifest["worker_count"]) != 20:
        raise SharedReferenceCodecError("worker ID/count does not match source shard")
    if any(tiles.shape[1] % group for group in SCALE_GROUP_SIZES):
        raise SharedReferenceCodecError("sample tile width must divide all residual groups")

    streams: dict[str, bytes] = {}
    variants: dict[str, dict] = {}
    for group in SCALE_GROUP_SIZES:
        for bits in RESIDUAL_WIDTHS:
            for percentile in SCALE_PERCENTILES:
                key = _key(bits, group, percentile)
                base_stream, base_meta = encode_shared_reference_tiles(
                    tiles, dictionary, coefficient_table, bits, group, percentile
                )
                stream, metrics = encode_shared_sparse_stream(
                    tiles, base_stream, dictionary, coefficient_table, (100.0 - percentile) / 100.0
                )
                restored = decode_shared_sparse_stream(stream, dictionary, coefficient_table)
                delta = tiles.astype(np.float64) - restored.astype(np.float64)
                expected_error = float(np.sum(delta * delta))
                expected_energy = float(np.sum(tiles.astype(np.float64) ** 2))
                expected_rmse = math.sqrt(expected_error / max(expected_energy, 1e-30))
                if not (
                    np.isclose(metrics["squared_error_sum"], expected_error, rtol=1e-10, atol=1e-12)
                    and np.isclose(metrics["signal_energy_sum"], expected_energy, rtol=1e-10, atol=1e-12)
                    and np.isclose(metrics["relative_rmse"], expected_rmse, rtol=1e-10, atol=1e-12)
                ):
                    raise SharedReferenceCodecError(f"{key} decoded metrics do not match source")
                projection_error, projection_energy, projection_ops = _projection_metrics(
                    tiles.astype("<f4", copy=False).tobytes(order="C"),
                    restored,
                    manifest["records"],
                    worker_id,
                )
                metrics.update({
                    "squared_projection_error_sum": projection_error,
                    "projection_energy_sum": projection_energy,
                    "projection_operations_estimate": projection_ops,
                    "residual_bits": bits,
                    "residual_scale_group_size": group,
                    "residual_scale_percentile": percentile,
                    "base_relative_rmse": float(base_meta["relative_rmse"]),
                    "worker_id": worker_id,
                    "stream_sha256": hashlib.sha256(stream).hexdigest(),
                    "shared_dictionary_embedded": False,
                    "shared_coefficient_codebook_embedded": False,
                })
                streams[key] = stream
                variants[key] = metrics

    report = {
        "schema": WORKER_SCHEMA,
        "status": "PASS_SHARED_REFERENCE_WORKER_ALL_CONFIGS",
        "worker_id": worker_id,
        "worker_count": 20,
        "model_id": manifest["model_id"],
        "revision": manifest["revision"],
        "plan_sha256": manifest["plan_sha256"],
        "global_codebook_sha256": model_meta["global_codebook_sha256"],
        "global_model_bytes": Path(model_path).stat().st_size,
        "sample_task_count": int(manifest["task_count"]),
        "source_mxfp4_bytes": int(manifest["source_bytes_fetched"]),
        "decoded_fp32_bytes": int(manifest["decoded_fp32_bytes"]),
        "tile_count": int(len(tiles)),
        "tile_dimension": int(tiles.shape[1]),
        "sample_records": [
            {
                **record,
                "tile_start": int(record["decoded_offset"]) // (32 * 4),
                "tile_count": int(record["decoded_bytes"]) // (32 * 4),
            }
            for record in manifest["records"]
        ],
        "configuration_count": len(variants),
        "variants": variants,
        "scope": "20-way stratified routed-expert W1/W2/W3 samples only; shared-reference lossy streams",
    }
    out = Path(output_zip)
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_STORED) as archive:
        archive.writestr("shared-reference-worker-report.json", _json_bytes(report))
        for key, payload in streams.items():
            archive.writestr(f"{key}/stream.ncso2", payload)
    report["worker_artifact_bytes"] = out.stat().st_size
    return report


def _build_bundle(
    worker_paths: list[Path],
    config: str,
    model_bytes: bytes,
    bundle_identity: dict,
) -> bytes:
    buffer = io.BytesIO()
    worker_files = []
    tensor_records = []
    payloads = []
    for path in sorted(worker_paths):
        with zipfile.ZipFile(path) as worker_zip:
            report = json.loads(worker_zip.read("shared-reference-worker-report.json").decode("utf-8"))
            payload = worker_zip.read(f"{config}/stream.ncso2")
        wid = int(report["worker_id"])
        file_name = f"workers/worker-{wid:02d}.ncso2"
        payloads.append((file_name, payload))
        worker_files.append({
            "worker_id": wid,
            "file": file_name,
            "bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
            "tile_count": int(report["tile_count"]),
            "task_count": int(report["sample_task_count"]),
        })
        for record in report.get("sample_records", []):
            tensor_records.append({"worker_id": wid, **record})
    manifest = {
        "schema": BUNDLE_SCHEMA,
        **bundle_identity,
        "configuration": config,
        "worker_count": len(worker_files),
        "worker_files": worker_files,
        "shared_model_file": "shared/neurocore-global-subatom-model.npz",
        "shared_model_bytes": len(model_bytes),
        "shared_model_sha256": hashlib.sha256(model_bytes).hexdigest(),
        "tensor_index_file": "tensor-index.json",
        "tensor_index_records": len(tensor_records),
        "sample_only": True,
        "full_model_archive": False,
        "dictionary_embedded_per_worker": False,
        "coefficient_codebook_embedded_per_worker": False,
    }
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_STORED) as archive:
        archive.writestr("shared/neurocore-global-subatom-model.npz", model_bytes)
        for name, payload in payloads:
            archive.writestr(name, payload)
        archive.writestr("tensor-index.json", _json_bytes({"records": tensor_records}))
        archive.writestr("manifest.json", _json_bytes(manifest))
    return buffer.getvalue()


def _projection_metrics(source: bytes, restored: np.ndarray, records: list[dict], worker_id: int):
    flat = restored.reshape(-1)
    error = 0.0
    energy = 0.0
    operations = 0
    for record in sorted(records, key=lambda item: int(item["decoded_offset"])):
        offset = int(record["decoded_offset"])
        size = int(record["decoded_bytes"])
        rows = int(record["rows"])
        values = int(record["values"])
        width = values // rows
        source_matrix = np.frombuffer(source[offset:offset + size], dtype="<f4").reshape(rows, width)
        restored_matrix = flat[offset // 4:(offset // 4) + values].reshape(rows, width)
        activation = np.sin(
            np.arange(width, dtype=np.float32) * np.float32(0.013)
            + np.float32(worker_id * 0.17)
        )
        reference = source_matrix @ activation
        projected = restored_matrix @ activation
        delta = reference.astype(np.float64) - projected.astype(np.float64)
        error += float(np.sum(delta * delta))
        energy += float(np.sum(reference.astype(np.float64) ** 2))
        operations += 2 * rows * width
    return error, energy, operations


def _verify_bundle(bundle_path: Path, sample_dir: Path, model_path: Path) -> dict:
    dictionary, coefficient_table, model_meta = load_model(model_path)
    model_bytes = Path(model_path).read_bytes()
    sample_paths = sorted(Path(sample_dir).rglob("sample-worker-*.zip"))
    if len(sample_paths) != 20:
        raise SharedReferenceCodecError(f"expected 20 sample shards, found {len(sample_paths)}")
    samples = {}
    for path in sample_paths:
        manifest, values = _read_sample_archive(path)
        wid = int(manifest["worker_id"])
        if wid in samples or not 0 <= wid < 20:
            raise SharedReferenceCodecError("duplicate or invalid sample worker ID")
        samples[wid] = (manifest, values)
    if sorted(samples) != list(range(20)):
        raise SharedReferenceCodecError("sample worker IDs are incomplete")

    worker_weight_error = 0.0
    worker_weight_energy = 0.0
    projection_error = 0.0
    projection_energy = 0.0
    projection_ops = 0
    source_mxfp4_bytes = 0
    decoded_bytes = 0
    task_count = 0
    worker_results = []
    with zipfile.ZipFile(bundle_path) as bundle:
        manifest = json.loads(bundle.read("manifest.json").decode("utf-8"))
        if manifest.get("schema") != BUNDLE_SCHEMA or manifest.get("worker_count") != 20:
            raise SharedReferenceCodecError("invalid shared-reference bundle manifest")
        if bundle.read(manifest["shared_model_file"]) != model_bytes:
            raise SharedReferenceCodecError("bundled shared decoder bytes differ from audited model")
        if manifest.get("shared_model_sha256") != hashlib.sha256(model_bytes).hexdigest():
            raise SharedReferenceCodecError("bundled shared decoder hash mismatch")
        records = json.loads(bundle.read(manifest["tensor_index_file"]).decode("utf-8"))["records"]
        if len(records) != int(manifest.get("tensor_index_records", -1)):
            raise SharedReferenceCodecError("tensor index record count mismatch")
        for item in manifest["worker_files"]:
            wid = int(item["worker_id"])
            if wid not in samples:
                raise SharedReferenceCodecError("bundle worker has no matching source sample")
            payload = bundle.read(item["file"])
            if len(payload) != int(item["bytes"]) or hashlib.sha256(payload).hexdigest() != item["sha256"]:
                raise SharedReferenceCodecError("bundle worker stream byte/hash mismatch")
            sample_manifest, source_values = samples[wid]
            restored = decode_shared_sparse_stream(payload, dictionary, coefficient_table)
            if restored.shape != source_values.shape:
                raise SharedReferenceCodecError(f"worker {wid} decoded tensor shape mismatch")
            delta = source_values.astype(np.float64) - restored.astype(np.float64)
            error = float(np.sum(delta * delta))
            energy = float(np.sum(source_values.astype(np.float64) ** 2))
            per_records = [record for record in records if int(record["worker_id"]) == wid]
            p_error, p_energy, p_ops = _projection_metrics(
                source_values.astype("<f4", copy=False).tobytes(order="C"), restored, per_records, wid
            )
            worker_weight_error += error
            worker_weight_energy += energy
            projection_error += p_error
            projection_energy += p_energy
            projection_ops += p_ops
            source_mxfp4_bytes += int(sample_manifest["source_bytes_fetched"])
            decoded_bytes += int(source_values.size) * 4
            task_count += int(sample_manifest["task_count"])
            worker_weight_rmse = math.sqrt(error / max(energy, 1e-30))
            worker_projection_rmse = math.sqrt(p_error / max(p_energy, 1e-30))
            worker_results.append({
                "worker_id": wid,
                "task_count": int(sample_manifest["task_count"]),
                "tile_count": int(len(restored)),
                "scalar_value_count": int(source_values.size),
                "decoded_fp32_bytes": int(source_values.size * 4),
                "weight_rmse": worker_weight_rmse,
                "projection_rmse": worker_projection_rmse,
                "weight_rmse_5pct_pass": worker_weight_rmse <= 0.05,
                "projection_rmse_5pct_pass": worker_projection_rmse <= 0.05,
                "both_rmse_5pct_pass": worker_weight_rmse <= 0.05 and worker_projection_rmse <= 0.05,
                "status": "PASS_SHARED_REFERENCE_DECODE_AND_PROJECT",
            })
    if len(worker_results) != 20 or sorted(x["worker_id"] for x in worker_results) != list(range(20)):
        raise SharedReferenceCodecError("bundle did not verify all 20 unique workers")
    weight_rmse = math.sqrt(worker_weight_error / max(worker_weight_energy, 1e-30))
    projection_rmse = math.sqrt(projection_error / max(projection_energy, 1e-30))
    manifest_decoded_fp32_bytes = sum(
        int(sample_manifest["decoded_fp32_bytes"])
        for sample_manifest, _ in samples.values()
    )
    if decoded_bytes != manifest_decoded_fp32_bytes:
        raise SharedReferenceCodecError(
            f"decoded FP32 byte accounting mismatch: sample arrays={decoded_bytes}, manifests={manifest_decoded_fp32_bytes}"
        )
    worker_weight_failures = sum(not item["weight_rmse_5pct_pass"] for item in worker_results)
    worker_projection_failures = sum(not item["projection_rmse_5pct_pass"] for item in worker_results)
    worker_both_failures = sum(not item["both_rmse_5pct_pass"] for item in worker_results)
    return {
        "status": "PASS_SHARED_REFERENCE_BUNDLE_DECODE_AND_PROJECTION",
        "workers_expected": 20,
        "workers_verified": len(worker_results),
        "sampled_tensor_count": task_count,
        "sampled_values_decoded": decoded_bytes // 4,
        "sampled_tile_count": sum(int(item["tile_count"]) for item in worker_results),
        "source_mxfp4_bytes": source_mxfp4_bytes,
        "decoded_source_bytes": decoded_bytes,
        "decoded_fp32_bytes_manifest_verified": manifest_decoded_fp32_bytes,
        "decoded_fp32_byte_accounting_pass": True,
        "exact_bundle_bytes": Path(bundle_path).stat().st_size,
        "relative_weight_rmse": weight_rmse,
        "relative_projection_rmse": projection_rmse,
        "projection_operations_estimate": projection_ops,
        "quality_threshold_5pct_weight_rmse_pass": weight_rmse <= 0.05,
        "quality_threshold_5pct_projection_rmse_pass": projection_rmse <= 0.05,
        "quality_threshold_5pct_both_pass": weight_rmse <= 0.05 and projection_rmse <= 0.05,
        "workers_with_weight_rmse_over_5pct": worker_weight_failures,
        "workers_with_projection_rmse_over_5pct": worker_projection_failures,
        "workers_with_either_rmse_over_5pct": worker_both_failures,
        "all_workers_weight_rmse_5pct_pass": worker_weight_failures == 0,
        "all_workers_projection_rmse_5pct_pass": worker_projection_failures == 0,
        "all_workers_both_rmse_5pct_pass": worker_both_failures == 0,
        "max_worker_weight_rmse": max(item["weight_rmse"] for item in worker_results),
        "max_worker_projection_rmse": max(item["projection_rmse"] for item in worker_results),
        "all_workers_verified": True,
        "worker_reports": sorted(worker_results, key=lambda x: x["worker_id"]),
        "full_model_weights_loaded": False,
        "full_autoregressive_language_generation": False,
        "full_model_archive_built": False,
        "full_model_weight_compression_proven": False,
        "ten_thousand_x_goal_proven": False,
    }


def _merge(shards_dir: Path, model_path: Path, samples_dir: Path, output_dir: Path) -> dict:
    paths = sorted(Path(shards_dir).rglob("shared-reference-worker-*.zip"))
    if len(paths) != 20:
        raise SharedReferenceCodecError(f"expected 20 worker ZIPs, found {len(paths)}")
    dictionary, coefficient_table, model_meta = load_model(model_path)
    model_bytes = Path(model_path).read_bytes()
    reports = []
    worker_ids = []
    for path in paths:
        with zipfile.ZipFile(path) as archive:
            report = json.loads(archive.read("shared-reference-worker-report.json").decode("utf-8"))
            if report.get("schema") != WORKER_SCHEMA or report.get("status") != "PASS_SHARED_REFERENCE_WORKER_ALL_CONFIGS":
                raise SharedReferenceCodecError(f"worker report status/schema invalid: {path.name}")
            worker_ids.append(int(report["worker_id"]))
            reports.append(report)
            for key in [_key(b, g, p) for g in SCALE_GROUP_SIZES for b in RESIDUAL_WIDTHS for p in SCALE_PERCENTILES]:
                payload = archive.read(f"{key}/stream.ncso2")
                metrics = report["variants"][key]
                if len(payload) != int(metrics["encoded_stream_bytes"]):
                    raise SharedReferenceCodecError(f"worker stream size mismatch: {path.name}/{key}")
                if hashlib.sha256(payload).hexdigest() != metrics["stream_sha256"]:
                    raise SharedReferenceCodecError(f"worker stream hash mismatch: {path.name}/{key}")
    if sorted(worker_ids) != list(range(20)) or len(set(worker_ids)) != 20:
        raise SharedReferenceCodecError("worker IDs missing or duplicated")
    identities = {
        (x.get("model_id"), x.get("revision"), x.get("plan_sha256"), x.get("global_codebook_sha256"), x.get("global_model_bytes"))
        for x in reports
    }
    if len(identities) != 1:
        raise SharedReferenceCodecError("workers do not share checkpoint, plan and shared decoder identity")
    model_id, revision, plan_sha, digest, model_size = next(iter(identities))
    if digest != model_meta.get("global_codebook_sha256") or int(model_size) != len(model_bytes):
        raise SharedReferenceCodecError("worker codebook identity/size differs from merged shared model")
    tile_dimensions = {int(x["tile_dimension"]) for x in reports}
    if len(tile_dimensions) != 1:
        raise SharedReferenceCodecError("worker tile dimensions differ")
    keys = [_key(b, g, p) for g in SCALE_GROUP_SIZES for b in RESIDUAL_WIDTHS for p in SCALE_PERCENTILES]
    bundle_identity = {
        "model_id": model_id,
        "revision": revision,
        "plan_sha256": plan_sha,
        "global_codebook_sha256": digest,
        "shared_model_bytes": len(model_bytes),
        "source_mxfp4_bytes": sum(int(x["source_mxfp4_bytes"]) for x in reports),
        "decoded_fp32_bytes": sum(int(x["decoded_fp32_bytes"]) for x in reports),
        "tile_dimension": next(iter(tile_dimensions)),
    }
    results = {}
    bundle_bytes_by_key = {}
    for key in keys:
        rows = [x["variants"][key] for x in reports]
        if any(int(row["worker_id"]) != int(report["worker_id"]) for row, report in zip(rows, reports)):
            raise SharedReferenceCodecError("worker variant ownership mismatch")
        encoded_bytes = sum(int(x["encoded_stream_bytes"]) for x in rows)
        error_energy = sum(float(x["squared_error_sum"]) for x in rows)
        signal_energy = sum(float(x["signal_energy_sum"]) for x in rows)
        rmse = math.sqrt(error_energy / max(signal_energy, 1e-30))
        bundle = _build_bundle(paths, key, model_bytes, bundle_identity)
        bundle_bytes_by_key[key] = bundle
        source_bytes = int(bundle_identity["source_mxfp4_bytes"])
        results[key] = {
            "configuration": key,
            "encoded_worker_stream_bytes": encoded_bytes,
            "shared_model_bytes_counted_once": len(model_bytes),
            "exact_bundle_bytes_including_zip_and_tensor_index": len(bundle),
            "source_mxfp4_bytes": source_bytes,
            "compression_ratio_vs_source_mxfp4": source_bytes / max(1, len(bundle)),
            "relative_weight_rmse": rmse,
            "relative_projection_rmse": math.sqrt(
                sum(float(x["squared_projection_error_sum"]) for x in rows)
                / max(sum(float(x["projection_energy_sum"]) for x in rows), 1e-30)
            ),
            "weight_quality_threshold_5pct_pass": rmse <= 0.05,
            "projection_quality_threshold_5pct_pass": math.sqrt(
                sum(float(x["squared_projection_error_sum"]) for x in rows)
                / max(sum(float(x["projection_energy_sum"]) for x in rows), 1e-30)
            ) <= 0.05,
            "quality_threshold_5pct_pass": (
                rmse <= 0.05
                and math.sqrt(
                    sum(float(x["squared_projection_error_sum"]) for x in rows)
                    / max(sum(float(x["projection_energy_sum"]) for x in rows), 1e-30)
                ) <= 0.05
            ),
            "worker_count": 20,
            "all_worker_stream_hashes_verified": True,
        }
    under5 = [k for k, v in results.items() if v["quality_threshold_5pct_pass"]]
    smallest = min(keys, key=lambda k: (results[k]["exact_bundle_bytes_including_zip_and_tensor_index"], results[k]["relative_weight_rmse"]))
    best_quality = min(
        keys,
        key=lambda k: (
            max(results[k]["relative_weight_rmse"], results[k]["relative_projection_rmse"]),
            results[k]["exact_bundle_bytes_including_zip_and_tensor_index"],
        ),
    )
    selected = min(
        under5,
        key=lambda k: (results[k]["exact_bundle_bytes_including_zip_and_tensor_index"], results[k]["relative_weight_rmse"]),
    ) if under5 else best_quality
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    bundle_path = out / f"neurocore-shared-reference-{selected}-sample-bundle.zip"
    bundle_path.write_bytes(bundle_bytes_by_key[selected])
    inference = _verify_bundle(bundle_path, samples_dir, model_path)
    inference.update({
        "configuration": selected,
        "source_size_reduction_percent": 100.0 * (
            1.0 - inference["exact_bundle_bytes"] / max(1, inference["source_mxfp4_bytes"])
        ),
        "compression_ratio_vs_source_mxfp4": inference["source_mxfp4_bytes"] / max(1, inference["exact_bundle_bytes"]),
        "shared_decoder_embedded_once": True,
        "worker_streams_reference_external_codebook": True,
        "selected_by": "smallest exact bundle with <=5% aggregate weight and projection RMSE" if under5 else "best available combined weight/projection RMSE; no configuration met both 5% thresholds",
    })
    report = {
        "schema": REPORT_SCHEMA,
        "status": "PASS_SHARED_REFERENCE_MERGE_AND_INFERENCE" if inference["status"] == "PASS_SHARED_REFERENCE_BUNDLE_DECODE_AND_PROJECTION" else "FAIL",
        "model_id": model_id,
        "revision": revision,
        "plan_sha256": plan_sha,
        "global_codebook_sha256": digest,
        "worker_count": 20,
        "worker_ids": sorted(worker_ids),
        "sample_task_count": sum(int(x["sample_task_count"]) for x in reports),
        "source_mxfp4_bytes": bundle_identity["source_mxfp4_bytes"],
        "decoded_fp32_bytes": bundle_identity["decoded_fp32_bytes"],
        "configuration_count": len(results),
        "quality_threshold_rmse": 0.05,
        "under_5pct_configuration_count": len(under5),
        "smallest_bundle_configuration": smallest,
        "best_quality_configuration": best_quality,
        "selected_configuration": selected,
        "selected_bundle_file": bundle_path.name,
        "selected_bundle_bytes": len(bundle_bytes_by_key[selected]),
        "configurations": results,
        "selected_inference": inference,
        "training_performed": False,
        "full_model_weights_loaded": False,
        "full_autoregressive_language_generation": False,
        "full_model_archive_built": False,
        "full_model_weight_compression_proven": False,
        "ten_thousand_x_goal_proven": False,
        "scope": "sample-only merge and sampled matrix-vector projections; no full Transformer forward pass",
    }
    (out / "neurocore-shared-reference-merge-report.json").write_bytes(_json_bytes(report))
    (out / "neurocore-shared-reference-inference-report.json").write_bytes(_json_bytes(inference))
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    worker = commands.add_parser("worker")
    worker.add_argument("--input-zip", type=Path, required=True)
    worker.add_argument("--model", type=Path, required=True)
    worker.add_argument("--worker-id", type=int, required=True)
    worker.add_argument("--output", type=Path, required=True)
    merge = commands.add_parser("merge")
    merge.add_argument("--shards-dir", type=Path, required=True)
    merge.add_argument("--model", type=Path, required=True)
    merge.add_argument("--samples-dir", type=Path, required=True)
    merge.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "worker":
        result = _encode_worker(args.input_zip, args.model, args.worker_id, args.output)
    else:
        result = _merge(args.shards_dir, args.model, args.samples_dir, args.output_dir)
    print(json.dumps(result, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
