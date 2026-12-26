#!/usr/bin/env python3
"""Sparse outlier correction codec for NeuroCore's sub-atom residual stream.

The encoder percentile-clips residual scales, then stores exact-ish FP16
corrections for the largest reconstruction-error positions. This is a lossy,
sampled-weight experiment; it does not claim full-checkpoint compression.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import struct
import zlib
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

import numpy as np

from canonical_subatom_factorization import (
    SubAtomCodecError,
    _read_sample_archive,
    decode_subatom_tiles,
    encode_subatom_tiles,
    load_model,
)

RESIDUAL_WIDTHS = (2, 3)
SCALE_GROUP_SIZES = (32, 16, 8)
SCALE_PERCENTILES = (60.0, 70.0, 80.0, 90.0, 95.0, 98.0, 100.0)
_WORKER_SCHEMA = "neurocore.sparse_outlier_worker.v1"
_GLOBAL_SCHEMA = "neurocore.sparse_outlier_global.v1"
_MAGIC = b"NCSO"
_VERSION = 1
# magic, version, reserved byte, reserved uint16, tile count, tile dimension,
# outlier count, compressed base length, compressed delta-index length,
# compressed correction-value length
_HEADER = struct.Struct("<4sBBHIIIIII")


class SparseOutlierCodecError(ValueError):
    """Invalid sparse outlier stream, worker, or merge report."""


def _config_key(bits: int, group_size: int, percentile: float) -> str:
    return f"rb{bits}_g{group_size}_p{int(percentile)}"


def _json_bytes(value: dict) -> bytes:
    return (json.dumps(value, sort_keys=True, indent=2) + "\n").encode("utf-8")


def _build_sample_bundle(
    shard_paths: list[Path],
    config_key: str,
    model_bytes: bytes,
    bundle_manifest: dict,
) -> bytes:
    """Build an exact, deployable sampled bundle and return its serialized ZIP bytes."""
    buffer = io.BytesIO()
    worker_payloads: list[tuple[str, bytes]] = []
    worker_records: list[dict] = []
    for path in sorted(shard_paths):
        with ZipFile(path) as worker_archive:
            report = json.loads(worker_archive.read("sparse-outlier-report.json").decode("utf-8"))
            payload = worker_archive.read(f"{config_key}/stream.ncso")
        worker_id = int(report["worker_id"])
        file_name = f"workers/worker-{worker_id:02d}.ncso"
        worker_payloads.append((file_name, payload))
        worker_records.append({
            "worker_id": worker_id,
            "file": file_name,
            "bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
            "tile_count": int(report["tile_count"]),
            "sample_records": report.get("sample_records", []),
        })
    manifest = dict(bundle_manifest)
    manifest.update({
        "schema": "neurocore.sparse_outlier_sample_bundle.v1",
        "configuration": config_key,
        "worker_files": worker_records,
        "shared_model_file": "shared/neurocore-global-subatom-model.npz",
        "shared_model_bytes": len(model_bytes),
        "shared_model_sha256": hashlib.sha256(model_bytes).hexdigest(),
        "sample_only": True,
        "full_model_archive": False,
    })
    with ZipFile(buffer, "w", compression=ZIP_STORED) as bundle:
        bundle.writestr("shared/neurocore-global-subatom-model.npz", model_bytes)
        for file_name, payload in worker_payloads:
            bundle.writestr(file_name, payload)
        bundle.writestr("manifest.json", _json_bytes(manifest))
    return buffer.getvalue()


def _encode_delta_indices(indices: np.ndarray) -> bytes:
    values = np.asarray(indices, dtype=np.int64)
    if values.ndim != 1:
        raise SparseOutlierCodecError("sparse indices must be rank one")
    if len(values) and (np.any(values < 0) or np.any(values[1:] <= values[:-1])):
        raise SparseOutlierCodecError("sparse indices must be non-negative, sorted and unique")
    output = bytearray()
    previous = -1
    for value in values.tolist():
        delta = int(value) - previous
        if delta <= 0:
            raise SparseOutlierCodecError("sparse index delta must be positive")
        while delta >= 0x80:
            output.append((delta & 0x7F) | 0x80)
            delta >>= 7
        output.append(delta)
        previous = int(value)
    return bytes(output)


def _decode_delta_indices(payload: bytes, count: int, max_values: int) -> np.ndarray:
    if type(count) is not int or count < 0 or type(max_values) is not int or max_values < 0:
        raise SparseOutlierCodecError("invalid sparse index dimensions")
    decoded = np.empty(count, dtype=np.int64)
    cursor = 0
    previous = -1
    for item in range(count):
        delta = 0
        shift = 0
        while True:
            if cursor >= len(payload) or shift > 63:
                raise SparseOutlierCodecError("truncated or oversized sparse index varint")
            byte = payload[cursor]
            cursor += 1
            delta |= (byte & 0x7F) << shift
            if not (byte & 0x80):
                break
            shift += 7
        if delta <= 0:
            raise SparseOutlierCodecError("sparse index delta must be positive")
        current = previous + delta
        if current >= max_values:
            raise SparseOutlierCodecError("sparse correction index is out of range")
        decoded[item] = current
        previous = current
    if cursor != len(payload):
        raise SparseOutlierCodecError("sparse index payload has trailing bytes")
    return decoded


def encode_sparse_outlier_stream(
    tiles: np.ndarray,
    base_stream: bytes,
    outlier_fraction: float,
) -> tuple[bytes, dict]:
    """Wrap an NCSB base stream with FP16 corrections at the largest-error positions.

    outlier_fraction is a fraction in [0, 1]. The selected corrections are
    ranked by absolute reconstruction error and encoded as sorted delta-varints
    plus FP16 correction values.
    """
    values = np.asarray(tiles, dtype=np.float32)
    if values.ndim != 2 or not len(values) or not values.shape[1]:
        raise SparseOutlierCodecError("tiles must be a non-empty rank-2 matrix")
    if not np.isfinite(values).all():
        raise SparseOutlierCodecError("tiles must contain finite values")
    if not isinstance(base_stream, bytes) or not base_stream:
        raise SparseOutlierCodecError("base stream must be non-empty bytes")
    if (
        type(outlier_fraction) not in (int, float)
        or not math.isfinite(float(outlier_fraction))
        or not 0.0 <= float(outlier_fraction) < 1.0
    ):
        raise SparseOutlierCodecError("outlier_fraction must be in [0, 1)")
    outlier_fraction = float(outlier_fraction)

    base = decode_subatom_tiles(base_stream)
    if base.shape != values.shape:
        raise SparseOutlierCodecError("base stream shape does not match source tiles")
    error = values.astype(np.float64) - base.astype(np.float64)
    flat_error = error.reshape(-1)
    total_values = int(flat_error.size)
    outlier_count = min(total_values, int(math.ceil(total_values * outlier_fraction)))
    if outlier_count:
        selected = np.argpartition(np.abs(flat_error), total_values - outlier_count)[-outlier_count:]
        indices = np.sort(selected.astype(np.int64))
        corrections = flat_error[indices].astype("<f2")
        if not np.isfinite(corrections).all():
            raise SparseOutlierCodecError("FP16 sparse corrections overflowed or became non-finite")
    else:
        indices = np.empty(0, dtype=np.int64)
        corrections = np.empty(0, dtype="<f2")

    index_payload = _encode_delta_indices(indices)
    correction_payload = corrections.tobytes(order="C")
    base_z = zlib.compress(base_stream, level=9)
    index_z = zlib.compress(index_payload, level=9)
    correction_z = zlib.compress(correction_payload, level=9)
    header = _HEADER.pack(
        _MAGIC, _VERSION, 0, 0, int(values.shape[0]), int(values.shape[1]),
        outlier_count, len(base_z), len(index_z), len(correction_z),
    )
    stream = header + base_z + index_z + correction_z

    restored = decode_sparse_outlier_stream(stream)
    final_error = values.astype(np.float64) - restored.astype(np.float64)
    squared_error = float(np.sum(final_error * final_error))
    signal_energy = float(np.sum(values.astype(np.float64) ** 2))
    return stream, {
        "tile_count": int(values.shape[0]),
        "tile_dimension": int(values.shape[1]),
        "outlier_count": outlier_count,
        "outlier_fraction_actual": outlier_count / max(1, total_values),
        "encoded_stream_bytes": len(stream),
        "base_stream_bytes": len(base_stream),
        "base_zlib_bytes": len(base_z),
        "delta_index_raw_bytes": len(index_payload),
        "delta_index_zlib_bytes": len(index_z),
        "correction_raw_bytes": len(correction_payload),
        "correction_zlib_bytes": len(correction_z),
        "squared_error_sum": squared_error,
        "signal_energy_sum": signal_energy,
        "relative_rmse": math.sqrt(squared_error / max(signal_energy, 1e-30)),
        "correction_value_dtype": "float16",
        "index_encoding": "sorted_delta_varint",
    }


def decode_sparse_outlier_stream(stream: bytes) -> np.ndarray:
    """Decode an NCSO stream and apply its sparse FP16 corrections."""
    if not isinstance(stream, bytes) or len(stream) < _HEADER.size:
        raise SparseOutlierCodecError("sparse outlier stream is truncated")
    (
        magic, version, reserved_byte, reserved_word, tile_count, tile_dim,
        outlier_count, base_len, index_len, correction_len,
    ) = _HEADER.unpack_from(stream)
    if magic != _MAGIC or version != _VERSION or reserved_byte != 0 or reserved_word != 0:
        raise SparseOutlierCodecError("unsupported sparse outlier header")
    if tile_count < 1 or tile_dim < 1 or outlier_count > tile_count * tile_dim:
        raise SparseOutlierCodecError("invalid sparse outlier dimensions")
    expected_size = _HEADER.size + base_len + index_len + correction_len
    if len(stream) != expected_size or min(base_len, index_len, correction_len) < 8:
        raise SparseOutlierCodecError("sparse outlier lengths do not match header")
    cursor = _HEADER.size
    try:
        base_raw = zlib.decompress(stream[cursor:cursor + base_len])
        cursor += base_len
        index_raw = zlib.decompress(stream[cursor:cursor + index_len])
        cursor += index_len
        correction_raw = zlib.decompress(stream[cursor:cursor + correction_len])
    except zlib.error as exc:
        raise SparseOutlierCodecError("sparse outlier compressed section is corrupt") from exc

    base = decode_subatom_tiles(base_raw)
    if base.shape != (tile_count, tile_dim):
        raise SparseOutlierCodecError("decoded base shape does not match sparse header")
    indices = _decode_delta_indices(index_raw, outlier_count, tile_count * tile_dim)
    if len(correction_raw) != outlier_count * 2:
        raise SparseOutlierCodecError("sparse correction byte count mismatch")
    corrections = np.frombuffer(correction_raw, dtype="<f2").astype(np.float32)
    if not np.isfinite(corrections).all():
        raise SparseOutlierCodecError("sparse corrections contain non-finite values")
    restored = base.copy().reshape(-1)
    if outlier_count:
        restored[indices] += corrections
    result = restored.reshape(tile_count, tile_dim)
    if not np.isfinite(result).all():
        raise SparseOutlierCodecError("decoded sparse output contains non-finite values")
    return result


def encode_sparse_outlier_worker(
    input_zip: Path,
    model_path: Path,
    output_zip: Path,
    expected_worker_id: int | None = None,
) -> dict:
    """Encode one real-weight sample shard across all sparse-outlier settings."""
    manifest, tiles = _read_sample_archive(Path(input_zip))
    dictionary, coefficient_codebook, model_meta = load_model(Path(model_path))
    for key in ("model_id", "revision", "plan_sha256"):
        if model_meta.get(key) != manifest.get(key):
            raise SparseOutlierCodecError(f"global model {key} does not match sample shard")
    worker_id = int(manifest["worker_id"])
    if expected_worker_id is not None and worker_id != expected_worker_id:
        raise SparseOutlierCodecError("sample shard worker ID does not match requested worker")
    if int(manifest.get("worker_count", -1)) < 1:
        raise SparseOutlierCodecError("sample shard has an invalid worker count")
    if tiles.shape[1] % max(SCALE_GROUP_SIZES):
        raise SparseOutlierCodecError("tile width must divide every configured scale group")

    variants: dict[str, dict] = {}
    streams: dict[str, bytes] = {}
    for group_size in SCALE_GROUP_SIZES:
        for bits in RESIDUAL_WIDTHS:
            for percentile in SCALE_PERCENTILES:
                key = _config_key(bits, group_size, percentile)
                base_stream, base_meta = encode_subatom_tiles(
                    tiles,
                    dictionary,
                    coefficient_codebook,
                    residual_bits=bits,
                    residual_scale_group_size=group_size,
                    residual_scale_percentile=percentile,
                )
                outlier_fraction = (100.0 - percentile) / 100.0
                stream, metrics = encode_sparse_outlier_stream(
                    tiles, base_stream, outlier_fraction
                )
                restored = decode_sparse_outlier_stream(stream)
                if restored.shape != tiles.shape or not np.isfinite(restored).all():
                    raise SparseOutlierCodecError(f"{key} round-trip shape / finite check failed")
                expected_error = tiles.astype(np.float64) - restored.astype(np.float64)
                expected_energy = float(np.sum(expected_error * expected_error))
                expected_signal = float(np.sum(tiles.astype(np.float64) ** 2))
                expected_rmse = math.sqrt(expected_energy / max(expected_signal, 1e-30))
                if (
                    not np.isclose(metrics["squared_error_sum"], expected_energy, rtol=1e-10, atol=1e-12)
                    or not np.isclose(metrics["signal_energy_sum"], expected_signal, rtol=1e-10, atol=1e-12)
                    or not np.isclose(metrics["relative_rmse"], expected_rmse, rtol=1e-10, atol=1e-12)
                ):
                    raise SparseOutlierCodecError(f"{key} reconstruction metrics do not match decoded values")
                metrics.update({
                    "residual_bits": bits,
                    "residual_scale_group_size": group_size,
                    "residual_scale_percentile": percentile,
                    "requested_outlier_fraction": outlier_fraction,
                    "base_relative_rmse": float(base_meta["relative_rmse"]),
                    "worker_id": worker_id,
                    "stream_sha256": hashlib.sha256(stream).hexdigest(),
                })
                variants[key] = metrics
                streams[key] = stream

    report = {
        "schema": _WORKER_SCHEMA,
        "status": "ALL_SPARSE_OUTLIER_CONFIGURATIONS_ENCODED_AND_DECODED",
        "worker_id": worker_id,
        "worker_count": int(manifest["worker_count"]),
        "model_id": manifest["model_id"],
        "revision": manifest["revision"],
        "plan_sha256": manifest["plan_sha256"],
        "global_codebook_sha256": model_meta["global_codebook_sha256"],
        "global_model_bytes": int(Path(model_path).stat().st_size),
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
        "residual_widths": list(RESIDUAL_WIDTHS),
        "scale_group_sizes": list(SCALE_GROUP_SIZES),
        "scale_percentiles": list(SCALE_PERCENTILES),
        "configuration_count": len(variants),
        "variants": variants,
        "scope": "one real sampled routed-expert W1/W2/W3 shard; percentile-clipped residual scales plus sparse FP16 outlier corrections",
    }

    output = Path(output_zip)
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output, "w", compression=ZIP_STORED) as archive:
        archive.writestr("sparse-outlier-report.json", _json_bytes(report))
        for key, payload in streams.items():
            archive.writestr(f"{key}/stream.ncso", payload)
    report["worker_artifact_bytes"] = output.stat().st_size
    return report


def aggregate_sparse_outlier_reports(
    reports: list[dict],
    expected_workers: int = 20,
    archive_sizes: dict[str, int] | None = None,
) -> dict:
    if type(expected_workers) is not int or expected_workers < 1:
        raise SparseOutlierCodecError("expected_workers must be a positive integer")
    worker_ids = [int(report.get("worker_id", -1)) for report in reports]
    if len(reports) != expected_workers or sorted(worker_ids) != list(range(expected_workers)):
        raise SparseOutlierCodecError("sparse outlier report set is missing or duplicates worker IDs")

    identities = {
        (
            report.get("model_id"), report.get("revision"), report.get("plan_sha256"),
            report.get("global_codebook_sha256"), int(report.get("global_model_bytes", -1)),
            int(report.get("worker_count", -1)),
        )
        for report in reports
    }
    if len(identities) != 1:
        raise SparseOutlierCodecError("workers do not share one checkpoint, plan and global decoder")
    model_id, revision, plan_sha, codebook_sha, model_bytes, worker_count = next(iter(identities))
    if not codebook_sha or model_bytes <= 0 or worker_count != expected_workers:
        raise SparseOutlierCodecError("global decoder identity or size is invalid")

    dimensions = {int(report.get("tile_dimension", -1)) for report in reports}
    if len(dimensions) != 1:
        raise SparseOutlierCodecError("workers do not share one tile dimension")
    tile_dimension = next(iter(dimensions))
    if tile_dimension < 1 or any(tile_dimension % group for group in SCALE_GROUP_SIZES):
        raise SparseOutlierCodecError("tile dimension must divide every configured scale group")
    keys = tuple(
        _config_key(bits, group, percentile)
        for group in SCALE_GROUP_SIZES
        for bits in RESIDUAL_WIDTHS
        for percentile in SCALE_PERCENTILES
    )
    for report in reports:
        if report.get("schema") != _WORKER_SCHEMA:
            raise SparseOutlierCodecError("unsupported sparse outlier worker schema")
        if report.get("status") != "ALL_SPARSE_OUTLIER_CONFIGURATIONS_ENCODED_AND_DECODED":
            raise SparseOutlierCodecError("incomplete sparse outlier worker status")
        if set(report.get("variants", {})) != set(keys):
            raise SparseOutlierCodecError("worker has missing or unexpected sparse configurations")
        if int(report.get("tile_dimension", -1)) != tile_dimension:
            raise SparseOutlierCodecError("worker tile dimensions are inconsistent")

    source_bytes = sum(int(report["source_mxfp4_bytes"]) for report in reports)
    decoded_bytes = sum(int(report["decoded_fp32_bytes"]) for report in reports)
    tasks = sum(int(report["sample_task_count"]) for report in reports)
    results: dict[str, dict] = {}
    for group in SCALE_GROUP_SIZES:
        for bits in RESIDUAL_WIDTHS:
            for percentile in SCALE_PERCENTILES:
                key = _config_key(bits, group, percentile)
                rows = [report["variants"][key] for report in reports]
                for row in rows:
                    if (
                        int(row.get("residual_bits", -1)) != bits
                        or int(row.get("residual_scale_group_size", -1)) != group
                        or float(row.get("residual_scale_percentile", -1)) != percentile
                        or int(row.get("tile_dimension", -1)) != tile_dimension
                    ):
                        raise SparseOutlierCodecError("variant metadata does not match its configuration")
                encoded_bytes = sum(int(row["encoded_stream_bytes"]) for row in rows)
                error_energy = sum(float(row["squared_error_sum"]) for row in rows)
                signal_energy = sum(float(row["signal_energy_sum"]) for row in rows)
                outliers = sum(int(row["outlier_count"]) for row in rows)
                tiles = sum(int(row["tile_count"]) for row in rows)
                archive_bytes = (
                    int(archive_sizes[key]) if archive_sizes is not None
                    else encoded_bytes + model_bytes
                )
                relative_rmse = math.sqrt(error_energy / max(signal_energy, 1e-30))
                results[key] = {
                    "residual_bits": bits,
                    "residual_scale_group_size": group,
                    "residual_scale_percentile": percentile,
                    "outlier_fraction_target": (100.0 - percentile) / 100.0,
                    "worker_count": expected_workers,
                    "tile_count": tiles,
                    "outlier_count": outliers,
                    "source_mxfp4_bytes": source_bytes,
                    "decoded_fp32_bytes": decoded_bytes,
                    "sparse_outlier_stream_bytes": encoded_bytes,
                    "shared_global_model_bytes_counted_once": model_bytes,
                    "encoded_plus_shared_model_bytes": archive_bytes,
                    "archive_size_is_exact_serialized_zip": archive_sizes is not None,
                    "zip_container_overhead_bytes": (
                        archive_bytes - encoded_bytes - model_bytes
                        if archive_sizes is not None else None
                    ),
                    "relative_rmse": relative_rmse,
                    "compression_ratio_vs_source_mxfp4": source_bytes / max(1, archive_bytes),
                    "compression_ratio_vs_decoded_fp32": decoded_bytes / max(1, archive_bytes),
                    "source_size_reduction_percent": 100.0 * (1.0 - archive_bytes / max(1, source_bytes)),
                    "all_workers_roundtrip_verified": True,
                }

    candidates = sorted(
        results.items(),
        key=lambda item: (item[1]["encoded_plus_shared_model_bytes"], item[1]["relative_rmse"]),
    )
    frontier = []
    for key, item in candidates:
        dominated = any(
            other["encoded_plus_shared_model_bytes"] <= item["encoded_plus_shared_model_bytes"]
            and other["relative_rmse"] <= item["relative_rmse"]
            and (
                other["encoded_plus_shared_model_bytes"] < item["encoded_plus_shared_model_bytes"]
                or other["relative_rmse"] < item["relative_rmse"]
            )
            for other_key, other in results.items() if other_key != key
        )
        if not dominated:
            frontier.append({"configuration": key, **item})

    smallest_key = min(results, key=lambda key: results[key]["encoded_plus_shared_model_bytes"])
    best_quality_key = min(results, key=lambda key: results[key]["relative_rmse"])
    return {
        "schema": _GLOBAL_SCHEMA,
        "status": "VALID_GLOBAL_SPARSE_OUTLIER_SWEEP",
        "model_id": model_id,
        "revision": revision,
        "plan_sha256": plan_sha,
        "global_codebook_sha256": codebook_sha,
        "worker_count": expected_workers,
        "worker_ids": sorted(worker_ids),
        "sample_task_count": tasks,
        "source_mxfp4_bytes": source_bytes,
        "decoded_fp32_bytes": decoded_bytes,
        "residual_widths": list(RESIDUAL_WIDTHS),
        "scale_group_sizes": list(SCALE_GROUP_SIZES),
        "scale_percentiles": list(SCALE_PERCENTILES),
        "configuration_count": len(results),
        "results": results,
        "smallest_archive_configuration": smallest_key,
        "best_quality_configuration": best_quality_key,
        "pareto_frontier": frontier,
        "shared_global_model_charged_once": True,
        "archive_size_basis": (
            "exact serialized ZIP including model, manifest, worker streams and ZIP headers"
            if archive_sizes is not None else "logical stream bytes plus shared model; ZIP overhead excluded"
        ),
        "sample_bundle_built": archive_sizes is not None,
        "full_model_archive_built": False,
        "full_model_weight_compression_proven": False,
        "ten_thousand_x_goal_proven": False,
        "scope": "20-way stratified routed-expert W1/W2/W3 samples only; percentile-clipped low-bit residuals and sparse FP16 corrections",
        "worker_reports": sorted(reports, key=lambda item: int(item["worker_id"])),
    }


def merge_sparse_outlier_artifacts(
    shards_dir: Path,
    output_json: Path,
    model_path: Path,
    archive_output: Path,
    expected_workers: int = 20,
) -> dict:
    paths = sorted(Path(shards_dir).rglob("sparse-outlier-worker-*.zip"))
    if len(paths) != expected_workers:
        raise SparseOutlierCodecError(
            f"expected {expected_workers} sparse-outlier worker archives, found {len(paths)}"
        )
    reports = []
    expected_keys = {
        _config_key(bits, group, percentile)
        for group in SCALE_GROUP_SIZES
        for bits in RESIDUAL_WIDTHS
        for percentile in SCALE_PERCENTILES
    }
    for path in paths:
        try:
            with ZipFile(path) as archive:
                report = json.loads(archive.read("sparse-outlier-report.json").decode("utf-8"))
                if report.get("schema") != _WORKER_SCHEMA:
                    raise SparseOutlierCodecError(f"unsupported worker report in {path.name}")
                if set(report.get("variants", {})) != expected_keys:
                    raise SparseOutlierCodecError(f"configuration mismatch in {path.name}")
                for key in expected_keys:
                    payload = archive.read(f"{key}/stream.ncso")
                    metrics = report["variants"][key]
                    if len(payload) != int(metrics["encoded_stream_bytes"]):
                        raise SparseOutlierCodecError(f"stream size mismatch in {path.name}:{key}")
                    if hashlib.sha256(payload).hexdigest() != metrics.get("stream_sha256"):
                        raise SparseOutlierCodecError(f"stream hash mismatch in {path.name}:{key}")
            reports.append(report)
        except (KeyError, ValueError, OSError, zlib.error) as exc:
            if isinstance(exc, SparseOutlierCodecError):
                raise
            raise SparseOutlierCodecError(f"invalid sparse outlier artifact {path.name}") from exc

    model_file = Path(model_path)
    if not model_file.is_file():
        raise SparseOutlierCodecError("shared global model file is missing")
    _, _, model_meta = load_model(model_file)
    model_bytes = model_file.read_bytes()
    expected_codebook = reports[0].get("global_codebook_sha256")
    if (
        len(model_bytes) != int(reports[0].get("global_model_bytes", -1))
        or model_meta.get("global_codebook_sha256") != expected_codebook
    ):
        raise SparseOutlierCodecError("shared global model bytes or codebook identity mismatch")

    first = reports[0]
    bundle_manifest = {
        "model_id": first["model_id"],
        "revision": first["revision"],
        "plan_sha256": first["plan_sha256"],
        "global_codebook_sha256": expected_codebook,
        "worker_count": expected_workers,
        "source_mxfp4_bytes": sum(int(item["source_mxfp4_bytes"]) for item in reports),
        "decoded_fp32_bytes": sum(int(item["decoded_fp32_bytes"]) for item in reports),
        "tile_dimension": int(first["tile_dimension"]),
    }
    keys = [
        _config_key(bits, group, percentile)
        for group in SCALE_GROUP_SIZES
        for bits in RESIDUAL_WIDTHS
        for percentile in SCALE_PERCENTILES
    ]
    archive_sizes = {
        key: len(_build_sample_bundle(paths, key, model_bytes, bundle_manifest))
        for key in keys
    }
    merged = aggregate_sparse_outlier_reports(
        reports, expected_workers, archive_sizes=archive_sizes
    )
    best_key = merged["smallest_archive_configuration"]
    best_archive = _build_sample_bundle(paths, best_key, model_bytes, bundle_manifest)
    archive_path = Path(archive_output)
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    archive_path.write_bytes(best_archive)
    merged["smallest_sample_bundle"] = {
        "configuration": best_key,
        "file_name": archive_path.name,
        "bytes": len(best_archive),
        "sha256": hashlib.sha256(best_archive).hexdigest(),
        "scope": "20 sampled workers only; not a full model archive",
    }
    output = Path(output_json)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(_json_bytes(merged))
    merged["report_json_bytes"] = output.stat().st_size
    return merged


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    worker = commands.add_parser("worker", help="encode one real-weight sample shard")
    worker.add_argument("--input-zip", type=Path, required=True)
    worker.add_argument("--model", type=Path, required=True)
    worker.add_argument("--worker-id", type=int, required=True)
    worker.add_argument("--output", type=Path, required=True)
    merge = commands.add_parser("merge", help="merge and verify 20 sparse-outlier shards")
    merge.add_argument("--shards-dir", type=Path, required=True)
    merge.add_argument("--output", type=Path, required=True)
    merge.add_argument("--model", type=Path, required=True)
    merge.add_argument("--archive-output", type=Path, required=True)
    merge.add_argument("--expected-workers", type=int, default=20)
    args = parser.parse_args()
    if args.command == "worker":
        result = encode_sparse_outlier_worker(
            args.input_zip, args.model, args.output, expected_worker_id=args.worker_id
        )
    else:
        result = merge_sparse_outlier_artifacts(
            args.shards_dir, args.output, args.model, args.archive_output,
            expected_workers=args.expected_workers
        )
    print(json.dumps(result, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
