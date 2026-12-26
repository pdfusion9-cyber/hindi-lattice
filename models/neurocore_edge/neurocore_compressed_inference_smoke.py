#!/usr/bin/env python3
"""Decode sparse-outlier compressed real-weight samples and run sampled projections.

This integration test exercises the actual NCSO compressed stream, not the exact
identity pyramid. It is sample-only and explicitly does not claim full-model
language generation or 10,000x compression.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

from canonical_sparse_outlier_codec import decode_sparse_outlier_stream

MODEL_ID = "moonshotai/Kimi-K3.1-Pro"
REVISION = "c51ef0766d2cef8b78c972f97710245f9866c939"
PLAN_SHA256 = "b29299b30ade7d4c349bf4b56cc198c9f6a132efbab57acfedd1ce8c28913f19"
SAMPLE_SCHEMA = "neurocore.kimi.decoded_weight_sample_shard.v1"
SPARSE_SCHEMA = "neurocore.sparse_outlier_worker.v1"
GLOBAL_SCHEMA = "neurocore.sparse_outlier_global.v1"
ATOM_VALUES = 32
ATOM_BYTES = ATOM_VALUES * 4


class CompressedInferenceError(ValueError):
    """Invalid sample, compressed stream, or projection result."""


def _read_json_member(archive: zipfile.ZipFile, name: str) -> dict[str, Any]:
    try:
        value = json.loads(archive.read(name).decode("utf-8"))
    except (KeyError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CompressedInferenceError(f"missing or invalid JSON member: {name}") from exc
    if not isinstance(value, dict):
        raise CompressedInferenceError(f"JSON member is not an object: {name}")
    return value


def _load_sample(path: Path) -> tuple[dict[str, Any], bytes]:
    try:
        with zipfile.ZipFile(path) as archive:
            manifest = _read_json_member(archive, "manifest.json")
            raw = archive.read("decoded_samples.f32")
    except (OSError, zipfile.BadZipFile, KeyError) as exc:
        raise CompressedInferenceError(f"invalid sample archive: {path}") from exc
    if manifest.get("schema") != SAMPLE_SCHEMA:
        raise CompressedInferenceError(f"{path}: unexpected sample schema")
    if manifest.get("status") != "REAL_MXFP4_WEIGHT_SAMPLES_DECODED":
        raise CompressedInferenceError(f"{path}: not a decoded real-weight sample")
    if manifest.get("model_id") != MODEL_ID or manifest.get("revision") != REVISION:
        raise CompressedInferenceError(f"{path}: checkpoint identity mismatch")
    if manifest.get("plan_sha256") != PLAN_SHA256:
        raise CompressedInferenceError(f"{path}: sampling plan hash mismatch")
    if int(manifest.get("worker_count", -1)) != 20:
        raise CompressedInferenceError(f"{path}: expected a 20-worker sample")
    if int(manifest.get("decoded_fp32_bytes", -1)) != len(raw) or len(raw) % ATOM_BYTES:
        raise CompressedInferenceError(f"{path}: decoded FP32 byte count mismatch")
    if manifest.get("safety", {}).get("source_checkpoint_modified") is not False:
        raise CompressedInferenceError(f"{path}: source checkpoint safety flag is invalid")

    cursor = 0
    records = manifest.get("records")
    if not isinstance(records, list) or len(records) != int(manifest.get("task_count", -1)):
        raise CompressedInferenceError(f"{path}: sample record count mismatch")
    for record in sorted(records, key=lambda item: int(item["decoded_offset"])):
        offset = int(record["decoded_offset"])
        size = int(record["decoded_bytes"])
        if offset != cursor or size <= 0 or size % ATOM_BYTES:
            raise CompressedInferenceError(f"{path}: sample records are not contiguous 32-value tiles")
        segment = raw[offset:offset + size]
        if len(segment) != size or hashlib.sha256(segment).hexdigest() != record.get("decoded_sha256"):
            raise CompressedInferenceError(f"{path}: source sample hash mismatch for {record.get('task_id')}")
        rows = int(record["rows"])
        values = int(record["values"])
        if rows <= 0 or values <= 0 or values * 4 != size or values % rows:
            raise CompressedInferenceError(f"{path}: invalid matrix dimensions for {record.get('task_id')}")
        cursor += size
    if cursor != len(raw):
        raise CompressedInferenceError(f"{path}: records do not cover decoded sample bytes")
    return manifest, raw


def _load_sparse_stream(path: Path, config: str) -> tuple[dict[str, Any], bytes]:
    try:
        with zipfile.ZipFile(path) as archive:
            report = _read_json_member(archive, "sparse-outlier-report.json")
            stream = archive.read(f"{config}/stream.ncso")
    except (OSError, zipfile.BadZipFile, KeyError) as exc:
        raise CompressedInferenceError(f"{path}: missing sparse stream for {config}") from exc
    if report.get("schema") != SPARSE_SCHEMA:
        raise CompressedInferenceError(f"{path}: unexpected sparse worker schema")
    if report.get("status") != "ALL_SPARSE_OUTLIER_CONFIGURATIONS_ENCODED_AND_DECODED":
        raise CompressedInferenceError(f"{path}: worker did not complete all codec configurations")
    if report.get("model_id") != MODEL_ID or report.get("revision") != REVISION:
        raise CompressedInferenceError(f"{path}: sparse checkpoint identity mismatch")
    if report.get("plan_sha256") != PLAN_SHA256:
        raise CompressedInferenceError(f"{path}: sparse plan hash mismatch")
    if report.get("worker_count") != 20:
        raise CompressedInferenceError(f"{path}: sparse worker count mismatch")
    variant = report.get("variants", {}).get(config)
    if not isinstance(variant, dict):
        raise CompressedInferenceError(f"{path}: configuration {config} is absent")
    if len(stream) != int(variant.get("encoded_stream_bytes", -1)):
        raise CompressedInferenceError(f"{path}: encoded stream length mismatch")
    if hashlib.sha256(stream).hexdigest() != variant.get("stream_sha256"):
        raise CompressedInferenceError(f"{path}: encoded stream SHA-256 mismatch")
    return report, stream


def _load_global_report(path: Path) -> dict[str, Any]:
    path = Path(path)
    try:
        if path.is_file() and path.suffix.lower() != ".zip":
            report = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(report, dict):
                raise CompressedInferenceError("global sparse sweep report JSON is not an object")
        else:
            with zipfile.ZipFile(path) as archive:
                candidates = [name for name in archive.namelist() if name.endswith("neurocore-global-sparse-outlier-sweep.json")]
                if len(candidates) != 1:
                    raise CompressedInferenceError("global sparse report ZIP must contain exactly one sweep JSON")
                report = _read_json_member(archive, candidates[0])
    except CompressedInferenceError:
        raise
    except (OSError, zipfile.BadZipFile, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CompressedInferenceError("invalid global sparse sweep report JSON/ZIP") from exc
    if report.get("schema") != GLOBAL_SCHEMA or report.get("status") != "VALID_GLOBAL_SPARSE_OUTLIER_SWEEP":
        raise CompressedInferenceError("global sparse sweep report is not valid")
    if report.get("model_id") != MODEL_ID or report.get("revision") != REVISION:
        raise CompressedInferenceError("global sparse report checkpoint identity mismatch")
    if report.get("plan_sha256") != PLAN_SHA256 or report.get("worker_count") != 20:
        raise CompressedInferenceError("global sparse report plan/worker count mismatch")
    return report


def _projection_metrics(source: np.ndarray, restored: np.ndarray, manifest: dict[str, Any], worker_id: int) -> tuple[float, float, int]:
    """Return projection squared error, reference energy, and estimated MAC operations."""
    projection_error = 0.0
    projection_energy = 0.0
    operations = 0
    restored_flat = restored.reshape(-1)
    for record in sorted(manifest["records"], key=lambda item: int(item["decoded_offset"])):
        offset = int(record["decoded_offset"])
        size = int(record["decoded_bytes"])
        rows = int(record["rows"])
        values = int(record["values"])
        row_width = values // rows
        start = offset // 4
        end = start + values
        source_matrix = np.frombuffer(source[offset:offset + size], dtype="<f4").reshape(rows, row_width)
        restored_matrix = restored_flat[start:end].reshape(rows, row_width)
        activation = np.sin(
            np.arange(row_width, dtype=np.float32) * np.float32(0.013)
            + np.float32(worker_id * 0.17)
        )
        reference_output = source_matrix @ activation
        compressed_output = restored_matrix @ activation
        if not np.isfinite(compressed_output).all():
            raise CompressedInferenceError(f"{record['task_id']}: compressed projection is non-finite")
        delta = reference_output.astype(np.float64) - compressed_output.astype(np.float64)
        reference = reference_output.astype(np.float64)
        projection_error += float(np.sum(delta * delta))
        projection_energy += float(np.sum(reference * reference))
        operations += 2 * rows * row_width
    return projection_error, projection_energy, operations


def run_smoke(sample_dir: Path, sparse_dir: Path, sweep_report_zip: Path,
              output_path: Path, configs: list[str]) -> dict[str, Any]:
    sample_paths = sorted(Path(sample_dir).rglob("sample-worker-*.zip"))
    sparse_paths = sorted(Path(sparse_dir).rglob("sparse-outlier-worker-*.zip"))
    if len(sample_paths) != 20 or len(sparse_paths) != 20:
        raise CompressedInferenceError(
            f"expected 20 sample and 20 sparse worker ZIPs; found {len(sample_paths)}/{len(sparse_paths)}"
        )
    if len(set(configs)) != len(configs) or not configs:
        raise CompressedInferenceError("codec configuration list must be non-empty and unique")

    sweep = _load_global_report(sweep_report_zip)
    samples: dict[int, tuple[dict[str, Any], bytes]] = {}
    for path in sample_paths:
        manifest, raw = _load_sample(path)
        worker_id = int(manifest.get("worker_id", -1))
        if worker_id in samples or not 0 <= worker_id < 20:
            raise CompressedInferenceError(f"duplicate or invalid sample worker ID: {worker_id}")
        samples[worker_id] = (manifest, raw)
    if sorted(samples) != list(range(20)):
        raise CompressedInferenceError("sample worker IDs are incomplete")

    sparse_by_worker: dict[int, tuple[dict[str, Any], Path]] = {}
    for path in sparse_paths:
        try:
            with zipfile.ZipFile(path) as archive:
                report = _read_json_member(archive, "sparse-outlier-report.json")
        except (OSError, zipfile.BadZipFile) as exc:
            raise CompressedInferenceError(f"invalid sparse worker archive: {path}") from exc
        worker_id = int(report.get("worker_id", -1))
        if worker_id in sparse_by_worker or not 0 <= worker_id < 20:
            raise CompressedInferenceError(f"duplicate or invalid sparse worker ID: {worker_id}")
        sparse_by_worker[worker_id] = (report, path)
    if sorted(sparse_by_worker) != list(range(20)):
        raise CompressedInferenceError("sparse worker IDs are incomplete")

    start_all = time.perf_counter()
    config_results: dict[str, Any] = {}
    for config in configs:
        global_variant = sweep.get("results", {}).get(config)
        if not isinstance(global_variant, dict):
            raise CompressedInferenceError(f"global sweep does not contain {config}")
        if not global_variant.get("all_workers_roundtrip_verified"):
            raise CompressedInferenceError(f"global sweep did not verify codec round-trip for {config}")
        if not global_variant.get("archive_size_is_exact_serialized_zip"):
            raise CompressedInferenceError(f"global sweep archive size is not an exact ZIP size for {config}")

        total_values = 0
        total_source_bytes = 0
        total_encoded_bytes = 0
        weight_error = 0.0
        weight_energy = 0.0
        projection_error = 0.0
        projection_energy = 0.0
        projection_ops = 0
        worker_results = []
        codebook_hashes: set[str] = set()

        for worker_id in range(20):
            sample_manifest, source_raw = samples[worker_id]
            sparse_path = sparse_by_worker[worker_id][1]
            sparse_report, stream = _load_sparse_stream(sparse_path, config)
            if sparse_report.get("worker_id") != worker_id:
                raise CompressedInferenceError(f"worker {worker_id}: sparse worker ID mismatch")
            if sparse_report.get("sample_task_count") != sample_manifest.get("task_count"):
                raise CompressedInferenceError(f"worker {worker_id}: sample task count mismatch")
            if sparse_report.get("decoded_fp32_bytes") != len(source_raw):
                raise CompressedInferenceError(f"worker {worker_id}: decoded byte count mismatch")
            if sparse_report.get("source_mxfp4_bytes") != sample_manifest.get("source_bytes_fetched"):
                raise CompressedInferenceError(f"worker {worker_id}: source MXFP4 byte count mismatch")
            if sparse_report.get("plan_sha256") != sample_manifest.get("plan_sha256"):
                raise CompressedInferenceError(f"worker {worker_id}: sample/sparse plan mismatch")
            codebook_hashes.add(str(sparse_report.get("global_codebook_sha256")))

            restored_tiles = decode_sparse_outlier_stream(stream)
            source_tiles = np.frombuffer(source_raw, dtype="<f4").reshape(-1, ATOM_VALUES)
            if restored_tiles.shape != source_tiles.shape or not np.isfinite(restored_tiles).all():
                raise CompressedInferenceError(f"worker {worker_id}: compressed decoder shape/finite check failed")

            delta = source_tiles.astype(np.float64) - restored_tiles.astype(np.float64)
            worker_error = float(np.sum(delta * delta))
            worker_energy = float(np.sum(source_tiles.astype(np.float64) ** 2))
            calculated_rmse = math.sqrt(worker_error / max(worker_energy, 1e-30))
            variant = sparse_report["variants"][config]
            if not math.isclose(calculated_rmse, float(variant["relative_rmse"]), rel_tol=1e-8, abs_tol=1e-10):
                raise CompressedInferenceError(f"worker {worker_id}: decoded weight RMSE differs from encoder report")

            p_error, p_energy, p_ops = _projection_metrics(
                source_raw, restored_tiles, sample_manifest, worker_id
            )
            weight_error += worker_error
            weight_energy += worker_energy
            projection_error += p_error
            projection_energy += p_energy
            projection_ops += p_ops
            total_values += int(source_tiles.size)
            total_source_bytes += len(source_raw)
            total_encoded_bytes += len(stream)
            worker_results.append({
                "worker_id": worker_id,
                "tile_count": int(len(restored_tiles)),
                "task_count": int(sample_manifest["task_count"]),
                "relative_weight_rmse": calculated_rmse,
                "projection_relative_rmse": math.sqrt(p_error / max(p_energy, 1e-30)),
                "status": "PASS_DECODE_AND_PROJECT",
            })

        if len(codebook_hashes) != 1 or "" in codebook_hashes:
            raise CompressedInferenceError(f"{config}: workers do not share one global codebook")
        overall_weight_rmse = math.sqrt(weight_error / max(weight_energy, 1e-30))
        overall_projection_rmse = math.sqrt(projection_error / max(projection_energy, 1e-30))
        reported_bundle_bytes = int(global_variant["encoded_plus_shared_model_bytes"])
        source_mxfp4_bytes = int(global_variant["source_mxfp4_bytes"])
        config_results[config] = {
            "status": "PASS_COMPRESSED_SAMPLE_STREAM_DECODE_AND_PROJECTION",
            "workers_expected": 20,
            "workers_verified": len(worker_results),
            "sampled_tensor_count": sum(item["task_count"] for item in worker_results),
            "sampled_values_decoded": total_values,
            "source_mxfp4_bytes": source_mxfp4_bytes,
            "decoded_source_bytes": total_source_bytes,
            "encoded_worker_stream_bytes": total_encoded_bytes,
            "exact_sample_bundle_bytes_including_shared_model_and_zip": reported_bundle_bytes,
            "compression_ratio_vs_source_mxfp4": float(global_variant["compression_ratio_vs_source_mxfp4"]),
            "source_size_reduction_percent": float(global_variant["source_size_reduction_percent"]),
            "relative_weight_rmse": overall_weight_rmse,
            "relative_projection_rmse": overall_projection_rmse,
            "projection_operations_estimate": projection_ops,
            "global_codebook_sha256": next(iter(codebook_hashes)),
            "quality_threshold_5pct_weight_rmse_pass": overall_weight_rmse <= 0.05,
            "all_workers_verified": True,
            "worker_reports": worker_results,
        }

    elapsed = max(time.perf_counter() - start_all, 1e-9)
    report = {
        "schema": "neurocore.compressed_sampled_weight_inference_smoke.v1",
        "status": "PASS_COMPRESSED_SAMPLE_STREAM_DECODE_AND_PROJECTION",
        "model_id": MODEL_ID,
        "revision": REVISION,
        "plan_sha256": PLAN_SHA256,
        "codec_configurations_tested": configs,
        "configuration_results": config_results,
        "elapsed_seconds": round(elapsed, 4),
        "training_performed": False,
        "full_model_weights_loaded": False,
        "full_autoregressive_language_generation": False,
        "full_model_archive_built": False,
        "full_model_weight_compression_proven": False,
        "ten_thousand_x_goal_proven": False,
        "scope": (
            "20-way stratified routed-expert W1/W2/W3 sample only. Actual sparse-outlier NCSO streams "
            "are decoded and passed through sampled matrix-vector projections; no full transformer inference."
        ),
    }
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-dir", type=Path, required=True)
    parser.add_argument("--sparse-dir", type=Path, required=True)
    parser.add_argument("--sweep-report-zip", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--configs", default="rb2_g32_p100,rb3_g8_p60")
    args = parser.parse_args()
    configs = [value.strip() for value in args.configs.split(",") if value.strip()]
    report = run_smoke(args.sample_dir, args.sparse_dir, args.sweep_report_zip, args.output, configs)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
