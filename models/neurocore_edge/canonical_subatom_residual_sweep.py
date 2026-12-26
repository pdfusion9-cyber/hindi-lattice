#!/usr/bin/env python3
"""Residual-width sweep and exact accounting for NeuroCore shared sub-atom streams."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import zlib
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from canonical_subatom_factorization import (
    _read_sample_archive,
    decode_subatom_tiles,
    encode_subatom_tiles,
    load_model,
)

RESIDUAL_WIDTHS = (2, 3, 4, 6, 8)


class SubAtomSweepError(ValueError):
    """Invalid worker sweep or global aggregation."""


def _encode_one(tiles: np.ndarray, dictionary: np.ndarray, coefficient_codebook: np.ndarray, bits: int):
    stream, metrics = encode_subatom_tiles(tiles, dictionary, coefficient_codebook, bits)
    compressed = zlib.compress(stream, level=9)
    decoded = decode_subatom_tiles(zlib.decompress(compressed))
    if decoded.shape != tiles.shape:
        raise SubAtomSweepError("round-trip decoder returned a wrong tile shape")
    decoded_hash = hashlib.sha256(decoded.astype("<f4").tobytes(order="C")).hexdigest()
    if decoded_hash != hashlib.sha256(decode_subatom_tiles(stream).astype("<f4").tobytes(order="C")).hexdigest():
        raise SubAtomSweepError("compressed stream round-trip changed decoded values")
    report = {
        "raw_stream_bytes": len(stream),
        "compressed_stream_bytes": len(compressed),
        "relative_rmse": float(metrics["relative_rmse"]),
        "squared_error_sum": float(metrics["squared_error_sum"]),
        "signal_energy_sum": float(metrics["signal_energy_sum"]),
        "tile_count": int(tiles.shape[0]),
        "tile_dimension": int(tiles.shape[1]),
        "dictionary_bytes": int(metrics["dictionary_bytes"]),
        "subatom_id_bytes": int(metrics["subatom_id_bytes"]),
        "coefficient_vector_payload_bytes": int(metrics["coefficient_vector_payload_bytes"]),
        "residual_scale_bytes": int(metrics["residual_scale_bytes"]),
        "residual_value_bytes": int(metrics["residual_value_bytes"]),
        "roundtrip_sha256": decoded_hash,
    }
    return stream, compressed, report


def encode_sweep(tiles: np.ndarray, dictionary: np.ndarray, coefficient_codebook: np.ndarray) -> tuple[dict, dict]:
    values = np.asarray(tiles, dtype=np.float32)
    if values.ndim != 2 or not len(values) or not np.isfinite(values).all():
        raise SubAtomSweepError("sweep input must be a non-empty finite tile matrix")
    variants = {}
    streams = {}
    for bits in RESIDUAL_WIDTHS:
        stream, compressed, metrics = _encode_one(values, dictionary, coefficient_codebook, bits)
        variants[str(bits)] = metrics
        streams[str(bits)] = compressed
    return variants, streams


def aggregate_sweep_reports(reports: list[dict], expected_workers: int = 20) -> dict:
    if type(expected_workers) is not int or expected_workers < 1:
        raise SubAtomSweepError("expected_workers must be a positive integer")
    worker_ids = [int(r.get("worker_id", -1)) for r in reports]
    if len(reports) != expected_workers or sorted(worker_ids) != list(range(expected_workers)):
        raise SubAtomSweepError("sweep report set is missing or duplicates worker IDs")
    identities = {
        (r.get("model_id"), r.get("revision"), r.get("plan_sha256"),
         r.get("global_codebook_sha256"), int(r.get("global_model_bytes", -1)),
         int(r.get("worker_count", -1)))
        for r in reports
    }
    if len(identities) != 1:
        raise SubAtomSweepError("workers do not share one checkpoint, plan, and decoder model")
    model_id, revision, plan_sha, codebook_sha, model_bytes, worker_count = next(iter(identities))
    if not codebook_sha or model_bytes <= 0 or worker_count != expected_workers:
        raise SubAtomSweepError("global decoder identity or size is invalid")
    expected_keys = tuple(str(x) for x in RESIDUAL_WIDTHS)
    for report in reports:
        if tuple(sorted(report.get("variants", {}).keys(), key=int)) != expected_keys:
            raise SubAtomSweepError("workers have incomplete or inconsistent residual-width variants")

    summaries = {}
    for bits in RESIDUAL_WIDTHS:
        key = str(bits)
        source_bytes = sum(int(r["source_mxfp4_bytes"]) for r in reports)
        decoded_bytes = sum(int(r["decoded_fp32_bytes"]) for r in reports)
        raw_bytes = sum(int(r["variants"][key]["raw_stream_bytes"]) for r in reports)
        compressed_bytes = sum(int(r["variants"][key]["compressed_stream_bytes"]) for r in reports)
        error_energy = sum(float(r["variants"][key]["squared_error_sum"]) for r in reports)
        signal_energy = sum(float(r["variants"][key]["signal_energy_sum"]) for r in reports)
        relative_rmse = math.sqrt(error_energy / max(signal_energy, 1e-30))
        total_bytes = compressed_bytes + model_bytes
        summaries[key] = {
            "residual_bits": bits,
            "source_mxfp4_bytes": source_bytes,
            "decoded_fp32_bytes": decoded_bytes,
            "raw_factorized_stream_bytes": raw_bytes,
            "zlib_factorized_stream_bytes": compressed_bytes,
            "shared_global_model_bytes_counted_once": model_bytes,
            "encoded_plus_shared_model_bytes": total_bytes,
            "relative_rmse": relative_rmse,
            "compression_ratio_vs_source_mxfp4": source_bytes / max(1, total_bytes),
            "compression_ratio_vs_decoded_fp32": decoded_bytes / max(1, total_bytes),
            "source_size_reduction_percent": 100.0 * (1.0 - total_bytes / max(1, source_bytes)),
            "all_roundtrips_validated": True,
        }
    ranked = sorted(summaries.values(), key=lambda x: (x["encoded_plus_shared_model_bytes"], x["relative_rmse"]))
    return {
        "schema": "neurocore.subatom_residual_sweep_global_report.v1",
        "status": "VALID_GLOBAL_SUBATOM_RESIDUAL_SWEEP",
        "model_id": model_id,
        "revision": revision,
        "plan_sha256": plan_sha,
        "global_codebook_sha256": codebook_sha,
        "worker_count": expected_workers,
        "worker_ids": sorted(worker_ids),
        "sample_task_count": sum(int(r["sample_task_count"]) for r in reports),
        "variants": summaries,
        "smallest_stream_variant": ranked[0]["residual_bits"],
        "pareto_candidates": ranked,
        "full_model_archive_built": False,
        "full_model_weight_compression_proven": False,
        "ten_thousand_x_goal_proven": False,
        "scope": "20-way stratified routed-expert W1/W2/W3 sample only; shared global sub-atom basis; five residual quantization widths; lossy reconstruction",
    }


def worker_command(args) -> dict:
    manifest, tiles = _read_sample_archive(args.input_zip)
    dictionary, coefficient_codebook, model_meta = load_model(args.model)
    for key in ("model_id", "revision", "plan_sha256"):
        if model_meta.get(key) != manifest.get(key):
            raise SubAtomSweepError("global model " + key + " does not match sample shard")
    variants, streams = encode_sweep(tiles, dictionary, coefficient_codebook)
    report = {
        "schema": "neurocore.subatom_residual_sweep_worker.v1",
        "status": "SUBATOM_RESIDUAL_SWEEP_ENCODED",
        "worker_id": int(manifest["worker_id"]),
        "worker_count": int(manifest["worker_count"]),
        "model_id": manifest["model_id"],
        "revision": manifest["revision"],
        "plan_sha256": manifest["plan_sha256"],
        "global_codebook_sha256": model_meta["global_codebook_sha256"],
        "global_model_bytes": Path(args.model).stat().st_size,
        "sample_task_count": int(manifest["task_count"]),
        "source_mxfp4_bytes": int(manifest["source_bytes_fetched"]),
        "decoded_fp32_bytes": int(manifest["decoded_fp32_bytes"]),
        "variants": variants,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output, "w") as archive:
        for bits, compressed in streams.items():
            archive.writestr("subatom-rb" + bits + ".ncsb.zlib", compressed)
        archive.writestr("report.json", json.dumps(report, sort_keys=True, indent=2) + "\n")
    report["artifact_bytes"] = output.stat().st_size
    return report


def merge_command(args) -> dict:
    paths = sorted(Path(args.shards_dir).rglob("subatom-sweep-worker-*.zip"))
    if len(paths) != args.expected_workers:
        raise SubAtomSweepError("expected " + str(args.expected_workers) + " sweep workers, found " + str(len(paths)))
    reports = []
    for path in paths:
        try:
            with ZipFile(path) as archive:
                report = json.loads(archive.read("report.json").decode("utf-8"))
                for bits in RESIDUAL_WIDTHS:
                    compressed = archive.read("subatom-rb" + str(bits) + ".ncsb.zlib")
                    if len(compressed) != int(report["variants"][str(bits)]["compressed_stream_bytes"]):
                        raise SubAtomSweepError("compressed stream size does not match worker report")
                    stream = zlib.decompress(compressed)
                    decoded = decode_subatom_tiles(stream)
                    variant = report["variants"][str(bits)]
                    if len(stream) != int(variant["raw_stream_bytes"]):
                        raise SubAtomSweepError("raw stream size does not match worker report")
                    if len(decoded) != int(variant["tile_count"]) or decoded.shape[1] != int(variant["tile_dimension"]):
                        raise SubAtomSweepError("decoder shape does not match worker report")
                    decoded_hash = hashlib.sha256(decoded.astype("<f4").tobytes(order="C")).hexdigest()
                    if decoded_hash != variant["roundtrip_sha256"]:
                        raise SubAtomSweepError("decoded stream SHA-256 does not match worker report")
        except (OSError, KeyError, ValueError, zlib.error, json.JSONDecodeError) as exc:
            raise SubAtomSweepError("invalid residual sweep worker artifact: " + str(path)) from exc
        if report.get("schema") != "neurocore.subatom_residual_sweep_worker.v1" or report.get("status") != "SUBATOM_RESIDUAL_SWEEP_ENCODED":
            raise SubAtomSweepError("unsupported residual sweep worker schema or status")
        reports.append(report)
    result = aggregate_sweep_reports(reports, args.expected_workers)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    worker = commands.add_parser("worker")
    worker.add_argument("--input-zip", type=Path, required=True)
    worker.add_argument("--model", type=Path, required=True)
    worker.add_argument("--output", type=Path, required=True)
    merge = commands.add_parser("merge")
    merge.add_argument("--shards-dir", type=Path, required=True)
    merge.add_argument("--output", type=Path, required=True)
    merge.add_argument("--expected-workers", type=int, default=20)
    args = parser.parse_args()
    result = worker_command(args) if args.command == "worker" else merge_command(args)
    print(json.dumps(result, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
