#!/usr/bin/env python3
"""Benchmark grouped residual scales for NeuroCore's shared sub-atom codec.

Runs all 15 combinations of residual widths (2/3/4/6/8 bits) and scale groups
(32/16/8 values) on each real sample shard. Every stream is independently
round-trip decoded, SHA-256 checked, and aggregated across the complete worker
set. This is a lossy sampled-weight experiment, not a full-model codec claim.
"""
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
    SubAtomCodecError,
    _read_sample_archive,
    decode_subatom_tiles,
    encode_subatom_tiles,
    load_model,
)

RESIDUAL_WIDTHS = (2, 3, 4, 6, 8)
SCALE_GROUP_SIZES = (32, 16, 8)
_WORKER_SCHEMA = "neurocore.subatom_group_sweep_worker.v1"
_GLOBAL_SCHEMA = "neurocore.subatom_group_sweep_global.v1"


class SubAtomGroupSweepError(ValueError):
    """Invalid grouped-scale residual sweep or merged report."""


def _config_key(bits: int, group_size: int) -> str:
    return f"rb{bits}_g{group_size}"


def _json_bytes(value: dict) -> bytes:
    return (json.dumps(value, sort_keys=True, indent=2) + "\n").encode("utf-8")


def encode_group_sweep_worker(
    input_zip: Path,
    model_path: Path,
    output_zip: Path,
    expected_worker_id: int | None = None,
) -> dict:
    """Encode one sample shard using every bit-width / group-size pair."""
    manifest, tiles = _read_sample_archive(Path(input_zip))
    dictionary, coefficient_codebook, model_meta = load_model(Path(model_path))
    for key in ("model_id", "revision", "plan_sha256"):
        if model_meta.get(key) != manifest.get(key):
            raise SubAtomGroupSweepError(f"global model {key} does not match sample shard")
    worker_id = int(manifest["worker_id"])
    if expected_worker_id is not None and worker_id != expected_worker_id:
        raise SubAtomGroupSweepError("sample shard worker ID does not match requested worker")
    if int(manifest.get("worker_count", -1)) < 1:
        raise SubAtomGroupSweepError("sample shard has an invalid worker count")
    if tiles.shape[1] % max(SCALE_GROUP_SIZES):
        raise SubAtomGroupSweepError("tile width must divide every configured residual scale group")

    variants: dict[str, dict] = {}
    streams: dict[str, bytes] = {}
    for group_size in SCALE_GROUP_SIZES:
        for bits in RESIDUAL_WIDTHS:
            key = _config_key(bits, group_size)
            stream, metrics = encode_subatom_tiles(
                tiles,
                dictionary,
                coefficient_codebook,
                residual_bits=bits,
                residual_scale_group_size=group_size,
            )
            restored = decode_subatom_tiles(stream)
            if restored.shape != tiles.shape or not np.isfinite(restored).all():
                raise SubAtomGroupSweepError(f"{key} round-trip failed shape / finite checks")
            compressed = zlib.compress(stream, level=9)
            decoded_hash = hashlib.sha256(restored.astype("<f4").tobytes(order="C")).hexdigest()
            stream_hash = hashlib.sha256(stream).hexdigest()
            compressed_hash = hashlib.sha256(compressed).hexdigest()
            variants[key] = {
                "residual_bits": bits,
                "residual_scale_group_size": group_size,
                "residual_scale_groups_per_tile": tiles.shape[1] // group_size,
                "tile_count": int(len(tiles)),
                "tile_dimension": int(tiles.shape[1]),
                "raw_stream_bytes": len(stream),
                "compressed_stream_bytes": len(compressed),
                "raw_stream_sha256": stream_hash,
                "compressed_stream_sha256": compressed_hash,
                "decoded_sha256": decoded_hash,
                "squared_error_sum": float(metrics["squared_error_sum"]),
                "signal_energy_sum": float(metrics["signal_energy_sum"]),
                "relative_rmse": float(metrics["relative_rmse"]),
                "dictionary_bytes": int(metrics["dictionary_bytes"]),
                "subatom_id_bytes": int(metrics["subatom_id_bytes"]),
                "coefficient_vector_payload_bytes": int(metrics["coefficient_vector_payload_bytes"]),
                "residual_scale_bytes": int(metrics["residual_scale_bytes"]),
                "residual_value_bytes": int(metrics["residual_value_bytes"]),
                "header_bytes": int(metrics["header_bytes"]),
                "stream_version": 2 if group_size < tiles.shape[1] else 1,
            }
            streams[key] = compressed

    report = {
        "schema": _WORKER_SCHEMA,
        "status": "ALL_GROUPED_SCALE_CONFIGURATIONS_ENCODED_AND_DECODED",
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
        "residual_widths": list(RESIDUAL_WIDTHS),
        "scale_group_sizes": list(SCALE_GROUP_SIZES),
        "configuration_count": len(variants),
        "variants": variants,
        "scope": "one real sampled routed-expert W1/W2/W3 shard; same global codebook and input tiles across 15 lossy codec configurations",
    }

    output = Path(output_zip)
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output, "w") as archive:
        archive.writestr("group-sweep-report.json", _json_bytes(report))
        for key, compressed in streams.items():
            archive.writestr(f"{key}/stream.ncsb.zlib", compressed)
            archive.writestr(f"{key}/report.json", _json_bytes(variants[key]))
    report["worker_artifact_bytes"] = output.stat().st_size
    return report


def aggregate_group_sweep_reports(reports: list[dict], expected_workers: int = 20) -> dict:
    if type(expected_workers) is not int or expected_workers < 1:
        raise SubAtomGroupSweepError("expected_workers must be a positive integer")
    worker_ids = [int(r.get("worker_id", -1)) for r in reports]
    if len(reports) != expected_workers or sorted(worker_ids) != list(range(expected_workers)):
        raise SubAtomGroupSweepError("group sweep report set is missing or duplicates worker IDs")

    identities = {
        (
            r.get("model_id"),
            r.get("revision"),
            r.get("plan_sha256"),
            r.get("global_codebook_sha256"),
            int(r.get("global_model_bytes", -1)),
            int(r.get("worker_count", -1)),
        )
        for r in reports
    }
    if len(identities) != 1:
        raise SubAtomGroupSweepError("workers do not share one checkpoint, plan, and global decoder")
    model_id, revision, plan_sha, codebook_sha, model_bytes, worker_count = next(iter(identities))
    if not codebook_sha or model_bytes <= 0 or worker_count != expected_workers:
        raise SubAtomGroupSweepError("global decoder identity or size is invalid")

    tile_dimensions = {int(report.get("tile_dimension", -1)) for report in reports}
    if len(tile_dimensions) != 1:
        raise SubAtomGroupSweepError("workers do not share one tile dimension")
    tile_dimension = next(iter(tile_dimensions))
    if tile_dimension < 1 or any(tile_dimension % group for group in SCALE_GROUP_SIZES):
        raise SubAtomGroupSweepError("tile dimension must divide every configured residual scale group")

    keys = tuple(_config_key(bits, group) for group in SCALE_GROUP_SIZES for bits in RESIDUAL_WIDTHS)
    for report in reports:
        if report.get("schema") != _WORKER_SCHEMA:
            raise SubAtomGroupSweepError("unsupported group sweep worker schema")
        if report.get("status") != "ALL_GROUPED_SCALE_CONFIGURATIONS_ENCODED_AND_DECODED":
            raise SubAtomGroupSweepError("incomplete group sweep worker status")
        if set(report.get("variants", {})) != set(keys):
            raise SubAtomGroupSweepError("worker has missing or unexpected bit/group configurations")
        if int(report.get("tile_dimension", -1)) != tile_dimension:
            raise SubAtomGroupSweepError("worker tile dimension is inconsistent")
        for group in SCALE_GROUP_SIZES:
            for bits in RESIDUAL_WIDTHS:
                variant = report["variants"][_config_key(bits, group)]
                if (
                    int(variant.get("residual_bits", -1)) != bits
                    or int(variant.get("residual_scale_group_size", -1)) != group
                    or int(variant.get("tile_dimension", -1)) != tile_dimension
                    or int(variant.get("residual_scale_groups_per_tile", -1)) != tile_dimension // group
                    or int(variant.get("tile_count", -1)) <= 0
                ):
                    raise SubAtomGroupSweepError("worker variant metadata does not match its configuration")

    source_bytes = sum(int(r["source_mxfp4_bytes"]) for r in reports)
    decoded_bytes = sum(int(r["decoded_fp32_bytes"]) for r in reports)
    total_tasks = sum(int(r["sample_task_count"]) for r in reports)
    results: dict[str, dict] = {}
    for group in SCALE_GROUP_SIZES:
        for bits in RESIDUAL_WIDTHS:
            key = _config_key(bits, group)
            raw_bytes = sum(int(r["variants"][key]["raw_stream_bytes"]) for r in reports)
            compressed_bytes = sum(int(r["variants"][key]["compressed_stream_bytes"]) for r in reports)
            error_energy = sum(float(r["variants"][key]["squared_error_sum"]) for r in reports)
            signal_energy = sum(float(r["variants"][key]["signal_energy_sum"]) for r in reports)
            tiles = sum(int(r["variants"][key]["tile_count"]) for r in reports)
            scales_bytes = sum(int(r["variants"][key]["residual_scale_bytes"]) for r in reports)
            scale_count = sum(int(r["variants"][key]["residual_scale_groups_per_tile"]) *
                              int(r["variants"][key]["tile_count"]) for r in reports)
            relative_rmse = math.sqrt(error_energy / max(signal_energy, 1e-30))
            # Shared model is charged once, never once per worker.
            archive_bytes = compressed_bytes + model_bytes
            results[key] = {
                "residual_bits": bits,
                "residual_scale_group_size": group,
                "tile_dimension": tile_dimension,
                "residual_scale_groups_per_tile": tile_dimension // group,
                "worker_count": expected_workers,
                "tile_count": tiles,
                "source_mxfp4_bytes": source_bytes,
                "decoded_fp32_bytes": decoded_bytes,
                "raw_factorized_stream_bytes": raw_bytes,
                "zlib_factorized_stream_bytes": compressed_bytes,
                "residual_scale_bytes": scales_bytes,
                "residual_scale_count": scale_count,
                "shared_global_model_bytes_counted_once": model_bytes,
                "encoded_plus_shared_model_bytes": archive_bytes,
                "relative_rmse": relative_rmse,
                "compression_ratio_vs_source_mxfp4": source_bytes / max(1, archive_bytes),
                "compression_ratio_vs_decoded_fp32": decoded_bytes / max(1, archive_bytes),
                "source_size_reduction_percent": 100.0 * (1.0 - archive_bytes / max(1, source_bytes)),
                "all_workers_roundtrip_verified": True,
            }

    # Pareto candidates minimize total bytes and reconstruction error.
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

    smallest_key = min(results, key=lambda k: results[k]["encoded_plus_shared_model_bytes"])
    best_quality_key = min(results, key=lambda k: results[k]["relative_rmse"])
    return {
        "schema": _GLOBAL_SCHEMA,
        "status": "VALID_GLOBAL_15_CONFIGURATION_GROUPED_SCALE_SWEEP",
        "model_id": model_id,
        "revision": revision,
        "plan_sha256": plan_sha,
        "global_codebook_sha256": codebook_sha,
        "worker_count": expected_workers,
        "worker_ids": sorted(worker_ids),
        "sample_task_count": total_tasks,
        "source_mxfp4_bytes": source_bytes,
        "decoded_fp32_bytes": decoded_bytes,
        "residual_widths": list(RESIDUAL_WIDTHS),
        "scale_group_sizes": list(SCALE_GROUP_SIZES),
        "configuration_count": len(results),
        "results": results,
        "smallest_archive_configuration": smallest_key,
        "best_quality_configuration": best_quality_key,
        "pareto_frontier": frontier,
        "shared_global_model_charged_once": True,
        "full_model_archive_built": False,
        "full_model_weight_compression_proven": False,
        "ten_thousand_x_goal_proven": False,
        "scope": "20-way stratified routed-expert W1/W2/W3 samples only; shared FP16 global sub-atom and coefficient dictionaries; grouped-scale lossy residual quantization",
        "worker_reports": sorted(reports, key=lambda item: int(item["worker_id"])),
    }


def merge_group_sweep_artifacts(
    shards_dir: Path,
    output_json: Path,
    expected_workers: int = 20,
) -> dict:
    paths = sorted(Path(shards_dir).rglob("subatom-group-sweep-worker-*.zip"))
    if len(paths) != expected_workers:
        raise SubAtomGroupSweepError(
            f"expected {expected_workers} grouped-scale worker archives, found {len(paths)}"
        )
    reports = []
    expected_keys = tuple(_config_key(bits, group) for group in SCALE_GROUP_SIZES for bits in RESIDUAL_WIDTHS)
    for path in paths:
        try:
            with ZipFile(path) as archive:
                report = json.loads(archive.read("group-sweep-report.json").decode("utf-8"))
                if report.get("schema") != _WORKER_SCHEMA:
                    raise SubAtomGroupSweepError(f"unsupported worker report in {path.name}")
                if tuple(report.get("residual_widths", [])) != RESIDUAL_WIDTHS:
                    raise SubAtomGroupSweepError(f"residual widths mismatch in {path.name}")
                if tuple(report.get("scale_group_sizes", [])) != SCALE_GROUP_SIZES:
                    raise SubAtomGroupSweepError(f"scale group sizes mismatch in {path.name}")
                if report.get("configuration_count") != len(expected_keys):
                    raise SubAtomGroupSweepError(f"configuration count mismatch in {path.name}")
                for key in expected_keys:
                    stream_name = f"{key}/stream.ncsb.zlib"
                    width_report_name = f"{key}/report.json"
                    compressed = archive.read(stream_name)
                    width_report = json.loads(archive.read(width_report_name).decode("utf-8"))
                    if width_report != report["variants"][key]:
                        raise SubAtomGroupSweepError(f"worker {report['worker_id']} report differs for {key}")
                    if len(compressed) != int(width_report["compressed_stream_bytes"]):
                        raise SubAtomGroupSweepError(f"compressed size mismatch for worker {report['worker_id']} {key}")
                    if hashlib.sha256(compressed).hexdigest() != width_report["compressed_stream_sha256"]:
                        raise SubAtomGroupSweepError(f"compressed SHA mismatch for worker {report['worker_id']} {key}")
                    stream = zlib.decompress(compressed)
                    if len(stream) != int(width_report["raw_stream_bytes"]):
                        raise SubAtomGroupSweepError(f"raw size mismatch for worker {report['worker_id']} {key}")
                    if hashlib.sha256(stream).hexdigest() != width_report["raw_stream_sha256"]:
                        raise SubAtomGroupSweepError(f"raw SHA mismatch for worker {report['worker_id']} {key}")
                    decoded = decode_subatom_tiles(stream)
                    if decoded.shape != (int(width_report["tile_count"]), int(width_report["tile_dimension"])):
                        raise SubAtomGroupSweepError(f"decoded shape mismatch for worker {report['worker_id']} {key}")
                    decoded_hash = hashlib.sha256(decoded.astype("<f4").tobytes(order="C")).hexdigest()
                    if decoded_hash != width_report["decoded_sha256"]:
                        raise SubAtomGroupSweepError(f"decoded SHA mismatch for worker {report['worker_id']} {key}")
        except (OSError, KeyError, ValueError, zlib.error, json.JSONDecodeError) as exc:
            raise SubAtomGroupSweepError(f"invalid grouped-scale worker archive: {path}") from exc
        if report.get("status") != "ALL_GROUPED_SCALE_CONFIGURATIONS_ENCODED_AND_DECODED":
            raise SubAtomGroupSweepError(f"incomplete group sweep status in {path.name}")
        reports.append(report)

    result = aggregate_group_sweep_reports(reports, expected_workers)
    output = Path(output_json)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return result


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
    merge.add_argument("--output", type=Path, required=True)
    merge.add_argument("--expected-workers", type=int, default=20)
    args = parser.parse_args()
    if args.command == "worker":
        result = encode_group_sweep_worker(
            args.input_zip, args.model, args.output, args.worker_id
        )
    else:
        result = merge_group_sweep_artifacts(
            args.shards_dir, args.output, args.expected_workers
        )
    print(json.dumps(result, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
