#!/usr/bin/env python3
"""Verify 12 real Kimi MXFP4 sample shards, fit one shared atom dictionary, and test holdout error.

This produces a sampled-weight research report and dictionary candidates only.
It does NOT encode the complete checkpoint or claim a 1 GB / 10,000x result.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

from benchmark_kimi_canonical_atoms import fit_spherical_kmeans, evaluate_vector_codec
from canonical_atom_quantization import encode_dictionary, decode_dictionary

MODEL_ID = "moonshotai/Kimi-K3.1-Pro"
REVISION = "c51ef0766d2cef8b78c972f97710245f9866c939"
ATOM_DIM = 32


class SampleAggregateError(ValueError):
    """Sample archive, manifest, or training split is incomplete or corrupt."""


def _read_worker_archive(path: Path, expected_plan_sha: str) -> tuple[dict, bytes]:
    try:
        with zipfile.ZipFile(path) as archive:
            manifest = json.loads(archive.read("manifest.json"))
            data = archive.read("decoded_samples.f32")
    except (OSError, zipfile.BadZipFile, KeyError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SampleAggregateError(f"{path.name}: invalid worker sample archive") from exc
    if manifest.get("schema") != "neurocore.kimi.decoded_weight_sample_shard.v1":
        raise SampleAggregateError(f"{path.name}: unsupported worker sample schema")
    if manifest.get("status") != "REAL_MXFP4_WEIGHT_SAMPLES_DECODED":
        raise SampleAggregateError(f"{path.name}: worker has not decoded real weights")
    if manifest.get("model_id") != MODEL_ID or manifest.get("revision") != REVISION:
        raise SampleAggregateError(f"{path.name}: source model/revision mismatch")
    if manifest.get("plan_sha256") != expected_plan_sha:
        raise SampleAggregateError(f"{path.name}: sampling plan digest mismatch")
    if len(data) != int(manifest.get("decoded_fp32_bytes", -1)):
        raise SampleAggregateError(f"{path.name}: decoded FP32 data length mismatch")
    if len(data) % 4:
        raise SampleAggregateError(f"{path.name}: decoded FP32 stream is not float32 aligned")
    return manifest, data


def aggregate_samples(
    plan_path: Path,
    shard_paths: list[Path],
    *,
    output_path: Path,
    max_training_tiles: int = 100_000,
    atom_counts: tuple[int, ...] = (128, 256),
    iterations: int = 6,
    seed: int = 20261225,
) -> dict[str, Any]:
    plan = json.loads(Path(plan_path).read_text(encoding="utf-8"))
    if plan.get("schema") != "neurocore.kimi.full_weight_sampling_plan.v1":
        raise SampleAggregateError("unsupported sampling plan")
    if plan.get("model_id") != MODEL_ID or plan.get("revision") != REVISION:
        raise SampleAggregateError("sampling plan source mismatch")
    plan_digest = plan.get("plan_sha256")
    without_digest = dict(plan)
    without_digest.pop("plan_sha256", None)
    expected_digest = hashlib.sha256(
        json.dumps(without_digest, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    if plan_digest != expected_digest:
        raise SampleAggregateError("sampling plan SHA-256 mismatch")

    expected_worker_count = len(plan["sampling"]["worker_assignments"])
    expected_task_ids = {task["task_id"] for task in plan["sampling"]["tasks"]}
    if not shard_paths:
        raise SampleAggregateError("no worker sample archives were supplied")

    manifests = []
    seen_workers = set()
    seen_tasks = set()
    train_parts, holdout_parts = [], []
    holdout_sequence_lengths: list[tuple[str, int]] = []
    total_source_bytes = 0
    total_decoded_bytes = 0
    holdout_source_values = 0
    for shard_path in sorted(Path(path) for path in shard_paths):
        manifest, blob = _read_worker_archive(shard_path, plan_digest)
        worker_id = int(manifest["worker_id"])
        if worker_id in seen_workers:
            raise SampleAggregateError(f"duplicate worker artifact for worker {worker_id}")
        if int(manifest["worker_count"]) != expected_worker_count:
            raise SampleAggregateError("worker count differs from sampling plan")
        if not 0 <= worker_id < expected_worker_count:
            raise SampleAggregateError(f"worker ID outside expected range: {worker_id}")
        seen_workers.add(worker_id)

        task_records = manifest.get("records")
        if not isinstance(task_records, list) or len(task_records) != int(manifest["task_count"]):
            raise SampleAggregateError(f"worker {worker_id}: invalid task record inventory")

        cursor = 0
        for record in task_records:
            task_id = record.get("task_id")
            if not isinstance(task_id, str) or task_id not in expected_task_ids:
                raise SampleAggregateError(f"worker {worker_id}: task not present in sampling plan")
            if task_id in seen_tasks:
                raise SampleAggregateError(f"duplicate sample task: {task_id}")
            seen_tasks.add(task_id)

            offset = int(record["decoded_offset"])
            byte_count = int(record["decoded_bytes"])
            rows = int(record["rows"])
            values = int(record["values"])
            if offset != cursor or byte_count != values * 4 or rows < 2 or values % rows:
                raise SampleAggregateError(f"{task_id}: decoded sample offsets/shape do not reconcile")
            end = offset + byte_count
            if end > len(blob):
                raise SampleAggregateError(f"{task_id}: decoded sample exceeds worker binary")
            task_raw = blob[offset:end]
            if hashlib.sha256(task_raw).hexdigest() != record["decoded_sha256"]:
                raise SampleAggregateError(f"{task_id}: decoded sample digest mismatch")
            matrix = np.frombuffer(task_raw, dtype="<f4").reshape(rows, values // rows)
            if not np.isfinite(matrix).all():
                raise SampleAggregateError(f"{task_id}: non-finite values in decoded sample")
            width = matrix.shape[1]
            if width % ATOM_DIM:
                raise SampleAggregateError(f"{task_id}: row width {width} is not divisible by {ATOM_DIM}")

            # MXFP4 rows consist of independent 32-value scale groups.
            # Keep one full source row per tensor as holdout, but tile every
            # row before fitting so atom training never crosses group edges.
            tile_matrix = matrix.reshape(rows, width // ATOM_DIM, ATOM_DIM)
            train_parts.append(tile_matrix[:-1].reshape(-1, ATOM_DIM).copy())
            holdout_parts.append(tile_matrix[-1:].reshape(-1, ATOM_DIM).copy())
            holdout_sequence_lengths.append((task_id, int(tile_matrix.shape[1])))
            holdout_source_values += int(tile_matrix[-1:].size)
            cursor = end

        if cursor != len(blob):
            raise SampleAggregateError(f"worker {worker_id}: trailing or unreferenced decoded bytes")
        if sum(int(row["packed_source_bytes"]) + int(row["scale_source_bytes"])
               for row in task_records) != int(manifest["source_bytes_fetched"]):
            raise SampleAggregateError(f"worker {worker_id}: source byte accounting mismatch")
        total_source_bytes += int(manifest["source_bytes_fetched"])
        total_decoded_bytes += len(blob)
        manifests.append({
            "worker_id": worker_id,
            "task_count": len(task_records),
            "source_bytes": int(manifest["source_bytes_fetched"]),
            "decoded_fp32_bytes": len(blob),
            "artifact_bytes": Path(shard_path).stat().st_size,
        })

    if seen_workers != set(range(expected_worker_count)):
        raise SampleAggregateError(f"missing worker IDs: {sorted(set(range(expected_worker_count)) - seen_workers)}")
    if seen_tasks != expected_task_ids:
        raise SampleAggregateError(f"missing sample tasks: {len(expected_task_ids - seen_tasks)}")

    train = np.concatenate(train_parts).astype(np.float32, copy=False)
    holdout = np.concatenate(holdout_parts).astype(np.float32, copy=False)
    if not len(train) or not len(holdout):
        raise SampleAggregateError("training and holdout partitions must both be non-empty")
    rng = np.random.default_rng(seed)
    if len(train) > max_training_tiles:
        selected = np.sort(rng.choice(len(train), size=max_training_tiles, replace=False))
        train = train[selected]
    training_tiles = int(len(train))
    holdout_tiles = int(len(holdout))
    signal_rms = float(np.sqrt(np.mean(holdout.astype(np.float64) ** 2)))

    dictionary_results = []
    codec_results = []
    for atom_count in atom_counts:
        if atom_count < 1 or atom_count > len(train) or atom_count > 256:
            raise SampleAggregateError("atom_count must be in 1..min(training_tiles, 256) for this codec")
        centers = fit_spherical_kmeans(
            train, atom_count=atom_count, iterations=iterations, seed=seed + atom_count
        ).astype(np.float32)
        fp16_centers = centers.astype(np.float16).astype(np.float32)

        for precision in ("fp16", "int8", "int6", "int4"):
            dict_raw, decoded_atoms, remap, meta = encode_dictionary(centers, precision)
            decoded_bank = np.asarray(decode_dictionary(
                dict_raw, len(decoded_atoms), ATOM_DIM, {
                    "dictionary_precision": precision,
                    "dictionary_scale_bytes": meta["dictionary_scale_bytes"],
                    "dictionary_code_bytes": meta["dictionary_code_bytes"],
                }
            ), dtype=np.float32)
            dictionary_results.append({
                "base_atom_count": atom_count,
                "precision": precision,
                "stored_atom_count": int(len(decoded_bank)),
                "deduplicated_atoms": int(meta["dictionary_deduplicated_atoms"]),
                "dictionary_bytes": len(dict_raw),
                "dictionary_bits_per_weight_equivalent": len(dict_raw) * 8 / (len(decoded_bank) * ATOM_DIM),
            })
            # Evaluate this exact quantized dictionary representation and
            # store its encoded bytes—not an FP16 substitute—in the stream.
            measured = evaluate_vector_codec(
                holdout, decoded_bank, terms=1, residual_keep=4,
                coefficient_precision="fp16", dictionary_payload=dict_raw,
                atom_id_sequence_lengths=holdout_sequence_lengths,
            )
            codec_results.append({
                "base_atom_count": atom_count,
                "dictionary_precision": precision,
                **measured,
                "holdout_signal_rms": signal_rms,
                "relative_rmse": float(measured["rmse"] / max(signal_rms, 1e-30)),
                "dictionary_bytes": len(dict_raw),
            })

    codec_results.sort(key=lambda item: (item["zlib_archive_bytes"], item["relative_rmse"]))
    dictionary_results.sort(key=lambda item: (item["base_atom_count"], item["precision"]))
    report = {
        "schema": "neurocore.kimi.global_canonical_atom_sample_report.v1",
        "status": "REAL_WEIGHT_SAMPLE_DICTIONARY_AND_HOLDOUT_BENCHMARK",
        "source_model": MODEL_ID,
        "source_revision": REVISION,
        "plan_sha256": plan_digest,
        "inventory_scope": {
            "full_checkpoint_tensor_count": plan["inventory"]["tensor_count"],
            "full_checkpoint_shard_count": plan["inventory"]["shard_count"],
            "full_checkpoint_indexed_payload_bytes": plan["inventory"]["indexed_payload_bytes"],
            "sample_task_count": len(seen_tasks),
            "sampled_layer_count": len(plan["sampling"]["layers_covered"]),
            "sampled_projection_counts": plan["sampling"]["projection_counts"],
            "worker_count": len(seen_workers),
        },
        "sample_accounting": {
            "source_mxfp4_packed_plus_scale_bytes": total_source_bytes,
            "decoded_fp32_bytes": total_decoded_bytes,
            "training_tiles_used": training_tiles,
            "holdout_tiles": holdout_tiles,
            "holdout_values": holdout_source_values,
            "tile_dimension": ATOM_DIM,
            "training_sample_cap_applied": training_tiles < sum(len(part) for part in train_parts),
            "holdout_split": "last complete sampled row per tensor; all prior sampled rows train",
        },
        "worker_artifacts": manifests,
        "dictionary_storage": dictionary_results,
        "holdout_codec_results": codec_results,
        "targets": {
            "compression_ratio_target": 10000,
            "hard_cap_bytes": 1_000_000_000,
            "full_model_compression_proven": False,
            "full_model_archive_built": False,
        },
        "caveats": [
            "This report covers stratified samples from routed-expert W1/W2/W3 MXFP4 tensors, not every source tensor's full payload.",
            "The dictionary is trained once globally across sampled layers, experts, and projections.",
            "The holdout is a separate complete sampled row per source tensor, not a model-output or perplexity evaluation.",
            "The benchmark's zlib archive bytes include the exact dictionary_payload emitted by encode_dictionary (FP16/INT8/INT6/INT4), the selected direct or hierarchical atom-ID section, FP16 coefficients, residual scales, positions, and values; per-tensor NCBAF3 framing and writer overhead are not included.",
            "Hierarchical atom-ID byte savings are measured on the actual sampled holdout ID streams; they are not extrapolated as a proven full-checkpoint compression ratio.",
            "No full-checkpoint atom archive, 1 GB result, or 10,000x weight compression result is claimed.",
        ],
    }
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--shards-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-training-tiles", type=int, default=100_000)
    parser.add_argument("--atom-counts", type=lambda value: tuple(int(x) for x in value.split(",")), default=(128, 256))
    parser.add_argument("--iterations", type=int, default=6)
    parser.add_argument("--seed", type=int, default=20261225)
    args = parser.parse_args()
    shard_paths = sorted(args.shards_dir.glob("*.zip"))
    report = aggregate_samples(
        args.plan, shard_paths, output_path=args.output,
        max_training_tiles=args.max_training_tiles,
        atom_counts=args.atom_counts, iterations=args.iterations, seed=args.seed,
    )
    print(json.dumps({
        "status": report["status"],
        "sample_accounting": report["sample_accounting"],
        "best_holdout_candidates": report["holdout_codec_results"][:5],
        "dictionary_storage": report["dictionary_storage"],
        "report": str(args.output),
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
