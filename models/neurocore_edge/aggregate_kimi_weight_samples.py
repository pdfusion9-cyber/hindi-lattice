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

from benchmark_kimi_canonical_atoms import (
    fit_spherical_kmeans, evaluate_vector_codec, extract_atom_coefficients,
)
from canonical_coefficient_vector_codebook import fit_coefficient_vector_codebook
from canonical_atom_quantization import encode_dictionary, decode_dictionary

MODEL_ID = "moonshotai/Kimi-K3.1-Pro"
REVISION = "c51ef0766d2cef8b78c972f97710245f9866c939"
ATOM_DIM = 32


class SampleAggregateError(ValueError):
    """Sample archive, manifest, or training split is incomplete or corrupt."""


def build_tuning_holdout_indices(
    sequence_lengths: list[tuple[str, int]],
    *,
    max_tiles_per_sequence: int = 4,
) -> tuple[np.ndarray, list[tuple[str, int]]]:
    """Select evenly spaced tuning tiles while preserving each tensor boundary."""
    if type(max_tiles_per_sequence) is not int or max_tiles_per_sequence < 1:
        raise SampleAggregateError("max_tiles_per_sequence must be a positive integer")
    seen_names: set[str] = set()
    indices: list[int] = []
    tuning_lengths: list[tuple[str, int]] = []
    cursor = 0
    for name, count in sequence_lengths:
        if not isinstance(name, str) or not name or name in seen_names:
            raise SampleAggregateError("holdout sequence names must be unique non-empty strings")
        if type(count) is not int or count < 1:
            raise SampleAggregateError("holdout sequence tile counts must be positive integers")
        seen_names.add(name)
        take = min(max_tiles_per_sequence, count)
        local = np.linspace(0, count - 1, num=take, dtype=np.int64)
        indices.extend((cursor + local).tolist())
        tuning_lengths.append((name, take))
        cursor += count
    if not indices:
        raise SampleAggregateError("holdout tuning subset cannot be empty")
    return np.asarray(indices, dtype=np.int64), tuning_lengths


def fit_residual_augmented_dictionary(
    samples: np.ndarray,
    *,
    atom_count: int,
    iterations: int = 6,
    seed: int = 20261225,
    residual_terms: int = 1,
) -> np.ndarray:
    """Train one shared base bank and a second bank on its N-pass residuals.

    The returned rows form one global dictionary. The second half is learned
    from residual vectors after repeated greedy projections onto the base bank,
    matching the encoder's multi-term residual process.
    """
    values = np.asarray(samples, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] != ATOM_DIM or len(values) == 0:
        raise SampleAggregateError(f"samples must be non-empty [N, {ATOM_DIM}] tiles")
    if not np.isfinite(values).all():
        raise SampleAggregateError("residual dictionary samples must be finite")
    if type(atom_count) is not int or atom_count < 2 or atom_count > len(values) or atom_count > 256:
        raise SampleAggregateError("residual-augmented atom_count must be in 2..min(samples, 256)")
    if type(residual_terms) is not int or residual_terms < 1 or residual_terms > 8:
        raise SampleAggregateError("residual_terms must be an integer in 1..8")
    base_count = atom_count // 2
    residual_count = atom_count - base_count
    base = fit_spherical_kmeans(
        values, atom_count=base_count, iterations=iterations, seed=seed
    ).astype(np.float32)
    norms2 = np.sum(base.astype(np.float64) ** 2, axis=1).astype(np.float32)
    residuals = values.copy()
    for _ in range(residual_terms):
        for start in range(0, len(residuals), 4096):
            block = residuals[start:start + 4096]
            similarities = block @ base.T
            scores = np.abs(similarities) / np.sqrt(norms2)[None, :]
            selected = np.argmax(scores, axis=1)
            coefficients = similarities[np.arange(len(block)), selected] / norms2[selected]
            residuals[start:start + len(block)] = (
                block - coefficients[:, None] * base[selected]
            )
    residual_norms = np.linalg.norm(residuals, axis=1)
    threshold = max(1e-12, float(np.max(residual_norms)) * 1e-7)
    informative = residuals[residual_norms > threshold]
    if len(informative) < residual_count:
        raise SampleAggregateError(
            "not enough non-zero multi-pass residual tiles to train the residual atom bank"
        )
    residual_bank = fit_spherical_kmeans(
        informative, atom_count=residual_count, iterations=iterations, seed=seed + 1
    ).astype(np.float32)
    combined = np.concatenate((base, residual_bank), axis=0)
    if combined.shape != (atom_count, ATOM_DIM) or not np.isfinite(combined).all():
        raise SampleAggregateError("residual-augmented dictionary shape or values are invalid")
    return combined


def audit_canonical_atom_diversity(
    atoms: np.ndarray,
    *,
    exact_deduplicated_atoms: int = 0,
) -> dict[str, Any]:
    """Measure exact and sign-invariant near-duplicate atoms in a stored global bank.

    Absolute cosine similarity treats v and -v as equivalent because signed
    coefficients can represent either orientation with the same atom ID.
    This is diagnostic only; it never removes atoms or changes codec output.
    """
    values = np.asarray(atoms, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] < 1 or values.shape[1] < 1:
        raise SampleAggregateError("canonical atom audit requires a non-empty rank-2 bank")
    if not np.isfinite(values).all():
        raise SampleAggregateError("canonical atom audit values must be finite")
    if type(exact_deduplicated_atoms) is not int or exact_deduplicated_atoms < 0:
        raise SampleAggregateError("exact_deduplicated_atoms must be a non-negative integer")
    norms = np.linalg.norm(values, axis=1)
    if np.any(norms <= 1e-20):
        raise SampleAggregateError("canonical atom audit cannot score zero or near-zero atoms")
    normalized = values / norms[:, None]
    if len(values) < 2:
        pair_scores = np.empty(0, dtype=np.float64)
    else:
        similarity = np.abs(normalized @ normalized.T)
        pair_scores = similarity[np.triu_indices(len(values), k=1)]
    maximum = float(np.max(pair_scores)) if len(pair_scores) else None
    minimum_angle = (
        float(np.degrees(np.arccos(np.clip(maximum, -1.0, 1.0))))
        if maximum is not None else None
    )
    return {
        "stored_atom_count": int(len(values)),
        "exact_deduplicated_atoms": exact_deduplicated_atoms,
        "max_abs_cosine_similarity": maximum,
        "minimum_sign_invariant_angle_degrees": minimum_angle,
        "near_duplicate_pair_counts": {
            "abs_cosine_ge_0_99": int(np.count_nonzero(pair_scores >= 0.99)),
            "abs_cosine_ge_0_999": int(np.count_nonzero(pair_scores >= 0.999)),
        },
        "note": "Near-duplicate counts use absolute cosine; no atoms are pruned by this audit.",
    }


def dictionary_bank_counts(atom_count: int, strategy: str) -> tuple[int, int]:
    """Return the base/residual atom counts for a global dictionary strategy."""
    if type(atom_count) is not int or atom_count < 1 or atom_count > 256:
        raise SampleAggregateError("dictionary atom_count must be in 1..256")
    if strategy == "single_stage":
        return atom_count, 0
    if strategy in {"residual_augmented", "residual_augmented_multistep"}:
        base_count = atom_count // 2
        return base_count, atom_count - base_count
    raise SampleAggregateError("unsupported dictionary strategy")


def dictionary_residual_training_terms(strategy: str, multistep_terms: int) -> int:
    """Return how many greedy base-atom passes trained this dictionary's residual bank."""
    if type(multistep_terms) is not int or multistep_terms < 2 or multistep_terms > 8:
        raise SampleAggregateError("multistep_terms must be an integer in 2..8")
    if strategy == "single_stage":
        return 0
    if strategy == "residual_augmented":
        return 1
    if strategy == "residual_augmented_multistep":
        return multistep_terms
    raise SampleAggregateError("unsupported dictionary strategy")


def select_full_validation_finalists(
    tuning_results: list[dict[str, Any]],
    *,
    thresholds: tuple[float, ...] = (0.01, 0.05, 0.10, 0.20, 0.30, 0.40, 0.60),
) -> list[tuple[int, str, int, str, int, str, int, str]]:
    """Pick size/quality Pareto probes from tuning only; callers validate them on full holdout."""
    if not tuning_results:
        return []
    for threshold in thresholds:
        if not isinstance(threshold, (int, float)) or not math.isfinite(float(threshold)) or threshold < 0:
            raise SampleAggregateError("finalist RMSE thresholds must be finite and nonnegative")

    def key_for(item: dict[str, Any]) -> tuple[int, str, int, str, int, str, int, str]:
        return (
            int(item["atom_count"]),
            str(item["dictionary_precision"]),
            int(item["terms_per_tile"]),
            str(item["coefficient_precision"]),
            int(item["residual_keep"]),
            str(item.get("residual_encoding", "sparse_topk_int8")),
            int(item.get("residual_bits", 8)),
            str(item.get("dictionary_strategy", "single_stage")),
        )

    by_size = sorted(
        tuning_results,
        key=lambda item: (int(item["zlib_archive_bytes"]), float(item["relative_rmse"])),
    )
    finalists: list[tuple[int, str, int, str, int, str, int, str]] = []

    def add(item: dict[str, Any]) -> None:
        candidate = key_for(item)
        if candidate not in finalists:
            finalists.append(candidate)

    add(by_size[0])
    add(min(tuning_results, key=lambda item: float(item["relative_rmse"])))
    for threshold in thresholds:
        eligible = [item for item in by_size if float(item["relative_rmse"]) <= threshold]
        if eligible:
            add(eligible[0])

    # Preserve precision diversity: always take the smallest archive candidate
    # for each coefficient precision so FP16 and INT8 are both measured on the
    # complete holdout, even when one falls outside the quality thresholds.
    for precision in sorted({str(item["coefficient_precision"]) for item in tuning_results}):
        eligible = [item for item in by_size if str(item["coefficient_precision"]) == precision]
        if eligible:
            add(eligible[0])
    # Retain at least the smallest candidate for each residual representation.
    for encoding in sorted({str(item.get("residual_encoding", "sparse_topk_int8"))
                             for item in tuning_results}):
        eligible = [item for item in by_size
                    if str(item.get("residual_encoding", "sparse_topk_int8")) == encoding]
        if eligible:
            add(eligible[0])
    # Force at least one full-holdout probe for each global dictionary strategy.
    for strategy in sorted({str(item.get("dictionary_strategy", "single_stage"))
                             for item in tuning_results}):
        eligible = [item for item in by_size
                    if str(item.get("dictionary_strategy", "single_stage")) == strategy]
        if eligible:
            add(eligible[0])

    # Pair every selected candidate with matching codec settings from all
    # other dictionary strategies, not just the original one-pass variant.
    by_key = {key_for(item): item for item in tuning_results}
    strategies = sorted({str(item.get("dictionary_strategy", "single_stage"))
                         for item in tuning_results})
    for candidate in list(finalists):
        for other_strategy in strategies:
            if other_strategy == candidate[-1]:
                continue
            paired_item = by_key.get((*candidate[:-1], other_strategy))
            if paired_item is not None:
                add(paired_item)
    return finalists


def build_paired_strategy_comparisons(
    validation_results: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Compare paired full-holdout results with identical codec settings."""
    fields = (
        "atom_count",
        "dictionary_precision",
        "terms_per_tile",
        "coefficient_precision",
        "residual_keep",
        "residual_encoding",
        "residual_bits",
    )
    paired: dict[tuple[Any, ...], dict[str, dict[str, Any]]] = {}
    integer_fields = {"atom_count", "terms_per_tile", "residual_keep", "residual_bits"}
    for item in validation_results:
        key = tuple(
            int(item[field]) if field in integer_fields else str(item[field])
            for field in fields
        )
        strategy = str(item.get("dictionary_strategy", "single_stage"))
        paired.setdefault(key, {})[strategy] = item

    comparisons: list[dict[str, Any]] = []
    for key in sorted(paired):
        variants = paired[key]
        single = variants.get("single_stage")
        if single is None:
            continue
        for strategy in sorted(variants):
            if strategy == "single_stage":
                continue
            candidate = variants[strategy]
            comparison = {field: value for field, value in zip(fields, key)}
            comparison.update({
                "candidate_dictionary_strategy": strategy,
                "single_stage_archive_bytes": int(single["zlib_archive_bytes"]),
                "candidate_archive_bytes": int(candidate["zlib_archive_bytes"]),
                "single_stage_relative_rmse": float(single["relative_rmse"]),
                "candidate_relative_rmse": float(candidate["relative_rmse"]),
                "candidate_minus_single_stage_archive_bytes": (
                    int(candidate["zlib_archive_bytes"]) - int(single["zlib_archive_bytes"])
                ),
                "candidate_minus_single_stage_relative_rmse": (
                    float(candidate["relative_rmse"]) - float(single["relative_rmse"])
                ),
            })
            comparisons.append(comparison)
    return comparisons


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


def summarize_codec_economics(
    codec_results: list[dict[str, Any]],
    *,
    holdout_source_mxfp4_bytes: int,
    relative_rmse_threshold: float = 0.002,
) -> dict[str, Any]:
    """Compare sampled codec candidates with the original MXFP4 bytes for the same holdout.

    Ratios below 1.0 mean the generated representation is larger than the source
    MXFP4 packed+scale bytes. This is a sample-only comparison, never a full-model
    compression claim.
    """
    if type(holdout_source_mxfp4_bytes) is not int or holdout_source_mxfp4_bytes <= 0:
        raise SampleAggregateError("holdout source MXFP4 byte count must be positive")
    if (not isinstance(relative_rmse_threshold, (int, float))
            or not math.isfinite(float(relative_rmse_threshold))
            or relative_rmse_threshold < 0):
        raise SampleAggregateError("relative RMSE threshold must be finite and nonnegative")
    if not codec_results:
        raise SampleAggregateError("codec economics requires at least one validated candidate")

    def summarize(candidate: dict[str, Any]) -> dict[str, Any]:
        encoded = int(candidate["zlib_archive_bytes"])
        if encoded <= 0:
            raise SampleAggregateError("candidate archive byte count must be positive")
        return {
            "atom_count": int(candidate["atom_count"]),
            "dictionary_strategy": str(candidate["dictionary_strategy"]),
            "terms_per_tile": int(candidate["terms_per_tile"]),
            "coefficient_precision": str(candidate["coefficient_precision"]),
            "residual_encoding": str(candidate["residual_encoding"]),
            "residual_bits": int(candidate["residual_bits"]),
            "residual_keep": int(candidate["residual_keep"]),
            "relative_rmse": float(candidate["relative_rmse"]),
            "encoded_bytes": encoded,
            "source_mxfp4_bytes": holdout_source_mxfp4_bytes,
            "source_to_encoded_ratio": holdout_source_mxfp4_bytes / encoded,
            "encoded_bytes_vs_source": encoded - holdout_source_mxfp4_bytes,
            "smaller_than_original_mxfp4": encoded < holdout_source_mxfp4_bytes,
        }

    smallest = min(codec_results, key=lambda item: (int(item["zlib_archive_bytes"]), float(item["relative_rmse"])))
    best_quality = min(codec_results, key=lambda item: (float(item["relative_rmse"]), int(item["zlib_archive_bytes"])))
    quality_eligible = [
        item for item in codec_results
        if float(item["relative_rmse"]) <= float(relative_rmse_threshold)
    ]
    best_quality_and_size = (
        min(quality_eligible, key=lambda item: (int(item["zlib_archive_bytes"]), float(item["relative_rmse"])))
        if quality_eligible else None
    )
    return {
        "comparison_scope": "same full sampled holdout rows; original MXFP4 packed bytes plus E8M0 scale bytes",
        "candidate_count": len(codec_results),
        "relative_rmse_threshold": float(relative_rmse_threshold),
        "holdout_source_mxfp4_bytes": holdout_source_mxfp4_bytes,
        "smallest_candidate": summarize(smallest),
        "best_quality_candidate": summarize(best_quality),
        "best_candidate_at_quality_threshold": (
            summarize(best_quality_and_size) if best_quality_and_size is not None else None
        ),
        "any_candidate_beats_original_mxfp4_at_quality_threshold": any(
            int(item["zlib_archive_bytes"]) < holdout_source_mxfp4_bytes
            and float(item["relative_rmse"]) <= float(relative_rmse_threshold)
            for item in codec_results
        ),
        "full_model_compression_proven": False,
        "note": "A candidate is only a sampled approximate representation; it is not the full checkpoint archive.",
    }


def aggregate_samples(
    plan_path: Path,
    shard_paths: list[Path],
    *,
    output_path: Path,
    max_training_tiles: int = 100_000,
    atom_counts: tuple[int, ...] = (128, 256),
    dictionary_precisions: tuple[str, ...] = ("int4",),
    term_counts: tuple[int, ...] = (1, 2, 4, 8),
    coefficient_precisions: tuple[str, ...] = ("int8", "fp16"),
    residual_keeps: tuple[int, ...] = (0, 4, 8, 16, 24, 32),
    dense_residual_bits: tuple[int, ...] = (2, 3, 4),
    coefficient_vector_codebook_sizes: tuple[int, ...] = (64, 256),
    coefficient_vector_codebook_training_tiles: int = 4096,
    residual_training_terms: int = 4,
    iterations: int = 6,
    seed: int = 20261225,
) -> dict[str, Any]:
    if not atom_counts or len(set(atom_counts)) != len(atom_counts) or any(type(x) is not int or x < 1 or x > 256 for x in atom_counts):
        raise SampleAggregateError("atom_counts must be unique integers in 1..256")
    allowed_precisions = {"fp16", "int8", "int6", "int4"}
    if not dictionary_precisions or len(set(dictionary_precisions)) != len(dictionary_precisions) or not set(dictionary_precisions) <= allowed_precisions:
        raise SampleAggregateError("dictionary_precisions contains an unsupported or duplicate precision")
    if not coefficient_precisions or len(set(coefficient_precisions)) != len(coefficient_precisions) or not set(coefficient_precisions) <= {"fp16", "int8"}:
        raise SampleAggregateError("coefficient_precisions must be unique fp16/int8 values")
    if not term_counts or len(set(term_counts)) != len(term_counts) or any(type(x) is not int or x < 1 or x > 64 for x in term_counts):
        raise SampleAggregateError("term_counts must be unique integers in 1..64")
    if not residual_keeps or len(set(residual_keeps)) != len(residual_keeps) or any(type(x) is not int or x < 0 or x > ATOM_DIM for x in residual_keeps):
        raise SampleAggregateError(f"residual_keeps must be unique integers in 0..{ATOM_DIM}")
    if (not dense_residual_bits or len(set(dense_residual_bits)) != len(dense_residual_bits)
            or any(type(x) is not int or x not in (2, 3, 4, 6, 8) for x in dense_residual_bits)):
        raise SampleAggregateError("dense_residual_bits must be unique values from 2, 3, 4, 6, or 8")
    if (not coefficient_vector_codebook_sizes
            or len(set(coefficient_vector_codebook_sizes)) != len(coefficient_vector_codebook_sizes)
            or any(type(x) is not int or x not in (16, 32, 64, 128, 256)
                   for x in coefficient_vector_codebook_sizes)):
        raise SampleAggregateError("coefficient_vector_codebook_sizes must be unique values from 16, 32, 64, 128, 256")
    if (type(coefficient_vector_codebook_training_tiles) is not int
            or coefficient_vector_codebook_training_tiles < 128
            or coefficient_vector_codebook_training_tiles > max_training_tiles):
        raise SampleAggregateError("coefficient_vector_codebook_training_tiles must be in 128..max_training_tiles")
    if type(residual_training_terms) is not int or residual_training_terms < 2 or residual_training_terms > 8:
        raise SampleAggregateError("residual_training_terms must be an integer in 2..8")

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

    task_map = {
        str(task["task_id"]): task for task in plan["sampling"]["tasks"]
        if isinstance(task, dict) and isinstance(task.get("task_id"), str)
    }
    if len(task_map) != len(plan["sampling"]["tasks"]):
        raise SampleAggregateError("sampling plan contains invalid or duplicate task records")

    manifests = []
    seen_workers = set()
    seen_tasks = set()
    train_parts, holdout_parts = [], []
    holdout_sequence_lengths: list[tuple[str, int]] = []
    total_source_bytes = 0
    total_decoded_bytes = 0
    holdout_source_values = 0
    holdout_source_mxfp4_bytes = 0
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
            planned_task = task_map[task_id]
            if rows != int(planned_task["sample_rows"]):
                raise SampleAggregateError(f"{task_id}: decoded row count differs from sampling plan")
            packed_row_bytes = int(planned_task["packed_row_bytes"])
            scale_row_bytes = int(planned_task["scale_row_bytes"])
            if (int(record["packed_source_bytes"]) != rows * packed_row_bytes
                    or int(record["scale_source_bytes"]) != rows * scale_row_bytes):
                raise SampleAggregateError(f"{task_id}: original MXFP4 source-byte accounting differs from plan")
            # The last complete row of each sampled tensor is reserved as holdout.
            holdout_source_mxfp4_bytes += packed_row_bytes + scale_row_bytes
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
    tuning_codec_results = []
    full_validation_results = []
    dictionary_payloads = {}
    coefficient_vector_codebooks = {}

    # Use an evenly spaced, per-tensor tuning subset so the first sweep is
    # bounded while retaining tensor/layer/expert coverage. Full holdout is
    # reserved for validating the selected finalists.
    tune_indices_array, tune_sequence_lengths = build_tuning_holdout_indices(
        holdout_sequence_lengths, max_tiles_per_sequence=4
    )
    tune_holdout = holdout[tune_indices_array]
    tuning_signal_rms = float(np.sqrt(np.mean(tune_holdout.astype(np.float64) ** 2)))

    # First-stage grid: multi-term expansion plus coefficient precision and
    # residual-budget variation. Every candidate is evaluated using the exact
    # quantized dictionary bytes and actual hierarchical/direct ID archive.
    for atom_count in atom_counts:
        if atom_count < 1 or atom_count > len(train) or atom_count > 256:
            raise SampleAggregateError("atom_count must be in 1..min(training_tiles, 256) for this codec")
        dictionary_variants = {
            "single_stage": fit_spherical_kmeans(
                train, atom_count=atom_count, iterations=iterations, seed=seed + atom_count
            ).astype(np.float32),
        }
        if atom_count >= 2:
            dictionary_variants["residual_augmented"] = fit_residual_augmented_dictionary(
                train, atom_count=atom_count, iterations=iterations, seed=seed + atom_count,
                residual_terms=1,
            )
            dictionary_variants["residual_augmented_multistep"] = fit_residual_augmented_dictionary(
                train, atom_count=atom_count, iterations=iterations, seed=seed + atom_count,
                residual_terms=residual_training_terms,
            )

        for strategy, centers in dictionary_variants.items():
            base_bank_count, residual_bank_count = dictionary_bank_counts(atom_count, strategy)
            strategy_residual_terms = dictionary_residual_training_terms(
                strategy, residual_training_terms
            )
            for precision in dictionary_precisions:
                dict_raw, decoded_atoms, remap, meta = encode_dictionary(centers, precision)
                decoded_bank = np.asarray(decode_dictionary(
                    dict_raw, len(decoded_atoms), ATOM_DIM, {
                        "dictionary_precision": precision,
                        "dictionary_scale_bytes": meta["dictionary_scale_bytes"],
                        "dictionary_code_bytes": meta["dictionary_code_bytes"],
                    }
                ), dtype=np.float32)
                dictionary_payloads[(atom_count, precision, strategy)] = (dict_raw, decoded_bank)
                dictionary_results.append({
                    "atom_count": atom_count,
                    "base_dictionary_atom_count": base_bank_count,
                    "residual_dictionary_atom_count": residual_bank_count,
                    "residual_training_terms": strategy_residual_terms,
                    "dictionary_strategy": strategy,
                    "precision": precision,
                    "stored_atom_count": int(len(decoded_bank)),
                    "deduplicated_atoms": int(meta["dictionary_deduplicated_atoms"]),
                    "atom_diversity": audit_canonical_atom_diversity(
                        decoded_bank,
                        exact_deduplicated_atoms=int(meta["dictionary_deduplicated_atoms"]),
                    ),
                    "dictionary_bytes": len(dict_raw),
                    "dictionary_bits_per_weight_equivalent": len(dict_raw) * 8 / (len(decoded_bank) * ATOM_DIM),
                })

                for terms in term_counts:
                    for coefficient_precision in coefficient_precisions:
                        for residual_keep in residual_keeps:
                            measured = evaluate_vector_codec(
                                tune_holdout, decoded_bank, terms=terms,
                                residual_keep=residual_keep,
                                coefficient_precision=coefficient_precision,
                                dictionary_payload=dict_raw,
                                atom_id_sequence_lengths=tune_sequence_lengths,
                            )
                            tuning_codec_results.append({
                                "atom_count": atom_count,
                                "base_dictionary_atom_count": base_bank_count,
                                "residual_dictionary_atom_count": residual_bank_count,
                                "residual_training_terms": strategy_residual_terms,
                                "dictionary_precision": precision,
                                "dictionary_strategy": strategy,
                                "terms_per_tile": terms,
                                "coefficient_precision": coefficient_precision,
                                "residual_keep": residual_keep,
                                **measured,
                                "holdout_signal_rms": tuning_signal_rms,
                                "relative_rmse": float(measured["rmse"] / max(tuning_signal_rms, 1e-30)),
                                "dictionary_bytes": len(dict_raw),
                                "evaluation_split": "evenly_spaced_four_tiles_per_sampled_tensor",
                            })

                for terms in term_counts:
                    for coefficient_precision in coefficient_precisions:
                        for residual_bits in dense_residual_bits:
                            measured = evaluate_vector_codec(
                                tune_holdout, decoded_bank, terms=terms,
                                residual_keep=0, coefficient_precision=coefficient_precision,
                                dictionary_payload=dict_raw,
                                atom_id_sequence_lengths=tune_sequence_lengths,
                                residual_encoding="dense_block_quantized",
                                residual_bits=residual_bits,
                            )
                            tuning_codec_results.append({
                                "atom_count": atom_count,
                                "base_dictionary_atom_count": base_bank_count,
                                "residual_dictionary_atom_count": residual_bank_count,
                                "residual_training_terms": strategy_residual_terms,
                                "dictionary_precision": precision,
                                "dictionary_strategy": strategy,
                                "terms_per_tile": terms,
                                "coefficient_precision": coefficient_precision,
                                "residual_keep": 0,
                                **measured,
                                "holdout_signal_rms": tuning_signal_rms,
                                "relative_rmse": float(measured["rmse"] / max(tuning_signal_rms, 1e-30)),
                                "dictionary_bytes": len(dict_raw),
                                "evaluation_split": "evenly_spaced_four_tiles_per_sampled_tensor",
                            })

    # Shared vector codebooks are trained from training tiles only.
    # One packed ID represents the complete ordered coefficient tuple per tile.
    training_count = min(coefficient_vector_codebook_training_tiles, len(train))
    training_indices = np.linspace(0, len(train) - 1, num=training_count, dtype=np.int64)
    codebook_training_tiles = train[training_indices]
    for (atom_count, precision, strategy), (dict_raw_for_cb, decoded_bank) in sorted(dictionary_payloads.items()):
        if precision != "int4":
            continue
        for terms in (4, 8):
            if terms not in term_counts:
                continue
            training_coefficients = extract_atom_coefficients(
                codebook_training_tiles, decoded_bank, terms
            )
            for requested_size in coefficient_vector_codebook_sizes:
                codebook = fit_coefficient_vector_codebook(
                    training_coefficients, requested_size, iterations=16,
                    seed=seed + atom_count + terms + requested_size,
                )
                coefficient_vector_codebooks[
                    (atom_count, precision, strategy, terms, requested_size)
                ] = codebook
                coefficient_label = f"vector_cb{requested_size}"
                residual_options = []
                if 16 in residual_keeps:
                    residual_options.append(("sparse_topk_int8", 16, 8))
                if 32 in residual_keeps:
                    residual_options.append(("sparse_topk_int8", 32, 8))
                for bits in (4, 6, 8):
                    if bits in dense_residual_bits:
                        residual_options.append(("dense_block_quantized", 0, bits))
                for residual_encoding, residual_keep, residual_bits in residual_options:
                    measured = evaluate_vector_codec(
                        tune_holdout, decoded_bank, terms=terms,
                        residual_keep=residual_keep,
                        coefficient_precision=coefficient_label,
                        coefficient_vector_codebook=codebook,
                        dictionary_payload=dict_raw_for_cb,
                        atom_id_sequence_lengths=tune_sequence_lengths,
                        residual_encoding=residual_encoding,
                        residual_bits=residual_bits,
                    )
                    tuning_codec_results.append({
                        "atom_count": atom_count,
                        "base_dictionary_atom_count": dictionary_bank_counts(atom_count, strategy)[0],
                        "residual_dictionary_atom_count": dictionary_bank_counts(atom_count, strategy)[1],
                        "residual_training_terms": dictionary_residual_training_terms(strategy, residual_training_terms),
                        "dictionary_precision": precision,
                        "dictionary_strategy": strategy,
                        "terms_per_tile": terms,
                        "coefficient_precision": coefficient_label,
                        "coefficient_vector_codebook_size_requested": requested_size,
                        "coefficient_vector_codebook_training_tiles": training_count,
                        "residual_keep": residual_keep,
                        **measured,
                        "holdout_signal_rms": tuning_signal_rms,
                        "relative_rmse": float(measured["rmse"] / max(tuning_signal_rms, 1e-30)),
                        "dictionary_bytes": len(dict_raw_for_cb),
                        "evaluation_split": "evenly_spaced_four_tiles_per_sampled_tensor",
                    })

    # Select a small, diverse set of finalists by size and quality thresholds.
    # Then run each finalist on every holdout tile (not just tuning rows).
    candidate_keys = select_full_validation_finalists(tuning_codec_results)

    for (atom_count, precision, terms, coefficient_precision, residual_keep,
         residual_encoding, residual_bits, strategy) in candidate_keys:
        dict_raw, decoded_bank = dictionary_payloads[(atom_count, precision, strategy)]
        coefficient_vector_codebook = None
        requested_codebook_size = None
        if coefficient_precision.startswith("vector_cb"):
            requested_codebook_size = int(coefficient_precision.removeprefix("vector_cb"))
            coefficient_vector_codebook = coefficient_vector_codebooks[
                (atom_count, precision, strategy, terms, requested_codebook_size)
            ]
        measured = evaluate_vector_codec(
            holdout, decoded_bank, terms=terms,
            residual_keep=residual_keep,
            coefficient_precision=coefficient_precision,
            coefficient_vector_codebook=coefficient_vector_codebook,
            dictionary_payload=dict_raw,
            atom_id_sequence_lengths=holdout_sequence_lengths,
            residual_encoding=residual_encoding,
            residual_bits=residual_bits,
        )
        base_bank_count, residual_bank_count = dictionary_bank_counts(atom_count, strategy)
        strategy_residual_terms = dictionary_residual_training_terms(strategy, residual_training_terms)
        full_validation_results.append({
            "atom_count": atom_count,
            "base_dictionary_atom_count": base_bank_count,
            "residual_dictionary_atom_count": residual_bank_count,
            "residual_training_terms": strategy_residual_terms,
            "dictionary_precision": precision,
            "dictionary_strategy": strategy,
            "terms_per_tile": terms,
            "coefficient_precision": coefficient_precision,
            "residual_keep": residual_keep,
            **measured,
            "holdout_signal_rms": signal_rms,
            "relative_rmse": float(measured["rmse"] / max(signal_rms, 1e-30)),
            "dictionary_bytes": len(dict_raw),
            "evaluation_split": "all_sampled_tensor_holdout_rows",
        })

    codec_results = full_validation_results
    codec_results.sort(key=lambda item: (item["zlib_archive_bytes"], item["relative_rmse"]))
    codec_economics = summarize_codec_economics(
        codec_results,
        holdout_source_mxfp4_bytes=holdout_source_mxfp4_bytes,
        relative_rmse_threshold=0.002,
    )
    dictionary_results.sort(key=lambda item: (item["atom_count"], item["precision"], item["dictionary_strategy"]))
    report = {
        "schema": "neurocore.kimi.global_canonical_atom_sample_report.v3",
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
            "tuning_holdout_tiles": int(len(tune_holdout)),
            "full_holdout_tiles": holdout_tiles,
            "holdout_tiles": holdout_tiles,
            "holdout_values": holdout_source_values,
                        "holdout_source_mxfp4_bytes": holdout_source_mxfp4_bytes,
            "tile_dimension": ATOM_DIM,
"tile_dimension": ATOM_DIM,
            "training_sample_cap_applied": training_tiles < sum(len(part) for part in train_parts),
            "holdout_split": "last complete sampled row per tensor; all prior sampled rows train",
        },
        "worker_artifacts": manifests,
        "dictionary_storage": dictionary_results,
        "tuning_codec_results": tuning_codec_results,
        "codec_sweep": {
            "atom_counts": list(atom_counts),
            "dictionary_precisions": list(dictionary_precisions),
            "term_counts": list(term_counts),
            "coefficient_precisions": list(coefficient_precisions),
            "coefficient_vector_codebook_sizes": list(coefficient_vector_codebook_sizes),
            "coefficient_vector_codebook_training_tiles": training_count,
            "residual_keeps": list(residual_keeps),
            "dense_residual_bits": list(dense_residual_bits),
            "residual_training_terms": residual_training_terms,
        },
        "tuning_candidate_count": len(tuning_codec_results),
        "full_holdout_validation_count": len(codec_results),
        "finalist_selection": "min-size, min-RMSE, threshold fronts, diversity across codec settings, and paired single-stage/one-pass/multi-step residual dictionaries",
        "paired_strategy_comparisons": build_paired_strategy_comparisons(codec_results),
        "holdout_codec_results": codec_results,
        "codec_economics": codec_economics,
        "targets": {
            "compression_ratio_target": 10000,
            "hard_cap_bytes": 1_000_000_000,
            "full_model_compression_proven": False,
            "full_model_archive_built": False,
        },
        "caveats": [
            "This report covers stratified samples from routed-expert W1/W2/W3 MXFP4 tensors, not every source tensor's full payload.",
            "Each dictionary candidate is global across sampled layers, experts, and projections; residual-augmented banks split total atoms into a base bank and a second residual bank. The multistep variant trains that residual bank after the configured number of greedy base-bank passes.",
            "Full-holdout candidates are paired by identical atom count, dictionary precision, term count, coefficient precision, and residual codec settings across every available dictionary strategy.",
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
    parser.add_argument("--dictionary-precisions", type=lambda value: tuple(value.split(",")), default=("int4",))
    parser.add_argument("--term-counts", type=lambda value: tuple(int(x) for x in value.split(",")), default=(1, 2, 4, 8))
    parser.add_argument("--coefficient-precisions", type=lambda value: tuple(value.split(",")), default=("int8", "fp16"))
    parser.add_argument("--residual-keeps", type=lambda value: tuple(int(x) for x in value.split(",")), default=(0, 4, 8, 16, 24, 32))
    parser.add_argument("--dense-residual-bits", type=lambda value: tuple(int(x) for x in value.split(",")), default=(2, 3, 4))
    parser.add_argument("--coefficient-vector-codebook-sizes", type=lambda value: tuple(int(x) for x in value.split(",")), default=(64, 256))
    parser.add_argument("--coefficient-vector-codebook-training-tiles", type=int, default=4096)
    parser.add_argument("--residual-training-terms", type=int, default=4)
    parser.add_argument("--iterations", type=int, default=6)
    parser.add_argument("--seed", type=int, default=20261225)
    args = parser.parse_args()
    shard_paths = sorted(args.shards_dir.glob("*.zip"))
    report = aggregate_samples(
        args.plan, shard_paths, output_path=args.output,
        max_training_tiles=args.max_training_tiles,
        atom_counts=args.atom_counts, dictionary_precisions=args.dictionary_precisions,
        term_counts=args.term_counts, coefficient_precisions=args.coefficient_precisions,
        residual_keeps=args.residual_keeps, dense_residual_bits=args.dense_residual_bits,
        coefficient_vector_codebook_sizes=args.coefficient_vector_codebook_sizes,
        coefficient_vector_codebook_training_tiles=args.coefficient_vector_codebook_training_tiles,
        residual_training_terms=args.residual_training_terms,
        iterations=args.iterations, seed=args.seed,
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
