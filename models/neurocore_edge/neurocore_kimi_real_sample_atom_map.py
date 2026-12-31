#!/usr/bin/env python3
"""Build a real-Kimi sampled NCBAF3 map from existing worker artifacts.

This is deliberately a map-build operation, not a runtime loader. It consumes
previously produced decoded samples, fits one family-balanced shared atom bank,
and stores one selected real tensor slice as NCBAF3 codes. The verify command
needs only the resulting map and manifest; worker artifacts and the source
checkpoint are not runtime dependencies.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import struct
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from canonical_basis_factorization import encode_model
from canonical_atom_lazy_runtime import LazyModelAtomArchive, write_lazy_archive
from neurocore_internal_weight_generator import (
    InternalWeightGenerator,
    build_manifest,
)
from neurocore_offline_atom_tensor_runtime import OfflineAtomTensorRuntime
from neurocore_kimi_family_sample_aggregate import fit_spherical_kmeans

MODEL_ID = "moonshotai/Kimi-K3.1-Pro"
REVISION = "c51ef0766d2cef8b78c972f97710245f9866c939"
PLAN_SCHEMA = "neurocore.kimi.family_wide_weight_sample_plan.v1"
WORKER_SCHEMA = "neurocore.kimi.decoded_family_weight_sample_shard.v1"
WORKER_STATUS = "PASS_REAL_WEIGHT_FAMILY_SAMPLES_DECODED"
REPORT_SCHEMA = "neurocore.kimi.real_sampled_ncbaf3_map.v1"
ATOM_DIM = 32


class RealSampleAtomMapError(RuntimeError):
    """A worker artifact, plan, atom map, or offline CPU check is invalid."""


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical_json(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _read_worker_archive(path: Path) -> tuple[dict[str, Any], bytes]:
    """Read either the worker zip or the Actions artifact zip containing it."""
    raw = Path(path).read_bytes()
    for _ in range(3):
        try:
            with zipfile.ZipFile(io.BytesIO(raw)) as archive:
                names = [name for name in archive.namelist() if not name.endswith("/")]
                if {"manifest.json", "decoded_samples.f32"}.issubset(names):
                    return (
                        json.loads(archive.read("manifest.json")),
                        archive.read("decoded_samples.f32"),
                    )
                nested = [name for name in names if name.lower().endswith(".zip")]
                if len(nested) != 1:
                    raise RealSampleAtomMapError(
                        f"{path.name}: expected one nested worker zip, found {len(nested)}"
                    )
                raw = archive.read(nested[0])
        except zipfile.BadZipFile as exc:
            raise RealSampleAtomMapError(f"{path.name}: invalid worker zip") from exc
    raise RealSampleAtomMapError(f"{path.name}: nested worker archive depth exceeded")


def _load_plan(plan_path: Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    try:
        plan = json.loads(Path(plan_path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RealSampleAtomMapError("sampling plan is missing or invalid JSON") from exc
    if plan.get("schema") != PLAN_SCHEMA:
        raise RealSampleAtomMapError("unsupported real-Kimi sampling plan")
    if plan.get("model_id") != MODEL_ID or plan.get("revision") != REVISION:
        raise RealSampleAtomMapError("sampling plan model/revision identity mismatch")
    unsigned = dict(plan)
    recorded_digest = unsigned.pop("plan_sha256", None)
    if recorded_digest != _sha(_canonical_json(unsigned)):
        raise RealSampleAtomMapError("sampling plan SHA-256 mismatch")
    tasks = plan.get("tasks")
    if not isinstance(tasks, list) or not tasks:
        raise RealSampleAtomMapError("sampling plan has no tasks")
    task_map = {str(item.get("task_id", "")): item for item in tasks}
    if len(task_map) != len(tasks) or "" in task_map:
        raise RealSampleAtomMapError("sampling plan contains duplicate/empty task IDs")
    if int(plan.get("task_count", -1)) != len(tasks):
        raise RealSampleAtomMapError("sampling plan task count mismatch")
    return plan, task_map


def _worker_assignments(plan: dict[str, Any]) -> dict[int, set[str]]:
    assignments: dict[int, set[str]] = {}
    for item in plan.get("worker_assignments", []):
        worker_id = int(item["worker_id"])
        task_ids = {str(value) for value in item.get("task_ids", [])}
        if worker_id in assignments or not task_ids:
            raise RealSampleAtomMapError("duplicate or empty worker assignment")
        assignments[worker_id] = task_ids
    expected_workers = int(plan.get("worker_count", 0))
    if expected_workers < 1 or set(assignments) != set(range(expected_workers)):
        raise RealSampleAtomMapError("worker assignment inventory is incomplete")
    return assignments


def _balanced_training_tiles(
    samples: dict[str, list[tuple[str, np.ndarray]]],
    per_family: int,
) -> tuple[np.ndarray, dict[str, int]]:
    if type(per_family) is not int or per_family < 1:
        raise RealSampleAtomMapError("per-family training tile cap must be positive")
    selected: list[np.ndarray] = []
    counts: dict[str, int] = {}
    for family in sorted(samples):
        ordered = sorted(samples[family], key=lambda item: item[0])[:per_family]
        if ordered:
            selected.extend(tile for _, tile in ordered)
            counts[family] = len(ordered)
    if not selected:
        raise RealSampleAtomMapError("no non-empty training tiles were recovered")
    matrix = np.asarray(selected, dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[1] != ATOM_DIM or not np.isfinite(matrix).all():
        raise RealSampleAtomMapError("balanced training tiles are malformed")
    return matrix, counts


def build_real_sampled_map(
    plan_path: Path,
    worker_dir: Path,
    output_map: Path,
    manifest_path: Path,
    report_path: Path,
    *,
    target_task_id: str = "M:L001-E511-w3",
    atom_count: int = 128,
    training_tiles_per_family: int = 256,
    terms: int = 2,
    residual_keep: int = 8,
    samples_per_family: int = 16,
    include_all_plan_tasks: bool = False,
) -> dict[str, Any]:
    """Fit one shared dictionary and map stratified real samples per Kimi operation family."""
    plan, task_map = _load_plan(plan_path)
    assignments = _worker_assignments(plan)
    if int(plan["worker_count"]) != 20:
        raise RealSampleAtomMapError("the pinned real-Kimi sample run must contain 20 workers")
    if target_task_id not in task_map:
        raise RealSampleAtomMapError(f"target sample task is absent: {target_task_id}")
    if type(samples_per_family) is not int or not 1 <= samples_per_family <= 256:
        raise RealSampleAtomMapError("samples_per_family must be in 1..256")

    selected_task_ids = {target_task_id}
    if include_all_plan_tasks:
        selected_task_ids.update(str(task["task_id"]) for task in plan["tasks"])
    families = sorted({
        str(task.get("operation_family", "unknown")) for task in plan["tasks"]
    })
    family_sample_counts = {}
    for family in families:
        candidates = sorted(
            (
                task for task in plan["tasks"]
                if str(task.get("operation_family", "unknown")) == family
            ),
            key=lambda item: str(item["task_id"]),
        )
        if not candidates:
            continue
        take = min(samples_per_family, len(candidates))
        indices = np.linspace(0, len(candidates) - 1, num=take, dtype=np.int64)
        chosen = {str(candidates[int(index)]["task_id"]) for index in indices}
        family_sample_counts[family] = len(chosen)
        selected_task_ids.update(chosen)

    seen: set[str] = set()
    training: dict[str, list[tuple[str, np.ndarray]]] = defaultdict(list)
    selected_samples: dict[str, tuple[dict[str, Any], dict[str, Any], np.ndarray]] = {}
    total_source_bytes = 0
    total_decoded_bytes = 0
    worker_reports = []

    for worker_id in range(20):
        expected_name = f"neurocore-kimi-family-samples-worker-{worker_id}.zip"
        candidates = list(Path(worker_dir).rglob(expected_name))
        if len(candidates) != 1:
            raise RealSampleAtomMapError(
                f"worker {worker_id}: expected exactly one {expected_name}, found {len(candidates)}"
            )
        manifest, decoded_blob = _read_worker_archive(candidates[0])
        if (
            manifest.get("schema") != WORKER_SCHEMA
            or manifest.get("status") != WORKER_STATUS
            or int(manifest.get("worker_id", -1)) != worker_id
            or manifest.get("model_id") != MODEL_ID
            or manifest.get("revision") != REVISION
            or manifest.get("plan_sha256") != plan.get("plan_sha256")
            or manifest.get("index_sha256") != plan.get("index_sha256")
        ):
            raise RealSampleAtomMapError(f"worker {worker_id}: manifest identity/status mismatch")
        if len(decoded_blob) != int(manifest.get("decoded_fp32_bytes", -1)):
            raise RealSampleAtomMapError(f"worker {worker_id}: decoded stream length mismatch")
        records = manifest.get("records")
        if not isinstance(records, list):
            raise RealSampleAtomMapError(f"worker {worker_id}: missing record list")
        assigned = assignments[worker_id]
        actual_ids = {str(record.get("task_id", "")) for record in records}
        if actual_ids != assigned or len(actual_ids) != len(records):
            raise RealSampleAtomMapError(f"worker {worker_id}: task assignment mismatch")
        worker_reports.append({
            "worker_id": worker_id,
            "task_count": len(records),
            "decoded_fp32_bytes": len(decoded_blob),
            "source_bytes_fetched_in_original_worker": int(
                manifest.get("source_bytes_fetched", 0)
            ),
            "artifact_bytes": candidates[0].stat().st_size,
        })
        total_source_bytes += int(manifest.get("source_bytes_fetched", 0))
        total_decoded_bytes += len(decoded_blob)

        for record in records:
            task_id = str(record["task_id"])
            if task_id in seen or task_id not in task_map:
                raise RealSampleAtomMapError(f"duplicate or unknown sample task: {task_id}")
            seen.add(task_id)
            task = task_map[task_id]
            if record.get("sample_kind") != task.get("sample_kind"):
                raise RealSampleAtomMapError(f"{task_id}: sample-kind mismatch")
            start_offset = int(record.get("decoded_offset", -1))
            size = int(record.get("decoded_bytes", -1))
            end_offset = start_offset + size
            if start_offset < 0 or size < 0 or end_offset > len(decoded_blob):
                raise RealSampleAtomMapError(f"{task_id}: decoded byte range is outside worker payload")
            sample_bytes = decoded_blob[start_offset:end_offset]
            if len(sample_bytes) != size or _sha(sample_bytes) != record.get("decoded_sha256"):
                raise RealSampleAtomMapError(f"{task_id}: decoded sample SHA-256 mismatch")
            values = np.frombuffer(sample_bytes, dtype="<f4")
            if (
                len(values) != int(record.get("sample_values", -1))
                or not np.isfinite(values).all()
            ):
                raise RealSampleAtomMapError(f"{task_id}: decoded sample values are invalid")

            usable = (len(values) // ATOM_DIM) * ATOM_DIM
            if usable >= ATOM_DIM:
                tiles = values[:usable].reshape(-1, ATOM_DIM)
                tile_count = len(tiles)
                chosen = np.linspace(
                    0, tile_count - 1, num=min(4, tile_count), dtype=np.int64
                )
                family = str(record.get("operation_family", "unknown"))
                for tile_index in chosen:
                    key = _sha(f"{family}|{task_id}|{int(tile_index)}".encode("utf-8"))
                    training[family].append((key, tiles[int(tile_index)].copy()))

            if task_id in selected_task_ids:
                selected_samples[task_id] = (
                    dict(record), dict(task), values.astype(np.float32, copy=True)
                )

    expected_ids = set(task_map)
    if seen != expected_ids:
        raise RealSampleAtomMapError(
            f"20-worker task coverage mismatch: missing={len(expected_ids-seen)}, "
            f"extra={len(seen-expected_ids)}"
        )
    if len(seen) != int(plan["task_count"]):
        raise RealSampleAtomMapError("verified sample count differs from plan")
    if total_source_bytes != int(plan.get("sample_storage_bytes", -1)):
        raise RealSampleAtomMapError("worker source byte totals do not reconcile with plan")
    if total_decoded_bytes != int(plan.get("sample_decoded_fp32_bytes", -1)):
        raise RealSampleAtomMapError("worker decoded byte totals do not reconcile with plan")
    if set(selected_samples) != selected_task_ids:
        missing = sorted(selected_task_ids - set(selected_samples))
        raise RealSampleAtomMapError(f"selected family sample records are missing: {missing}")

    training_matrix, family_tile_counts = _balanced_training_tiles(
        training, training_tiles_per_family
    )
    if len(training_matrix) < atom_count:
        raise RealSampleAtomMapError(
            f"only {len(training_matrix)} balanced tiles for {atom_count} requested atoms"
        )
    atoms = fit_spherical_kmeans(
        training_matrix, atom_count=atom_count, iterations=4, seed=20261230
    )

    tensor_sources: dict[str, tuple[list[float], tuple[int, ...]]] = {}
    tensor_task_metadata: dict[str, dict[str, Any]] = {}
    originals: dict[str, list[float]] = {}
    for task_id in sorted(selected_samples):
        record, task, values = selected_samples[task_id]
        family = str(record.get("operation_family", "unknown"))
        if record.get("sample_kind") == "mxfp4":
            rows = int(task.get("rows", 0))
            if rows < 1 or len(values) % rows:
                raise RealSampleAtomMapError(f"{task_id}: invalid MXFP4 sample row geometry")
            columns = len(values) // rows
            if columns < ATOM_DIM:
                raise RealSampleAtomMapError(f"{task_id}: MXFP4 sample row is too short")
            row_start = int(task.get("row_start", 0))
            tensor_name = str(record["tensor_key"]) + f"::sample_rows_{row_start}_{rows}"
            tensor_shape = (rows, columns)
        else:
            native_shape = task.get("stored_shape")
            selected_rows = int(task.get("selected_rows", 1))
            if isinstance(native_shape, list) and len(native_shape) > 1:
                columns = int(native_shape[-1])
                if selected_rows > 1:
                    row_start = int(task.get("selected_row_index", 0))
                    tensor_name = (
                        str(record["tensor_key"])
                        + f"::sample_rows_{row_start}_{selected_rows}"
                    )
                    tensor_shape = (selected_rows, columns)
                else:
                    row_start = int(task.get("selected_row_index", 0))
                    tensor_name = str(record["tensor_key"]) + f"::sample_row_{row_start}"
                    tensor_shape = (len(values),)
            else:
                tensor_name = str(record["tensor_key"]) + f"::native_sample_values_{len(values)}"
                tensor_shape = (len(values),)
        if tensor_name in tensor_sources:
            raise RealSampleAtomMapError(f"duplicate mapped tensor name: {tensor_name}")
        source_values = values.tolist()
        tensor_sources[tensor_name] = (source_values, tensor_shape)
        originals[tensor_name] = source_values
        tensor_task_metadata[tensor_name] = {
            "task_id": task_id,
            "operation_family": family,
            "sample_kind": record.get("sample_kind"),
            "layer": record.get("layer_index"),
            "expert": record.get("expert_index"),
            "projection": record.get("projection"),
            "sample_values": len(values),
            "shape": list(tensor_shape),
            "sampled_row_start": task.get("row_start", task.get("selected_row_index")),
            "sampled_rows": task.get("rows", task.get("selected_rows")),
            "tensor_key": record.get("tensor_key"),
        }

    model = encode_model(
        tensor_sources,
        atoms.tolist(),
        terms=terms,
        residual_keep=residual_keep,
    )
    reconstruction = model.metrics(originals)

    output_map = Path(output_map).resolve()
    manifest_path = Path(manifest_path).resolve()
    report_path = Path(report_path).resolve()
    output_map.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    archive_stats = write_lazy_archive(
        model,
        output_map,
        compression_level=6,
        dictionary_precision="fp16",
        coefficient_precision="fp16",
    )
    lazy_archive = LazyModelAtomArchive.open(output_map)
    decoded_hashes = {
        name: _sha(lazy_archive.decode_f32_bytes(name))
        for name in sorted(tensor_sources)
    }
    generator_manifest = build_manifest(
        output_map,
        lazy_archive,
        decoded_hashes,
        source_model=MODEL_ID,
        source_revision=REVISION,
        source_checkpoint_sha256=None,
        fidelity="approximate",
        exact=False,
    )
    generator_manifest["mapping_scope"] = "stratified real sampled tensor slices per operation family"
    generator_manifest["target_task_id"] = target_task_id
    generator_manifest["samples_per_family_limit"] = samples_per_family
    generator_manifest["mapped_task_ids"] = sorted(selected_task_ids)
    generator_manifest["mapped_operation_families"] = sorted({
        metadata["operation_family"] for metadata in tensor_task_metadata.values()
    })
    generator_manifest["runtime_network_fetch"] = False
    manifest_path.write_text(
        json.dumps(generator_manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    report = {
        "schema": REPORT_SCHEMA,
        "status": "PASS_REAL_KIMI_MULTI_FAMILY_NCBAF3_MAP_BUILT",
        "source_model": MODEL_ID,
        "source_revision": REVISION,
        "source_worker_artifact_run_id": 52480991765,
        "source_worker_count": 20,
        "verified_worker_task_count": len(seen),
        "verified_decoded_reference_bytes": total_decoded_bytes,
        "original_worker_source_bytes_fetched_before_this_build": total_source_bytes,
        "network_access_during_this_map_build": False,
        "network_fetch_during_runtime": False,
        "runtime_requires_worker_artifacts": False,
        "runtime_requires_original_checkpoint": False,
        "target_task_id": target_task_id,
        "mapped_tensor_count": len(tensor_sources),
        "samples_per_family_limit": samples_per_family,
        "include_all_plan_tasks": include_all_plan_tasks,
        "selected_task_counts_by_family": family_sample_counts,
        "mapped_task_ids": sorted(selected_task_ids),
        "mapped_operation_families": sorted({
            metadata["operation_family"] for metadata in tensor_task_metadata.values()
        }),
        "mapped_tensors": tensor_task_metadata,
        "global_dictionary": {
            "atom_dim": ATOM_DIM,
            "atom_count": len(model.atoms),
            "training_families": family_tile_counts,
            "training_tiles": int(len(training_matrix)),
            "terms_per_tile": terms,
            "residual_keep": residual_keep,
            "dictionary_precision": archive_stats["dictionary_precision"],
            "coefficient_precision": archive_stats["coefficient_precision"],
            "unique_canonical_atoms": archive_stats["dictionary_stored_atoms"],
        },
        "reconstruction_metrics": reconstruction,
        "map_archive_bytes": output_map.stat().st_size,
        "map_archive_sha256": _sha(output_map.read_bytes()),
        "archive_format": archive_stats["format"],
        "complete_target_tensor_mapped": False,
        "complete_model_weights_mapped": False,
        "full_model_inference_ready": False,
        "fidelity": "approximate",
        "worker_artifacts": worker_reports,
    }
    report_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return report

def verify_map_only_cpu(
    archive_path: Path,
    manifest_path: Path,
    report_path: Path,
) -> dict[str, Any]:
    """Run CPU probes for every mapped sample using only NCBAF3 + manifest."""
    archive_path = Path(archive_path).resolve()
    manifest_path = Path(manifest_path).resolve()
    report_path = Path(report_path).resolve()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    generator = InternalWeightGenerator(
        archive_path, manifest_path, cache_bytes=8 * 1024 * 1024
    )
    runtime = OfflineAtomTensorRuntime(generator)
    output_digest = hashlib.sha256()
    tensor_probes = []
    for tensor_name in generator.tensor_names():
        shape = list(generator.tensor_shape(tensor_name))
        if len(shape) == 2:
            rows, columns = shape
            vector = [
                math.sin((index + 1) * 0.0017) + 0.25 * math.cos((index + 1) * 0.0009)
                for index in range(columns)
            ]
            output = runtime.native_matvec(tensor_name, vector)
            if len(output) != rows:
                raise RealSampleAtomMapError(f"{tensor_name}: matvec output width mismatch")
            output_bytes = b"".join(struct.pack("<f", float(value)) for value in output)
            operation = "matvec"
        elif len(shape) == 1:
            values = runtime.native_vector(tensor_name)
            probe = [
                math.cos((index + 1) * 0.0013) - 0.125 * math.sin((index + 1) * 0.0007)
                for index in range(len(values))
            ]
            scalar = math.fsum(left * right for left, right in zip(values, probe))
            if not math.isfinite(scalar):
                raise RealSampleAtomMapError(f"{tensor_name}: vector dot product is non-finite")
            output_bytes = struct.pack("<d", scalar)
            operation = "dot"
        else:
            raise RealSampleAtomMapError(f"{tensor_name}: unsupported mapped rank {len(shape)}")
        output_digest.update(tensor_name.encode("utf-8"))
        output_digest.update(output_bytes)
        tensor_probes.append({
            "tensor_name": tensor_name,
            "shape": shape,
            "operation": operation,
            "output_sha256": _sha(output_bytes),
        })
        generator.release_tensor(tensor_name)

    runtime_stats = runtime.stats()
    if (
        not tensor_probes
        or len(tensor_probes) != len(generator.tensor_names())
        or runtime_stats["network_fetch_during_generation"] is not False
        or runtime_stats["original_checkpoint_required_at_runtime"] is not False
        or runtime_stats["decoded_weights_written_to_disk"] is not False
    ):
        raise RealSampleAtomMapError("multi-family map-only CPU runtime verification failed")
    report["map_only_runtime"] = {
        "status": "PASS_REAL_SAMPLE_MULTI_FAMILY_MAP_ONLY_CPU",
        "input_vectors_kind": "deterministic probes, not model hidden states",
        "mapped_tensor_count_tested": len(tensor_probes),
        "tensor_probes": tensor_probes,
        "combined_output_sha256": output_digest.hexdigest(),
        "runtime_stats": runtime_stats,
        "worker_artifacts_present_or_required": False,
        "original_checkpoint_present_or_required": False,
        "network_calls_during_runtime": 0,
    }
    report["status"] = "PASS_REAL_KIMI_MULTI_FAMILY_NCBAF3_MAP_ONLY_CPU"
    report_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return report

def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build", help="fit a global atom bank from saved real-Kimi samples")
    build.add_argument("--plan", type=Path, required=True)
    build.add_argument("--worker-dir", type=Path, required=True)
    build.add_argument("--output-map", type=Path, required=True)
    build.add_argument("--manifest", type=Path, required=True)
    build.add_argument("--report", type=Path, required=True)
    build.add_argument("--target-task-id", default="M:L001-E511-w3")
    build.add_argument("--atom-count", type=int, default=128)
    build.add_argument("--training-tiles-per-family", type=int, default=256)
    build.add_argument("--terms", type=int, default=4)
    build.add_argument("--residual-keep", type=int, default=16)
    build.add_argument("--samples-per-family", type=int, default=16)
    build.add_argument("--include-all-plan-tasks", action="store_true",
                       help="map every task in the plan, including aligned MoE groups")
    verify = sub.add_parser("verify", help="run map-only CPU matvec after source artifacts are removed")
    verify.add_argument("--archive", type=Path, required=True)
    verify.add_argument("--manifest", type=Path, required=True)
    verify.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()

    if args.command == "build":
        report = build_real_sampled_map(
            args.plan, args.worker_dir, args.output_map, args.manifest, args.report,
            target_task_id=args.target_task_id,
            atom_count=args.atom_count,
            training_tiles_per_family=args.training_tiles_per_family,
            terms=args.terms,
            residual_keep=args.residual_keep,
            samples_per_family=args.samples_per_family,
            include_all_plan_tasks=args.include_all_plan_tasks,
        )
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        report = verify_map_only_cpu(args.archive, args.manifest, args.report)
        print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
