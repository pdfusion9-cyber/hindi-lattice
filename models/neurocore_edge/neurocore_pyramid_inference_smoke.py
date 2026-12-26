#!/usr/bin/env python3
"""Real-weight sampled-tensor inference smoke test using the global ID pyramid.

This is a sampled linear-projection test, not full transformer generation:
the source run intentionally contains four-row slices of selected W1/W2/W3
weights rather than a complete model checkpoint.
"""
from __future__ import annotations

import argparse
import json
import math
import struct
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

from canonical_pyramid_sample_shards import (
    _atom_decoder as decode_atom_payload,
    _read_worker_pyramid,
)

MODEL_ID = "moonshotai/Kimi-K3.1-Pro"
REVISION = "c51ef0766d2cef8b78c972f97710245f9866c939"
ATOM_WIDTH = 32


class InferenceSmokeError(ValueError):
    """Invalid sample/pyramid or sampled forward projection."""


def _load_sample(path: Path) -> tuple[dict[str, Any], bytes]:
    try:
        with zipfile.ZipFile(path) as archive:
            manifest = json.loads(archive.read("manifest.json").decode("utf-8"))
            raw = archive.read("decoded_samples.f32")
    except (OSError, KeyError, zipfile.BadZipFile, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise InferenceSmokeError(f"invalid decoded sample shard: {path}") from exc
    if manifest.get("schema") != "neurocore.kimi.decoded_weight_sample_shard.v1":
        raise InferenceSmokeError(f"{path}: unexpected sample schema")
    if manifest.get("status") != "REAL_MXFP4_WEIGHT_SAMPLES_DECODED":
        raise InferenceSmokeError(f"{path}: sample was not decoded from the real MXFP4 checkpoint")
    if manifest.get("model_id") != MODEL_ID or manifest.get("revision") != REVISION:
        raise InferenceSmokeError(f"{path}: sample does not match pinned checkpoint")
    if int(manifest.get("decoded_fp32_bytes", -1)) != len(raw):
        raise InferenceSmokeError(f"{path}: decoded byte count mismatch")
    if manifest.get("safety", {}).get("source_checkpoint_modified") is not False:
        raise InferenceSmokeError(f"{path}: source checkpoint safety flag is invalid")
    return manifest, raw


def _tensor_nodes(graph) -> dict[str, dict[str, Any]]:
    roots = [node_id for node_id, node in graph._nodes.items() if node.kind == "model_root"]
    if len(roots) != 1:
        raise InferenceSmokeError("pyramid must contain exactly one model root")
    root = graph.get_node(roots[0])
    sections = [item for item in root["children"] if item["role"] == "section"]
    if len(sections) != 1:
        raise InferenceSmokeError("worker root must have exactly one section")
    section = graph.get_node(sections[0]["child_id"])
    result: dict[str, dict[str, Any]] = {}
    for layer_ref in section["children"]:
        if layer_ref["role"] != "layer":
            raise InferenceSmokeError("section contains a non-layer child")
        layer = graph.get_node(layer_ref["child_id"])
        for tensor_ref in layer["children"]:
            if tensor_ref["role"] != "tensor":
                raise InferenceSmokeError("layer contains a non-tensor child")
            tensor = graph.get_node(tensor_ref["child_id"])
            task_id = tensor["payload"].get("task_id")
            if not isinstance(task_id, str) or not task_id:
                raise InferenceSmokeError("tensor node has no task ID")
            if task_id in result:
                raise InferenceSmokeError(f"duplicate tensor task in pyramid: {task_id}")
            result[task_id] = tensor
    return result


def run_smoke(pyramid_dir: Path, sample_dir: Path, output_path: Path, expected_workers: int = 20) -> dict[str, Any]:
    pyramid_paths = sorted(Path(pyramid_dir).rglob("pyramid-worker-*.zip"))
    sample_paths = sorted(Path(sample_dir).rglob("sample-worker-*.zip"))
    if len(pyramid_paths) != expected_workers or len(sample_paths) != expected_workers:
        raise InferenceSmokeError(
            f"expected {expected_workers} pyramid/sample archives; "
            f"found {len(pyramid_paths)}/{len(sample_paths)}"
        )

    samples: dict[int, tuple[dict[str, Any], bytes]] = {}
    for path in sample_paths:
        manifest, raw = _load_sample(path)
        worker_id = int(manifest.get("worker_id", -1))
        if worker_id in samples or not 0 <= worker_id < expected_workers:
            raise InferenceSmokeError(f"duplicate or invalid sample worker ID: {worker_id}")
        samples[worker_id] = (manifest, raw)
    if sorted(samples) != list(range(expected_workers)):
        raise InferenceSmokeError("sample worker IDs are incomplete")

    total_tasks = 0
    total_values = 0
    total_source_bytes = 0
    total_projection_ops = 0
    max_abs_output = 0.0
    worker_reports = []
    seen_tasks: set[str] = set()
    plan_hashes: set[str] = set()
    start_all = time.perf_counter()

    for path in pyramid_paths:
        worker_report, graph = _read_worker_pyramid(path)
        worker_id = int(worker_report.get("worker_id", -1))
        if worker_id not in samples:
            raise InferenceSmokeError(f"pyramid worker {worker_id} has no corresponding source sample")
        manifest, decoded_stream = samples[worker_id]
        if worker_report.get("worker_count") != expected_workers:
            raise InferenceSmokeError(f"worker {worker_id}: pyramid worker count mismatch")
        if worker_report.get("plan_sha256") != manifest.get("plan_sha256"):
            raise InferenceSmokeError(f"worker {worker_id}: plan hash differs across sample and pyramid")
        plan_hashes.add(str(manifest["plan_sha256"]))

        graph_tensors = _tensor_nodes(graph)
        source_records = manifest.get("records")
        if not isinstance(source_records, list):
            raise InferenceSmokeError(f"worker {worker_id}: source records missing")
        record_map = {record.get("task_id"): record for record in source_records}
        if len(record_map) != len(source_records) or set(record_map) != set(graph_tensors):
            raise InferenceSmokeError(f"worker {worker_id}: task IDs differ between sample and pyramid")

        worker_task_count = 0
        for task_id in sorted(graph_tensors):
            if task_id in seen_tasks:
                raise InferenceSmokeError(f"duplicate global sample task: {task_id}")
            seen_tasks.add(task_id)
            record = record_map[task_id]
            tensor = graph_tensors[task_id]
            payload = tensor["payload"]
            rows = int(payload["rows"])
            row_width = int(payload["row_width"])
            if rows <= 0 or row_width <= 0 or row_width % ATOM_WIDTH:
                raise InferenceSmokeError(f"{task_id}: invalid sampled matrix dimensions")
            tile_refs = sorted(
                (item for item in tensor["children"] if item["role"] == "tile"),
                key=lambda item: int(item["slot"]),
            )
            expected_tiles = rows * (row_width // ATOM_WIDTH)
            if len(tile_refs) != expected_tiles:
                raise InferenceSmokeError(f"{task_id}: tile reference count does not match matrix shape")

            reconstructed = bytearray()
            for tile_ref in tile_refs:
                tile_values = graph.reconstruct_tile(
                    tile_ref["child_id"],
                    payload_decoders={"atom": decode_atom_payload},
                )
                if len(tile_values) != ATOM_WIDTH or not all(math.isfinite(float(v)) for v in tile_values):
                    raise InferenceSmokeError(f"{task_id}: pyramid produced an invalid tile")
                reconstructed.extend(struct.pack("<32f", *tile_values))

            offset = int(record["decoded_offset"])
            byte_count = int(record["decoded_bytes"])
            source_slice = decoded_stream[offset:offset + byte_count]
            if len(source_slice) != byte_count or len(reconstructed) != byte_count:
                raise InferenceSmokeError(f"{task_id}: reconstructed/source sample byte counts mismatch")
            if bytes(reconstructed) != source_slice:
                raise InferenceSmokeError(f"{task_id}: pyramid reconstruction is not bit-exact to decoded source")

            matrix = np.frombuffer(reconstructed, dtype="<f4").reshape(rows, row_width)
            reference = np.frombuffer(source_slice, dtype="<f4").reshape(rows, row_width)
            activation = np.sin(
                np.arange(row_width, dtype=np.float32) * np.float32(0.013)
                + np.float32(worker_id * 0.17)
            )
            output = matrix @ activation
            reference_output = reference @ activation
            if not np.isfinite(output).all():
                raise InferenceSmokeError(f"{task_id}: sampled forward projection produced non-finite output")
            if not np.array_equal(output, reference_output):
                diff = float(np.max(np.abs(output - reference_output)))
                raise InferenceSmokeError(f"{task_id}: forward projection differs from source (max_abs_diff={diff})")
            if output.size:
                max_abs_output = max(max_abs_output, float(np.max(np.abs(output))))
            total_tasks += 1
            total_values += rows * row_width
            total_source_bytes += byte_count
            total_projection_ops += 2 * rows * row_width
            worker_task_count += 1

        worker_reports.append({
            "worker_id": worker_id,
            "task_count": worker_task_count,
            "graph_node_count": graph.node_count,
            "status": "PASS",
        })

    if len(plan_hashes) != 1 or total_tasks == 0:
        raise InferenceSmokeError("sample shards do not share one plan or contain no tasks")

    elapsed = max(time.perf_counter() - start_all, 1e-9)
    report = {
        "schema": "neurocore.sampled_weight_inference_smoke.v1",
        "status": "PASS_SAMPLED_WEIGHT_MATRIX_VECTOR_INFERENCE",
        "model_id": MODEL_ID,
        "revision": REVISION,
        "plan_sha256": next(iter(plan_hashes)),
        "workers_expected": expected_workers,
        "workers_verified": len(worker_reports),
        "sampled_tensor_count": total_tasks,
        "sampled_values_reconstructed": total_values,
        "decoded_source_bytes_verified": total_source_bytes,
        "matrix_vector_multiply_operations_estimate": total_projection_ops,
        "max_abs_projection_output": max_abs_output,
        "elapsed_seconds": round(elapsed, 4),
        "sampled_projection_values_per_second": round(total_values / elapsed, 3),
        "projection_parity": "BIT_EXACT",
        "training_performed": False,
        "full_model_weights_loaded": False,
        "full_autoregressive_language_generation": False,
        "scope": (
            "Real MXFP4-derived W1/W2/W3 sampled tensor rows reconstructed from the "
            "20-worker canonical ID pyramid and consumed by matrix-vector forward projections. "
            "This is a sampled-weight inference-kernel smoke test, not full transformer inference."
        ),
        "ten_thousand_x_goal_proven": False,
        "worker_reports": sorted(worker_reports, key=lambda item: item["worker_id"]),
    }
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pyramid-dir", type=Path, required=True)
    parser.add_argument("--sample-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-workers", type=int, default=20)
    args = parser.parse_args()
    print(json.dumps(run_smoke(args.pyramid_dir, args.sample_dir, args.output, args.expected_workers),
                     indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
