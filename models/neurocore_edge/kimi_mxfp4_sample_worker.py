#!/usr/bin/env python3
"""Fetch and decode assigned real MXFP4 sample rows from a pinned Kimi checkpoint.

Each runner downloads only the planned packed-weight and scale byte ranges.
It emits decoded FP32 sample rows with source hashes and an auditable manifest.
No full shard is downloaded and the source checkpoint is never modified.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import tempfile
import zipfile
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_url

from kimi_live_checkpoint_probe import MODEL_ID, REVISION, request_range
from kimi_mxfp4_decoder import decode_mxfp4_group


class WeightSampleError(ValueError):
    """Invalid sampling plan, source range, or decoded MXFP4 sample."""


def decode_sample_rows(
    packed: bytes,
    scales: bytes,
    packed_row_bytes: int,
    scale_row_bytes: int,
) -> bytes:
    """Decode contiguous complete MXFP4 rows into little-endian FP32 bytes."""
    if (type(packed_row_bytes) is not int or packed_row_bytes < 16
            or type(scale_row_bytes) is not int or scale_row_bytes < 1):
        raise WeightSampleError("invalid packed/scale row widths")
    if packed_row_bytes * 2 != scale_row_bytes * 32:
        raise WeightSampleError("packed and scale row widths do not describe the same MXFP4 row")
    if len(packed) % packed_row_bytes or len(scales) % scale_row_bytes:
        raise WeightSampleError("sample payload ends in a partial row")
    packed_rows = len(packed) // packed_row_bytes
    scale_rows = len(scales) // scale_row_bytes
    if packed_rows != scale_rows:
        raise WeightSampleError("packed and scale sample row counts differ")

    output = bytearray()
    groups_per_row = scale_row_bytes
    for row in range(packed_rows):
        packed_start = row * packed_row_bytes
        scale_start = row * scale_row_bytes
        packed_row = packed[packed_start:packed_start + packed_row_bytes]
        scale_row = scales[scale_start:scale_start + scale_row_bytes]
        for group_index, scale_code in enumerate(scale_row):
            group_start = group_index * 16
            values = decode_mxfp4_group(packed_row[group_start:group_start + 16], scale_code)
            output.extend(struct.pack("<32f", *values))
    expected = packed_rows * packed_row_bytes * 2 * 4
    if len(output) != expected:
        raise WeightSampleError("decoded MXFP4 byte count does not reconcile")
    return bytes(output)


def _validate_plan(plan: dict[str, Any], worker_id: int) -> list[dict[str, Any]]:
    if plan.get("schema") != "neurocore.kimi.full_weight_sampling_plan.v1":
        raise WeightSampleError("unsupported full-weight sampling plan")
    if plan.get("status") != "SAMPLE_PLAN_ONLY_NO_WEIGHT_COMPRESSION":
        raise WeightSampleError("sampling plan status is invalid")
    if plan.get("model_id") != MODEL_ID or plan.get("revision") != REVISION:
        raise WeightSampleError("sampling plan model/revision does not match pinned checkpoint")
    without_digest = dict(plan)
    expected_digest = without_digest.pop("plan_sha256", None)
    actual_digest = hashlib.sha256(
        json.dumps(without_digest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    if expected_digest != actual_digest:
        raise WeightSampleError("sampling plan SHA-256 mismatch")

    assignments = plan.get("sampling", {}).get("worker_assignments")
    tasks = plan.get("sampling", {}).get("tasks")
    if (not isinstance(assignments, list) or not isinstance(tasks, list)
            or not 0 <= worker_id < len(assignments)):
        raise WeightSampleError("worker assignment/task inventory is invalid")
    task_map = {item["task_id"]: item for item in tasks}
    if len(task_map) != len(tasks):
        raise WeightSampleError("sampling plan contains duplicate task IDs")
    selected_ids = assignments[worker_id].get("task_ids")
    if not isinstance(selected_ids, list) or len(selected_ids) != len(set(selected_ids)):
        raise WeightSampleError("worker task list is invalid")
    missing = sorted(set(selected_ids) - set(task_map))
    if missing:
        raise WeightSampleError(f"worker task list references missing tasks: {missing[:5]}")
    return [task_map[task_id] for task_id in sorted(selected_ids)]


def run_worker(
    plan_path: Path,
    output_path: Path,
    worker_id: int,
    token: str | None = None,
) -> dict[str, Any]:
    plan = json.loads(Path(plan_path).read_text(encoding="utf-8"))
    selected = _validate_plan(plan, worker_id)
    if not selected:
        raise WeightSampleError(f"worker {worker_id} has no sample tasks")

    # The plan was created from the pinned, fully validated checkpoint inventory.
    # Every ranged URL below includes the immutable revision and each response is
    # checked against the exact byte range/total size. Do not issue one model_info
    # API call per worker: the 20-way fan-out caused Hugging Face HTTP 429 limits.

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_records = []
    source_bytes = 0
    decoded_bytes = 0
    cursor = 0
    packed_file = tempfile.NamedTemporaryFile(prefix="neurocore-samples-", suffix=".bin", delete=False)
    packed_path = Path(packed_file.name)
    try:
        with packed_file:
            for task in selected:
                task_id = task["task_id"]
                packed_url = hf_hub_url(MODEL_ID, task["packed_shard"], revision=REVISION)
                scale_url = hf_hub_url(MODEL_ID, task["scale_shard"], revision=REVISION)
                packed, packed_total = request_range(
                    packed_url, int(task["packed_range_start"]),
                    int(task["packed_range_end"]), token,
                )
                scales, scale_total = request_range(
                    scale_url, int(task["scale_range_start"]),
                    int(task["scale_range_end"]), token,
                )
                packed_size_expected = int(task["packed_range_end"]) - int(task["packed_range_start"]) + 1
                scale_size_expected = int(task["scale_range_end"]) - int(task["scale_range_start"]) + 1
                if len(packed) != packed_size_expected or len(scales) != scale_size_expected:
                    raise WeightSampleError(f"{task_id}: source range byte count mismatch")
                if packed_total < int(task["packed_range_end"]) + 1 or scale_total < int(task["scale_range_end"]) + 1:
                    raise WeightSampleError(f"{task_id}: source range exceeds shard size")

                decoded = decode_sample_rows(
                    packed, scales, int(task["packed_row_bytes"]), int(task["scale_row_bytes"])
                )
                packed_file.write(decoded)
                manifest_records.append({
                    "task_id": task_id,
                    "layer": int(task["layer"]),
                    "expert": int(task["expert"]),
                    "projection": task["projection"],
                    "packed_key": task["packed_key"],
                    "scale_key": task["scale_key"],
                    "packed_shard": task["packed_shard"],
                    "scale_shard": task["scale_shard"],
                    "row_start": int(task["row_start"]),
                    "rows": int(task["sample_rows"]),
                    "values": len(decoded) // 4,
                    "packed_source_bytes": len(packed),
                    "scale_source_bytes": len(scales),
                    "packed_sha256": hashlib.sha256(packed).hexdigest(),
                    "scale_sha256": hashlib.sha256(scales).hexdigest(),
                    "decoded_offset": cursor,
                    "decoded_bytes": len(decoded),
                    "decoded_sha256": hashlib.sha256(decoded).hexdigest(),
                })
                source_bytes += len(packed) + len(scales)
                decoded_bytes += len(decoded)
                cursor += len(decoded)
            packed_file.flush()
            os.fsync(packed_file.fileno())

        manifest = {
            "schema": "neurocore.kimi.decoded_weight_sample_shard.v1",
            "status": "REAL_MXFP4_WEIGHT_SAMPLES_DECODED",
            "model_id": MODEL_ID,
            "revision": REVISION,
            "plan_sha256": plan["plan_sha256"],
            "worker_id": worker_id,
            "worker_count": len(plan["sampling"]["worker_assignments"]),
            "task_count": len(manifest_records),
            "source_bytes_fetched": source_bytes,
            "decoded_fp32_bytes": decoded_bytes,
            "records": manifest_records,
            "safety": {
                "complete_source_shards_downloaded": False,
                "source_checkpoint_modified": False,
                "remote_model_code_executed": False,
                "model_weights_retrained": False,
                "sampled_tensor_weights_recompressed": False,
            },
        }
        with zipfile.ZipFile(output_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
            archive.write(packed_path, arcname="decoded_samples.f32")
            archive.writestr("manifest.json", json.dumps(manifest, sort_keys=True, indent=2) + "\n")
    finally:
        packed_path.unlink(missing_ok=True)

    report = {
        "status": manifest["status"],
        "worker_id": worker_id,
        "task_count": len(manifest_records),
        "source_bytes_fetched": source_bytes,
        "decoded_fp32_bytes": decoded_bytes,
        "artifact_bytes": output_path.stat().st_size,
        "artifact": str(output_path),
        "plan_sha256": plan["plan_sha256"],
    }
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--worker-id", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--token", default=os.environ.get("HF_TOKEN"))
    args = parser.parse_args()
    report = run_worker(args.plan, args.output, args.worker_id, args.token)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
