#!/usr/bin/env python3
"""Build and verify an exact NCATM map from real Kimi source-weight sample ranges.

The worker artifact contains a manifest plus decoded reference samples. This
builder re-fetches each original Safetensors range at the pinned immutable
revision, verifies the recorded SHA-256, stores the original native/MXFP4 bytes
in the global canonical atom map, then extracts them map-only and checks every
digest. MXFP4 samples are dequantized again and compared with the worker's
decoded FP32 reference bytes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_url

from kimi_live_checkpoint_probe import MODEL_ID, REVISION, request_range
from kimi_mxfp4_sample_worker import decode_sample_rows
from neurocore_exact_parameter_map import (
    SOURCE_SCHEMA, ExactParameterMap, build_archive,
)

DTYPE_BYTES = {
    "BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1,
    "U16": 2, "I16": 2, "F16": 2, "BF16": 2,
    "U32": 4, "I32": 4, "F32": 4, "U64": 8, "I64": 8, "F64": 8,
}


class RealSampleMapError(RuntimeError):
    """Source range, archive, or map-only reconstruction mismatch."""


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _range_request(shard: str, start: int, end: int, token: str | None) -> bytes:
    url = hf_hub_url(MODEL_ID, shard, revision=REVISION)
    data, _ = request_range(url, start, end, token)
    if len(data) != end - start + 1:
        raise RealSampleMapError(f"{shard}: source range length mismatch")
    return data


def _download_one(record: dict[str, Any], task: dict[str, Any], token: str | None) -> dict[str, bytes]:
    kind = record.get("sample_kind")
    source = record.get("source_range")
    hashes = record.get("source_hashes")
    if not isinstance(source, dict) or not isinstance(hashes, dict):
        raise RealSampleMapError("sample record is missing source range/hash metadata")
    if kind == "native":
        if (source.get("shard") != task.get("source_shard")
                or int(source["start"]) != int(task["range_start"])
                or int(source["end_inclusive"]) != int(task["range_end"])):
            raise RealSampleMapError(f"{record.get('task_id')}: native range differs from signed plan")
        raw = _range_request(
            source["shard"], int(source["start"]), int(source["end_inclusive"]), token
        )
        expected = hashes.get("native_range_sha256")
        if sha256(raw) != expected:
            raise RealSampleMapError(f"{record.get('task_id')}: native source SHA-256 mismatch")
        dtype = record.get("stored_dtype")
        width = DTYPE_BYTES.get(dtype)
        if not width or len(raw) % width:
            raise RealSampleMapError(f"{record.get('task_id')}: native dtype/range alignment error")
        if len(raw) // width != int(record["sample_values"]):
            raise RealSampleMapError(f"{record.get('task_id')}: native element count mismatch")
        if dtype == "F32":
            decoded = raw
        elif dtype == "BF16":
            import struct
            decoded_buf = bytearray()
            for offset in range(0, len(raw), 2):
                bits = int.from_bytes(raw[offset:offset + 2], "little") << 16
                decoded_buf.extend(struct.pack("<f", struct.unpack("<f", struct.pack("<I", bits))[0]))
            decoded = bytes(decoded_buf)
        else:
            raise RealSampleMapError(f"{record.get('task_id')}: unsupported native sample dtype {dtype!r}")
        if len(decoded) != int(record["decoded_bytes"]) or sha256(decoded) != record["decoded_sha256"]:
            raise RealSampleMapError(f"{record.get('task_id')}: native decode/reference mismatch")
        return {"native": raw, "decoded": decoded}

    if kind == "mxfp4":
        expected_ranges = (
            (source.get("packed_shard"), task.get("packed_shard")),
            (int(source["packed_start"]), int(task["packed_range_start"])),
            (int(source["packed_end_inclusive"]), int(task["packed_range_end"])),
            (source.get("scale_shard"), task.get("scale_shard")),
            (int(source["scale_start"]), int(task["scale_range_start"])),
            (int(source["scale_end_inclusive"]), int(task["scale_range_end"])),
        )
        if any(left != right for left, right in expected_ranges):
            raise RealSampleMapError(f"{record.get('task_id')}: MXFP4 source ranges differ from signed plan")
        packed = _range_request(
            source["packed_shard"], int(source["packed_start"]),
            int(source["packed_end_inclusive"]), token
        )
        scales = _range_request(
            source["scale_shard"], int(source["scale_start"]),
            int(source["scale_end_inclusive"]), token
        )
        if sha256(packed) != hashes.get("packed_sha256"):
            raise RealSampleMapError(f"{record.get('task_id')}: packed MXFP4 SHA-256 mismatch")
        if sha256(scales) != hashes.get("scale_sha256"):
            raise RealSampleMapError(f"{record.get('task_id')}: E8M0 scale SHA-256 mismatch")
        rows = int(task["rows"])
        if (rows < 1 or len(packed) != rows * int(task["packed_row_bytes"])
                or len(scales) != rows * int(task["scale_row_bytes"])):
            raise RealSampleMapError(f"{record.get('task_id')}: MXFP4 row geometry mismatch")
        decoded = decode_sample_rows(
            packed, scales, int(task["packed_row_bytes"]), int(task["scale_row_bytes"])
        )
        if len(decoded) != int(record["decoded_bytes"]) or sha256(decoded) != record["decoded_sha256"]:
            raise RealSampleMapError(f"{record.get('task_id')}: source MXFP4 decode/reference mismatch")
        return {"packed": packed, "scale": scales, "decoded": decoded}

    raise RealSampleMapError(f"unsupported sample kind: {kind!r}")


def build_real_sample_map(worker_zip: Path, plan_path: Path, output_map: Path, report_path: Path, *,
                          token: str | None, atom_bytes: int = 4096,
                          concurrency: int = 8) -> dict[str, Any]:
    if type(concurrency) is not int or not 1 <= concurrency <= 16:
        raise RealSampleMapError("concurrency must be in 1..16")
    worker_zip = Path(worker_zip).resolve()
    plan = json.loads(Path(plan_path).read_text(encoding="utf-8"))
    if plan.get("schema") != "neurocore.kimi.family_wide_weight_sample_plan.v1":
        raise RealSampleMapError("unsupported family-wide sample plan")
    if plan.get("model_id") != MODEL_ID or plan.get("revision") != REVISION:
        raise RealSampleMapError("sample plan is not for the pinned Kimi revision")
    plan_without_digest = dict(plan)
    plan_digest = plan_without_digest.pop("plan_sha256", None)
    actual_plan_digest = sha256(json.dumps(
        plan_without_digest, sort_keys=True, separators=(",", ":")
    ).encode("utf-8"))
    if plan_digest != actual_plan_digest:
        raise RealSampleMapError("family-wide sample plan SHA-256 mismatch")
    task_map = {str(task["task_id"]): task for task in plan.get("tasks", [])}
    if len(task_map) != len(plan.get("tasks", [])):
        raise RealSampleMapError("family-wide sample plan has duplicate or invalid task IDs")
    with tempfile.TemporaryDirectory(prefix="ncatm-real-kimi-") as td:
        root = Path(td)
        with zipfile.ZipFile(worker_zip) as outer:
            names = set(outer.namelist())
            if not {"manifest.json"}.issubset(names):
                raise RealSampleMapError("worker zip has no manifest.json")
            manifest_bytes = outer.read("manifest.json")
            decoded_reference = outer.read("decoded_samples.f32")
        worker_manifest = json.loads(manifest_bytes)
        if worker_manifest.get("model_id") != MODEL_ID or worker_manifest.get("revision") != REVISION:
            raise RealSampleMapError("worker artifact is not the pinned Kimi revision")
        if worker_manifest.get("schema") != "neurocore.kimi.decoded_family_weight_sample_shard.v1":
            raise RealSampleMapError("worker artifact schema is not the expected family sample format")
        if worker_manifest.get("status") != "PASS_REAL_WEIGHT_FAMILY_SAMPLES_DECODED":
            raise RealSampleMapError("worker artifact status is not a verified real-weight sample")
        records = worker_manifest.get("records")
        if not isinstance(records, list) or not records:
            raise RealSampleMapError("worker artifact contains no sample records")
        if len(decoded_reference) != int(worker_manifest["decoded_fp32_bytes"]):
            raise RealSampleMapError("decoded reference file length mismatch")

        source_rows: dict[str, dict[str, Any]] = {}
        expected_decoded: dict[str, bytes] = {}
        fetch_results = []
        tasks_for_records = []
        for row in records:
            task_id = str(row.get("task_id", ""))
            task = task_map.get(task_id)
            if task is None:
                raise RealSampleMapError(f"{task_id}: task is absent from the signed sample plan")
            if task.get("sample_kind") != row.get("sample_kind"):
                raise RealSampleMapError(f"{task_id}: task sample kind differs from signed plan")
            tasks_for_records.append(task)
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            futures = [
                pool.submit(_download_one, row, task, token)
                for row, task in zip(records, tasks_for_records)
            ]
            for row, future in zip(records, futures):
                fetch_results.append(future.result())

        for row, fetched in zip(records, fetch_results):
            task_id = str(row["task_id"])
            if row["sample_kind"] == "native":
                name = str(row["tensor_key"]) + "::native_sample"
                file_path = root / "payloads" / f"{len(source_rows):04d}.bin"
                file_path.parent.mkdir(parents=True, exist_ok=True)
                raw = fetched["native"]
                file_path.write_bytes(raw)
                dtype = str(row["stored_dtype"])
                source_rows[name] = {
                    "file": str(file_path.relative_to(root)),
                    "dtype": dtype,
                    "shape": [len(raw) // DTYPE_BYTES[dtype]],
                    "role": row.get("role", "native"),
                    "layer": row.get("layer_index"),
                    "expert": row.get("expert_index"),
                }
                decoded_offset = int(row["decoded_offset"])
                decoded_bytes = int(row["decoded_bytes"])
                decoded = decoded_reference[decoded_offset:decoded_offset + decoded_bytes]
                if len(decoded) != decoded_bytes or sha256(decoded) != row["decoded_sha256"]:
                    raise RealSampleMapError(f"{task_id}: bundled decoded reference SHA-256 mismatch")
                if decoded != fetched["decoded"]:
                    raise RealSampleMapError(f"{task_id}: refetched native source does not decode identically")
                expected_decoded[task_id] = decoded
            else:
                packed_name = str(row["tensor_key"]) + "::packed_sample"
                scale_name = str(row["tensor_key"]) + "::scale_sample"
                for suffix, key, role in (
                    ("packed", packed_name, "mxfp4_packed_sample"),
                    ("scale", scale_name, "mxfp4_scale_sample"),
                ):
                    raw = fetched[suffix]
                    file_path = root / "payloads" / f"{len(source_rows):04d}.bin"
                    file_path.parent.mkdir(parents=True, exist_ok=True)
                    file_path.write_bytes(raw)
                    source_rows[key] = {
                        "file": str(file_path.relative_to(root)),
                        "dtype": "U8",
                        "shape": [len(raw)],
                        "role": role,
                        "layer": row.get("layer_index"),
                        "expert": row.get("expert_index"),
                    }
                decoded_offset = int(row["decoded_offset"])
                decoded_bytes = int(row["decoded_bytes"])
                decoded = decoded_reference[decoded_offset:decoded_offset + decoded_bytes]
                if len(decoded) != decoded_bytes or sha256(decoded) != row["decoded_sha256"]:
                    raise RealSampleMapError(f"{task_id}: bundled decoded reference SHA-256 mismatch")
                if decoded != fetched["decoded"]:
                    raise RealSampleMapError(f"{task_id}: refetched source does not decode identically")
                expected_decoded[task_id] = decoded

        source_manifest = {
            "schema": SOURCE_SCHEMA,
            "source_model": MODEL_ID,
            "source_revision": REVISION,
            "source_worker_id": worker_manifest["worker_id"],
            "source_worker_manifest_sha256": sha256(manifest_bytes),
            "tensors": source_rows,
        }
        manifest_path = root / "source-manifest.json"
        manifest_path.write_text(json.dumps(source_manifest, sort_keys=True), encoding="utf-8")
        output_map = Path(output_map).resolve()
        report_path = Path(report_path).resolve()
        output_map.parent.mkdir(parents=True, exist_ok=True)
        report_path.parent.mkdir(parents=True, exist_ok=True)

        build_report = build_archive(
            manifest_path, output_map, atom_bytes=atom_bytes, compression_level=6
        )
        reader = ExactParameterMap(output_map, cache_bytes=16 * 1024 * 1024)
        exact_tensors = 0
        exact_bytes = 0
        mxfp4_pairs = 0
        decoded_checks = 0
        with tempfile.TemporaryDirectory(prefix="ncatm-map-only-extract-") as extract_dir:
            for index, (name, record) in enumerate(sorted(source_rows.items())):
                restored = Path(extract_dir) / f"{index:05d}.bin"
                extracted = reader.extract_tensor(name, restored)
                original = (root / record["file"]).read_bytes()
                if restored.read_bytes() != original or extracted["output_sha256"] != sha256(original):
                    raise RealSampleMapError(f"{name}: map-only exact payload reconstruction failed")
                exact_tensors += 1
                exact_bytes += len(original)

            for row in records:
                if row["sample_kind"] != "mxfp4":
                    continue
                packed_name = str(row["tensor_key"]) + "::packed_sample"
                scale_name = str(row["tensor_key"]) + "::scale_sample"
                packed_file = Path(extract_dir) / "packed.bin"
                scale_file = Path(extract_dir) / "scale.bin"
                reader.extract_tensor(packed_name, packed_file)
                reader.extract_tensor(scale_name, scale_file)
                packed = packed_file.read_bytes()
                scales = scale_file.read_bytes()
                decoded = decode_sample_rows(packed, scales, len(packed), len(scales))
                expected = expected_decoded[str(row["task_id"])]
                if decoded != expected:
                    raise RealSampleMapError(f"{row['task_id']}: map-only MXFP4 dequantization mismatch")
                mxfp4_pairs += 1
                decoded_checks += 1

        report = {
            "schema": "neurocore.exact_kimi_real_sample_map_benchmark.v1",
            "status": "PASS_EXACT_REAL_SOURCE_SAMPLE_MAP",
            "source_model": MODEL_ID,
            "source_revision": REVISION,
            "source_worker_id": int(worker_manifest["worker_id"]),
            "source_worker_task_count": len(records),
            "source_worker_sample_kinds": {
                "native": sum(row["sample_kind"] == "native" for row in records),
                "mxfp4": sum(row["sample_kind"] == "mxfp4" for row in records),
            },
            "mapped_tensor_count": exact_tensors,
            "mxfp4_packed_scale_pairs": mxfp4_pairs,
            "raw_source_sample_bytes": exact_bytes,
            "decoded_mxfp4_reference_checks": decoded_checks,
            "archive_bytes": int(build_report["archive_bytes"]),
            "raw_to_archive_ratio": float(build_report["raw_to_archive_ratio"]),
            "unique_canonical_atoms": int(build_report["unique_canonical_atoms"]),
            "atom_references": int(build_report["total_atom_references"]),
            "atom_bytes": int(atom_bytes),
            "archive_sha256": build_report["archive_sha256"],
            "source_ranges_refetched_and_sha256_verified": True,
            "map_only_byte_exact_reconstruction": True,
            "mxfp4_map_only_decode_matches_worker_reference": True,
            "complete_checkpoint_map": False,
            "full_model_inference_ready": False,
        }
        report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
        return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker-zip", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output-map", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--atom-bytes", type=int, default=4096)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--token", default=os.environ.get("HF_TOKEN"))
    args = parser.parse_args()
    result = build_real_sample_map(
        args.worker_zip, args.plan, args.output_map, args.report, token=args.token,
        atom_bytes=args.atom_bytes, concurrency=args.concurrency,
    )
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
