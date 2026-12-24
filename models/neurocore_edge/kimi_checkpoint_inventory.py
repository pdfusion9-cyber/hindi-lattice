#!/usr/bin/env python3
"""Verify every Safetensors shard header for a pinned Kimi checkpoint.

Metadata-only: reads the index and header byte ranges. Tensor payload bytes are
never fetched, remote model code is never executed, and NeuroCore is untouched.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any

import requests
from huggingface_hub import HfApi, hf_hub_download, hf_hub_url

try:
    from open_model_weight_reader import DTYPE_BYTES, _shape_numel
except ImportError:
    from .open_model_weight_reader import DTYPE_BYTES, _shape_numel

MODEL_ID = "moonshotai/Kimi-K3.1-Pro"
REVISION = "c51ef0766d2cef8b78c972f97710245f9866c939"
MAX_HEADER_BYTES = 128 * 1024 * 1024
RANGE_RE = re.compile(r"^bytes (\d+)-(\d+)/(\d+)$")
LAYER_RE = re.compile(r"(?:^|\.)(?:layers|h|blocks)\.(\d+)(?:\.|$)", re.I)
EXPERT_RE = re.compile(r"(?:experts|local_experts)\.(\d+)(?:\.|$)|expert_(\d+)", re.I)


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def atlas_group(tensor_name: str) -> tuple[str, int | None, int | None]:
    low = tensor_name.casefold()
    layer_match = LAYER_RE.search(tensor_name)
    expert_match = EXPERT_RE.search(tensor_name)
    layer = int(layer_match.group(1)) if layer_match else None
    expert = int(next(x for x in expert_match.groups() if x is not None)) if expert_match else None
    if any(x in low for x in ("vision", "visual", "moonvit", "patch_embed")):
        kind = "vision"
    elif any(x in low for x in ("embed_tokens", "word_embeddings", "tok_embeddings", "wte")):
        kind = "token_embedding"
    elif "lm_head" in low or "output_layer" in low:
        kind = "output_head"
    elif "router" in low or "gate.weight" in low:
        kind = "router"
    elif expert is not None or "experts" in low:
        kind = "expert"
    elif any(x in low for x in ("attn", "attention", "q_proj", "k_proj", "v_proj", "o_proj", "kda", "dsa")):
        kind = "attention"
    elif any(x in low for x in ("norm", "layernorm", "rmsnorm")):
        kind = "normalization"
    elif any(x in low for x in ("mlp", "ffn", "down_proj", "up_proj")):
        kind = "feed_forward"
    else:
        kind = "other"
    group = f"layer-{layer:03d}/{kind}" if layer is not None else f"shared/{kind}"
    if expert is not None:
        group += f"/expert-{expert:04d}"
    return group, layer, expert


def _range(url: str, start: int, end: int, token: str | None) -> tuple[bytes, int]:
    headers = {
        "Range": f"bytes={start}-{end}",
        "User-Agent": "NeuroCore-Kimi-Header-Inventory/1.0",
    }
    if token:
        headers["Authorization"] = "Bearer " + token
    response = requests.get(url, headers=headers, timeout=(20, 180), stream=True)
    try:
        if response.status_code != 206:
            raise RuntimeError(
                f"server did not honor metadata byte range: HTTP {response.status_code}; "
                "refusing full shard download"
            )
        match = RANGE_RE.fullmatch(response.headers.get("Content-Range", ""))
        if not match:
            raise RuntimeError("invalid or missing Content-Range header")
        got_start, got_end, total = map(int, match.groups())
        if (got_start, got_end) != (start, end):
            raise RuntimeError("server returned a different byte range than requested")
        body = response.raw.read(end - start + 1)
        if len(body) != end - start + 1:
            raise RuntimeError("truncated HTTP range response")
        return body, total
    finally:
        response.close()


def read_safetensors_header(
    repo_id: str, revision: str, shard: str, token: str | None = None
) -> tuple[dict[str, Any], int, int, bytes]:
    url = hf_hub_url(repo_id, shard, revision=revision)
    prefix, total_size = _range(url, 0, 7, token)
    header_size = int.from_bytes(prefix, "little")
    if not 2 <= header_size <= MAX_HEADER_BYTES:
        raise ValueError(f"{shard}: unsafe header size {header_size}")
    raw, second_total = _range(url, 8, 7 + header_size, token)
    if second_total != total_size:
        raise ValueError(f"{shard}: shard size changed between header range requests")
    header_bytes = prefix + raw
    header = json.loads(raw.decode("utf-8").rstrip(" "))
    if not isinstance(header, dict):
        raise ValueError(f"{shard}: Safetensors header must be a JSON object")
    data_start = 8 + header_size
    if data_start > total_size:
        raise ValueError(f"{shard}: header extends beyond file size")
    return header, data_start, total_size, header_bytes


def validate_shard_header(
    *,
    model_id: str,
    revision: str,
    index_sha256: str,
    shard: str,
    expected_keys: set[str],
    header: dict[str, Any],
    data_start: int,
    shard_size: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows = [(key, value) for key, value in header.items() if key != "__metadata__"]
    observed = {key for key, _ in rows}
    if observed != expected_keys:
        missing = sorted(expected_keys - observed)[:10]
        extra = sorted(observed - expected_keys)[:10]
        raise ValueError(f"{shard}: index/header mismatch; missing={missing}, extra={extra}")
    data_size = shard_size - data_start
    ranges: list[tuple[int, int, str]] = []
    tensors: list[dict[str, Any]] = []
    dtype_totals: Counter[str] = Counter()
    payload_bytes = 0
    for name, meta in rows:
        if not isinstance(meta, dict):
            raise ValueError(f"{shard}:{name}: invalid tensor metadata")
        dtype, shape, offsets = meta.get("dtype"), meta.get("shape"), meta.get("data_offsets")
        if dtype not in DTYPE_BYTES:
            raise ValueError(f"{shard}:{name}: unsupported dtype {dtype!r}")
        _shape_numel(shape, name)
        if not isinstance(offsets, list) or len(offsets) != 2:
            raise ValueError(f"{shard}:{name}: invalid data_offsets")
        start, end = offsets
        if any(isinstance(x, bool) or not isinstance(x, int) for x in offsets):
            raise ValueError(f"{shard}:{name}: non-integer data_offsets")
        expected_bytes = math.prod(shape) * DTYPE_BYTES[dtype]
        if start < 0 or end < start or end > data_size or end - start != expected_bytes:
            raise ValueError(f"{shard}:{name}: tensor shape/dtype/offset size mismatch")
        if end > start:
            ranges.append((start, end, name))
        group, layer, expert = atlas_group(name)
        atom_id = hashlib.sha256(f"{model_id}@{revision}:{name}".encode()).hexdigest()[:32]
        tensors.append({
            "source_model": model_id,
            "source_revision": revision,
            "index_sha256": index_sha256,
            "source_shard": shard,
            "tensor_key": name,
            "shape": shape,
            "stored_dtype": dtype,
            "data_offsets": [start, end],
            "stored_bytes": end - start,
            "atlas_atom_id": atom_id,
            "atlas_group": group,
            "layer_index": layer,
            "expert_index": expert,
        })
        dtype_totals[dtype] += end - start
        payload_bytes += end - start
    ranges.sort()
    for previous, current in zip(ranges, ranges[1:]):
        if current[0] < previous[1]:
            raise ValueError(f"{shard}: overlapping tensors {previous[2]} and {current[2]}")
    if payload_bytes > data_size:
        raise ValueError(f"{shard}: aggregate tensor bytes exceed shard payload")
    summary = {
        "source_shard": shard,
        "shard_size_bytes": shard_size,
        "header_bytes": data_start,
        "tensor_count": len(tensors),
        "tensor_payload_bytes": payload_bytes,
        "unclaimed_payload_bytes": data_size - payload_bytes,
        "dtype_payload_bytes": dict(sorted(dtype_totals.items())),
    }
    return tensors, summary


def run_worker(
    output_dir: Path,
    *,
    worker_index: int,
    worker_count: int,
    token: str | None = None,
) -> dict[str, Any]:
    if worker_count < 1 or not 0 <= worker_index < worker_count:
        raise ValueError("worker index must be within worker count")
    api = HfApi(token=token)
    info = api.model_info(MODEL_ID, revision=REVISION, files_metadata=True)
    if info.sha != REVISION:
        raise ValueError(f"Hub revision mismatch: got {info.sha}, expected {REVISION}")
    index_path = Path(hf_hub_download(
        MODEL_ID, "model.safetensors.index.json", revision=REVISION, token=token
    ))
    index_raw = index_path.read_bytes()
    index_sha = sha256_bytes(index_raw)
    index = json.loads(index_raw)
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError("checkpoint index has no weight_map")
    grouped: dict[str, set[str]] = {}
    for key, shard in weight_map.items():
        if not isinstance(key, str) or not isinstance(shard, str):
            raise ValueError("checkpoint index contains non-string tensor/shard entry")
        if Path(shard).name != shard or not shard.endswith(".safetensors"):
            raise ValueError(f"unsafe shard filename in index: {shard!r}")
        grouped.setdefault(shard, set()).add(key)
    shard_names = sorted(grouped)
    assigned = [name for ordinal, name in enumerate(shard_names) if ordinal % worker_count == worker_index]
    output_dir.mkdir(parents=True, exist_ok=True)
    tensor_manifest = output_dir / f"worker-{worker_index:02d}.tensors.jsonl"
    shard_manifest = output_dir / f"worker-{worker_index:02d}.shards.json"
    temp = tensor_manifest.with_name(tensor_manifest.name + ".tmp")
    tensor_count = payload_bytes = header_bytes_total = shard_bytes_total = 0
    shard_summaries = []
    try:
        with temp.open("w", encoding="utf-8") as stream:
            for shard in assigned:
                header, data_start, shard_size, header_bytes = read_safetensors_header(
                    MODEL_ID, REVISION, shard, token
                )
                descriptors, summary = validate_shard_header(
                    model_id=MODEL_ID, revision=REVISION, index_sha256=index_sha,
                    shard=shard, expected_keys=grouped[shard], header=header,
                    data_start=data_start, shard_size=shard_size,
                )
                summary["header_sha256"] = sha256_bytes(header_bytes)
                shard_summaries.append(summary)
                tensor_count += len(descriptors)
                payload_bytes += summary["tensor_payload_bytes"]
                header_bytes_total += data_start
                shard_bytes_total += shard_size
                for descriptor in sorted(descriptors, key=lambda item: item["tensor_key"]):
                    stream.write(canonical_json(descriptor) + "\n")
        os.replace(temp, tensor_manifest)
    finally:
        temp.unlink(missing_ok=True)
    shard_manifest.write_text(json.dumps(shard_summaries, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    worker_summary = {
        "status": "SHARD_HEADERS_VALIDATED_NO_WEIGHT_PAYLOAD_FETCHED",
        "source_model": MODEL_ID,
        "source_revision": REVISION,
        "hub_revision_verified": info.sha,
        "index_sha256": index_sha,
        "worker_index": worker_index,
        "worker_count": worker_count,
        "expected_shards": shard_names,
        "assigned_shards": assigned,
        "indexed_tensors_total": len(weight_map),
        "headers_validated": len(shard_summaries),
        "tensors_validated": tensor_count,
        "tensor_payload_bytes_described": payload_bytes,
        "header_bytes_downloaded": header_bytes_total,
        "shard_file_bytes_described": shard_bytes_total,
        "tensor_manifest": tensor_manifest.name,
        "shard_manifest": shard_manifest.name,
        "safety": {
            "tensor_payload_bytes_downloaded": 0,
            "full_shard_downloaded": False,
            "remote_model_code_executed": False,
            "neurocore_parameters_modified": False,
            "training_started": False,
        },
    }
    summary_path = output_dir / f"worker-{worker_index:02d}.summary.json"
    summary_path.write_text(json.dumps(worker_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return worker_summary


def merge_workers(input_dir: Path, output_dir: Path, worker_count: int) -> dict[str, Any]:
    if worker_count < 1:
        raise ValueError("worker_count must be positive")
    worker_summaries = []
    tensors: dict[str, dict[str, Any]] = {}
    shards: dict[str, dict[str, Any]] = {}
    index_sha = None
    expected_shards: set[str] | None = None
    expected_tensor_count = None
    for worker_index in range(worker_count):
        summary_path = input_dir / f"worker-{worker_index:02d}.summary.json"
        tensor_path = input_dir / f"worker-{worker_index:02d}.tensors.jsonl"
        shard_path = input_dir / f"worker-{worker_index:02d}.shards.json"
        if not summary_path.is_file() or not tensor_path.is_file() or not shard_path.is_file():
            raise FileNotFoundError(f"missing worker-{worker_index:02d} inventory outputs")
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if summary.get("worker_index") != worker_index or summary.get("worker_count") != worker_count:
            raise ValueError("worker identity mismatch")
        if summary.get("status") != "SHARD_HEADERS_VALIDATED_NO_WEIGHT_PAYLOAD_FETCHED":
            raise ValueError("worker did not finish header validation")
        if index_sha is None:
            index_sha = summary["index_sha256"]
            expected_shards = set(summary["expected_shards"])
            expected_tensor_count = summary["indexed_tensors_total"]
        elif summary["index_sha256"] != index_sha or set(summary["expected_shards"]) != expected_shards:
            raise ValueError("workers used different source index/revision manifests")
        if summary["indexed_tensors_total"] != expected_tensor_count:
            raise ValueError("workers disagree on index tensor count")
        for row in json.loads(shard_path.read_text(encoding="utf-8")):
            name = row["source_shard"]
            if name in shards:
                raise ValueError(f"duplicate shard inventory: {name}")
            shards[name] = row
        with tensor_path.open("r", encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                key = row["tensor_key"]
                if key in tensors:
                    raise ValueError(f"duplicate tensor inventory key: {key}")
                tensors[key] = row
        worker_summaries.append(summary)
    if set(shards) != (expected_shards or set()):
        missing = sorted((expected_shards or set()) - set(shards))
        extra = sorted(set(shards) - (expected_shards or set()))
        raise ValueError(f"shard coverage mismatch; missing={missing[:10]}, extra={extra[:10]}")
    if len(tensors) != expected_tensor_count:
        raise ValueError(f"tensor coverage mismatch: {len(tensors)} != {expected_tensor_count}")
    if {row["source_shard"] for row in tensors.values()} != set(shards):
        raise ValueError("tensor manifests do not cover the validated shard set")
    payload_total = sum(int(row["tensor_payload_bytes"]) for row in shards.values())
    tensor_total = sum(int(row["stored_bytes"]) for row in tensors.values())
    if payload_total != tensor_total:
        raise ValueError("per-shard payload totals do not match per-tensor metadata")
    dtype_totals: Counter[str] = Counter()
    for row in tensors.values():
        dtype_totals[row["stored_dtype"]] += int(row["stored_bytes"])
    output_dir.mkdir(parents=True, exist_ok=True)
    merged_tensor_manifest = output_dir / "kimi-all-tensors.jsonl"
    temp = merged_tensor_manifest.with_name(merged_tensor_manifest.name + ".tmp")
    with temp.open("w", encoding="utf-8") as stream:
        for key in sorted(tensors):
            stream.write(canonical_json(tensors[key]) + "\n")
    os.replace(temp, merged_tensor_manifest)
    merged_shard_manifest = output_dir / "kimi-all-shards.json"
    merged_shard_manifest.write_text(json.dumps([shards[k] for k in sorted(shards)], ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report = {
        "status": "ALL_SHARD_HEADERS_AND_TENSOR_INDEX_ENTRIES_VALIDATED",
        "source_model": MODEL_ID,
        "source_revision": REVISION,
        "index_sha256": index_sha,
        "worker_count": worker_count,
        "shard_count": len(shards),
        "tensor_count": len(tensors),
        "checkpoint_shard_file_bytes": sum(int(row["shard_size_bytes"]) for row in shards.values()),
        "safetensors_header_bytes": sum(int(row["header_bytes"]) for row in shards.values()),
        "tensor_payload_bytes": tensor_total,
        "dtype_payload_bytes": dict(sorted(dtype_totals.items())),
        "tensor_manifest": merged_tensor_manifest.name,
        "shard_manifest": merged_shard_manifest.name,
        "worker_summaries": worker_summaries,
        "safety": {
            "tensor_payload_bytes_downloaded": 0,
            "full_shard_downloaded": False,
            "neurocore_parameters_modified": False,
            "weight_transfer_performed": False,
            "training_started": False,
        },
        "next_required_stage": "configure durable payload storage, then run resumable ranged tensor-byte ingestion",
    }
    (output_dir / "kimi-checkpoint-inventory-summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("worker", "merge"), required=True)
    parser.add_argument("--worker-index", type=int, default=0)
    parser.add_argument("--worker-count", type=int, default=20)
    parser.add_argument("--input-dir", type=Path, default=Path("artifacts/kimi-inventory-parts"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/kimi-inventory"))
    parser.add_argument("--token", default=os.environ.get("HF_TOKEN"))
    args = parser.parse_args()
    if args.mode == "worker":
        report = run_worker(args.output_dir, worker_index=args.worker_index,
                            worker_count=args.worker_count, token=args.token)
    else:
        report = merge_workers(args.input_dir, args.output_dir, args.worker_count)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
