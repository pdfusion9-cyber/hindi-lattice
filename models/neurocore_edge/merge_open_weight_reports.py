#!/usr/bin/env python3
"""Verify and combine all parallel NOWR worker manifests."""
from __future__ import annotations
import argparse
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def merge_worker_reports(reports_dir: Path, output_dir: Path) -> dict[str, Any]:
    reports_dir, output_dir = Path(reports_dir), Path(output_dir)
    paths = sorted(reports_dir.rglob("worker-*.json"))
    if not paths:
        raise FileNotFoundError(f"no worker-*.json reports found under {reports_dir}")
    reports = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    first = reports[0]
    source = first["source"]
    target = first["target"]
    expected_shards = first["parallel_assignment"]["expected_shards"]
    worker_count = first["parallel_assignment"]["worker_count"]
    if worker_count != len(reports):
        raise ValueError(f"expected {worker_count} worker reports but found {len(reports)}")

    worker_indexes = []
    assigned_all = []
    shard_reports = []
    tensor_names = set()
    for report in reports:
        if report.get("mode") != "INSPECTION_ONLY_NO_MODEL_MUTATION":
            raise ValueError("a worker report is not inspection-only")
        if report["source"]["model_id"] != source["model_id"] or report["source"]["revision"] != source["revision"]:
            raise ValueError("worker source model/revision mismatch")
        if report["target"]["model_id"] != target["model_id"] or report["target"]["revision"] != target["revision"]:
            raise ValueError("worker target model/revision mismatch")
        if report["source"]["vocab_sha256"] != source["vocab_sha256"]:
            raise ValueError("worker vocabulary hash mismatch")
        assignment = report["parallel_assignment"]
        if assignment["worker_count"] != worker_count or assignment["expected_shards"] != expected_shards:
            raise ValueError("worker shard plan mismatch")
        index = assignment["worker_index"]
        if isinstance(index, bool) or not isinstance(index, int):
            raise ValueError("invalid worker index")
        worker_indexes.append(index)
        assigned = assignment["assigned_shards"]
        reported_shards = [item["file"] for item in report["shards"]]
        if set(assigned) != set(reported_shards) or len(assigned) != len(reported_shards):
            raise ValueError(f"worker {index} shard report does not match its assigned list")
        assigned_all.extend(assigned)
        for shard in report["shards"]:
            for tensor in shard["tensors"]:
                name = tensor["name"]
                if name in tensor_names:
                    raise ValueError(f"duplicate tensor name across reports: {name}")
                tensor_names.add(name)
            shard_reports.append(shard)

    if sorted(worker_indexes) != list(range(worker_count)):
        raise ValueError("worker indices are missing or duplicated")
    if len(assigned_all) != len(set(assigned_all)):
        raise ValueError("a weight shard was read by more than one worker")
    if set(assigned_all) != set(expected_shards):
        missing = sorted(set(expected_shards) - set(assigned_all))
        unexpected = sorted(set(assigned_all) - set(expected_shards))
        raise ValueError(f"incomplete shard coverage; missing={missing}, unexpected={unexpected}")
    if len(shard_reports) != len(expected_shards):
        raise ValueError("shard report count does not equal expected shard count")

    shard_reports.sort(key=lambda item: item["file"])
    total_bytes = sum(item["data_bytes"] for item in shard_reports)
    tensor_count = sum(item["tensor_count"] for item in shard_reports)
    total_chunks = sum(len(tensor["chunks"]) for shard in shard_reports for tensor in shard["tensors"])
    output_dir.mkdir(parents=True, exist_ok=True)

    # Preserve the vocabulary dump from worker zero, when present.
    vocab_copy = None
    vocab_hash = source.get("vocab_dump_sha256")
    if vocab_hash:
        candidates = list(reports_dir.rglob(source["vocab_dump_file"]))
        verified = [path for path in candidates if sha256_file(path) == vocab_hash]
        if len(verified) != 1:
            raise ValueError("worker-zero vocabulary dump is missing, duplicated, or hash-mismatched")
        target_vocab = output_dir / source["vocab_dump_file"]
        shutil.copyfile(verified[0], target_vocab)
        vocab_copy = target_vocab.name

    result = {
        "schema_version": 1,
        "reader": "NeuroCore Open-Weight Reader",
        "mode": "INSPECTION_ONLY_NO_MODEL_MUTATION",
        "source": source,
        "target": target,
        "compatibility": first["compatibility"],
        "parallel_read": {
            "worker_count": worker_count,
            "workers_verified": sorted(worker_indexes),
            "expected_shards": len(expected_shards),
            "verified_shards": len(shard_reports),
            "all_shards_read_exactly_once": True,
            "all_tensor_names_unique": True,
        },
        "weight_summary": {
            "shards_read": len(shard_reports),
            "tensors_read": tensor_count,
            "weight_bytes_read": total_bytes,
            "chunks_hashed": total_chunks,
        },
        "vocab_dump_file": vocab_copy,
        "vocab_dump_sha256": vocab_hash,
        "shards": shard_reports,
        "safety": {
            "remote_code_executed": False,
            "weights_loaded_into_model": False,
            "neurocore_parameters_modified": False,
            "direct_cross_model_weight_copy_performed": False,
            "training_started": False,
        },
    }
    output_path = output_dir / "combined_weight_read_report.json"
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reports-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    report = merge_worker_reports(args.reports_dir, args.output_dir)
    print(json.dumps({
        "output": str(args.output_dir / "combined_weight_read_report.json"),
        "source": report["source"]["model_id"],
        "revision": report["source"]["revision"],
        "verified_shards": report["parallel_read"]["verified_shards"],
        "worker_count": report["parallel_read"]["worker_count"],
        "weight_bytes_read": report["weight_summary"]["weight_bytes_read"],
        "tensor_count": report["weight_summary"]["tensors_read"],
        "compatibility": report["compatibility"]["classification"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
