#!/usr/bin/env python3
"""Validate and merge a matrix of real Kimi routed-expert tensor probes into one Atlas."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Iterable

from neurocore_shared_tensor_atlas import register_decoded_tensor

_KEY_RE = re.compile(
    r"^language_model\\.model\\.layers\\.(?P<layer>\\d+)\\."
    r"block_sparse_moe\\.experts\\.(?P<expert>\\d+)\\."
    r"(?P<projection>[a-z0-9_]+)\\.weight_packed$"
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def merge_worker_reports(
    worker_root: str | Path,
    atlas_dir: str | Path,
    summary_path: str | Path,
    *,
    expected_layer: int = 1,
    expected_projection: str = "w1",
    expected_expert_ids: Iterable[int] = range(20),
) -> dict[str, Any]:
    root = Path(worker_root).expanduser().resolve()
    expected_ids = sorted(set(int(value) for value in expected_expert_ids))
    if not expected_ids:
        raise ValueError("expected_expert_ids must not be empty")
    reports = sorted(root.rglob("probe.json"))
    if len(reports) != len(expected_ids):
        raise ValueError(f"expected {len(expected_ids)} worker reports, found {len(reports)}")

    seen: dict[int, dict[str, Any]] = {}
    registered: list[dict[str, Any]] = []
    total_values = 0
    total_decoded_bytes = 0
    for report_path in reports:
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if report.get("status") != "REAL_KIMI_MXFP4_GROUP_READ_AND_DECODED":
            raise ValueError(f"{report_path}: not a successful real-checkpoint decode report")
        if report.get("source_model") != "moonshotai/Kimi-K3.1-Pro":
            raise ValueError(f"{report_path}: unexpected source model")
        if report.get("source_revision") != "c51ef0766d2cef8b78c972f97710245f9866c939":
            raise ValueError(f"{report_path}: unpinned Kimi source revision")
        tensor = report.get("tensor_pair") or {}
        key = str(tensor.get("packed_key") or "")
        match = _KEY_RE.fullmatch(key)
        if not match:
            raise ValueError(f"{report_path}: unexpected routed expert key: {key}")
        layer = int(match.group("layer"))
        expert = int(match.group("expert"))
        projection = match.group("projection")
        if layer != expected_layer or projection != expected_projection:
            raise ValueError(f"{report_path}: unexpected layer/projection {layer}/{projection}")
        if expert not in expected_ids:
            raise ValueError(f"{report_path}: expert {expert} is outside expected set")
        if expert in seen:
            raise ValueError(f"duplicate worker report for expert {expert}")
        decoded = tensor.get("full_tensor_decode") or {}
        decoded_path = report_path.with_name("decoded.f32")
        if not decoded_path.is_file():
            raise FileNotFoundError(f"{report_path}: decoded.f32 is missing")
        actual_hash = sha256_file(decoded_path)
        if actual_hash != decoded.get("decoded_tensor_sha256"):
            raise ValueError(f"{report_path}: decoded FP32 blob SHA-256 mismatch")
        if decoded_path.stat().st_size != int(decoded.get("decoded_bytes", -1)):
            raise ValueError(f"{report_path}: decoded FP32 blob size mismatch")
        registration = register_decoded_tensor(report, decoded_path, atlas_dir)
        if registration.get("decoded_sha256") != actual_hash:
            raise ValueError(f"{report_path}: Atlas registration changed decoded hash")
        if registration.get("raw_tensor_transfer_allowed") is not False:
            raise ValueError(f"{report_path}: direct tensor transfer was unexpectedly allowed")
        item = {
            "expert": expert,
            "packed_key": key,
            "scale_key": tensor.get("scale_key"),
            "decoded_shape": decoded.get("decoded_shape"),
            "decoded_values": int(decoded.get("values_decoded", 0)),
            "decoded_bytes": decoded_path.stat().st_size,
            "decoded_sha256": actual_hash,
            "atom_id": registration["atom_id"],
            "mapping_status": registration["mapping"]["status"],
        }
        seen[expert] = item
        registered.append(item)
        total_values += item["decoded_values"]
        total_decoded_bytes += item["decoded_bytes"]

    missing = sorted(set(expected_ids) - set(seen))
    if missing:
        raise ValueError(f"missing expert workers: {missing}")
    items = [seen[expert] for expert in expected_ids]
    summary = {
        "status": "VERIFIED_MULTI_EXPERT_KIMI_TENSOR_ATLAS",
        "source_model": "moonshotai/Kimi-K3.1-Pro",
        "source_revision": "c51ef0766d2cef8b78c972f97710245f9866c939",
        "layer": expected_layer,
        "projection": expected_projection,
        "expected_expert_ids": expected_ids,
        "registered_expert_count": len(items),
        "unique_atom_count": len({item["atom_id"] for item in items}),
        "total_decoded_values": total_values,
        "total_decoded_bytes": total_decoded_bytes,
        "all_decoded_hashes_verified": True,
        "all_atlas_registrations_verified": True,
        "all_direct_tensor_transfers_refused": all(
            item["mapping_status"] == "DISTILLATION_REQUIRED_NO_DIRECT_COPY" for item in items
        ),
        "neurocore_parameters_modified": False,
        "weight_transfer_performed": False,
        "training_started": False,
        "experts": items,
    }
    if not summary["all_direct_tensor_transfers_refused"]:
        raise ValueError("one or more expert mappings did not fail closed")
    destination = Path(summary_path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker-root", type=Path, required=True)
    parser.add_argument("--atlas-dir", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--expected-layer", type=int, default=1)
    parser.add_argument("--projection", default="w1")
    parser.add_argument("--expected-expert-ids", default=",".join(str(i) for i in range(20)))
    args = parser.parse_args()
    expert_ids = [int(value) for value in args.expected_expert_ids.split(",") if value]
    result = merge_worker_reports(
        args.worker_root,
        args.atlas_dir,
        args.summary,
        expected_layer=args.expected_layer,
        expected_projection=args.projection,
        expected_expert_ids=expert_ids,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
