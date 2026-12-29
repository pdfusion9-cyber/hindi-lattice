#!/usr/bin/env python3
"""Request-driven materialization of W1/W2/W3 for only selected MoE experts."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Sequence

from neurocore_dynamic_weight_materializer import (
    MODEL_ID, REVISION, INDEX_SHA256,
    ParameterMapResolver, SourcePayloadReader, DynamicWeightMaterializer,
)
from neurocore_kimi_real_family_materialization_probe import (
    EXPECTED_MAP_SHA256, EXPECTED_TENSORS, load_verified_atlas,
)

TARGET_LAYER = 1
ACTIVE_EXPERT_IDS = (1, 17)
PROJECTIONS = ("w1", "w2", "w3")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def select_expert_projection_records(
    plan: dict[str, Any],
    projections: Sequence[str] = PROJECTIONS,
) -> list[dict[str, Any]]:
    """Return one packed matrix per (active expert, requested projection)."""
    active_list = plan.get("active_expert_ids", [])
    if not isinstance(active_list, list) or not active_list:
        raise ValueError("layer plan must contain active expert IDs")
    active = set(active_list)
    if len(active) != len(active_list):
        raise ValueError("active expert IDs must be unique")
    requested = tuple(projections)
    if not requested or len(set(requested)) != len(requested):
        raise ValueError("projection request must be non-empty and unique")
    if any(value not in PROJECTIONS for value in requested):
        raise ValueError("only the declared W1/W2/W3 expert projections are supported")

    records = plan.get("records")
    if not isinstance(records, list):
        raise ValueError("layer plan must contain resolved records")
    routed_ids = {
        row.get("expert_index") for row in records
        if row.get("role") == "routed_expert"
    }
    if not routed_ids.issubset(active):
        raise ValueError("layer plan includes a non-requested routed expert")

    by_key = {row.get("tensor_key"): row for row in records}
    selected: list[dict[str, Any]] = []
    for expert_id in sorted(active):
        for projection in requested:
            suffix = f".{projection}.weight_packed"
            matches = [
                row for row in records
                if row.get("role") == "routed_expert"
                and row.get("expert_index") == expert_id
                and row.get("storage_kind") == "mxfp4_packed"
                and str(row.get("tensor_key", "")).endswith(suffix)
            ]
            if len(matches) != 1:
                raise ValueError(
                    f"expected exactly one {projection.upper()} packed matrix for expert "
                    f"{expert_id}; found {len(matches)}"
                )
            packed = matches[0]
            scale = by_key.get(packed.get("paired_tensor_key"))
            if not scale or scale.get("storage_kind") != "mxfp4_e8m0_scale":
                raise ValueError(
                    f"{packed['tensor_key']}: paired E8M0 scale is absent from layer plan"
                )
            if scale.get("paired_tensor_key") != packed["tensor_key"]:
                raise ValueError(
                    f"{packed['tensor_key']}: packed/scale pairing is not reciprocal"
                )
            if scale.get("expert_index") != expert_id or scale.get("role") != "routed_expert":
                raise ValueError(
                    f"{packed['tensor_key']}: paired scale belongs to a different expert"
                )
            selected.append(packed)
    return selected


def run(atlas_dir: Path, output_dir: Path, report_path: Path, token: str | None) -> dict[str, Any]:
    map_path, atlas_summary = load_verified_atlas(atlas_dir)
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    source_total = 0
    output_total = 0
    with tempfile.TemporaryDirectory(prefix="neurocore-moe-bank-index-") as temp:
        database = Path(temp) / "parameter-map.sqlite"
        index_report = ParameterMapResolver.build_index(
            map_path, database,
            expected_record_count=EXPECTED_TENSORS,
            expected_map_sha256=EXPECTED_MAP_SHA256,
        )
        resolver = ParameterMapResolver(database)
        plan = resolver.plan_layer(TARGET_LAYER, ACTIVE_EXPERT_IDS)
        selected = select_expert_projection_records(plan)
        expected_pairs = len(ACTIVE_EXPERT_IDS) * len(PROJECTIONS)
        if len(selected) != expected_pairs:
            raise RuntimeError(f"selected {len(selected)} projections; expected {expected_pairs}")

        materializer = DynamicWeightMaterializer(
            resolver, SourcePayloadReader(token=token, header_cache_size=4)
        )
        for record in selected:
            expert_id = int(record["expert_index"])
            projection = record["tensor_key"].rsplit(".", 2)[-2]
            destination = output_dir / f"layer-{TARGET_LAYER:02d}-expert-{expert_id:03d}-{projection}.f32"
            result = materializer.materialize(
                record["tensor_key"], destination,
                chunk_bytes=8 * 1024 * 1024,
                max_source_bytes=64 * 1024 * 1024,
                max_output_bytes=64 * 1024 * 1024,
            )
            observed_sha = sha256_file(destination)
            if observed_sha != result["output_sha256"]:
                raise ValueError(f"{record['tensor_key']}: output SHA256 mismatch")
            packed_source = result["packed_source"]
            scale_source = result["scale_source"]
            if not packed_source.get("header_verified_against_atlas"):
                raise ValueError(f"{record['tensor_key']}: packed header failed atlas verification")
            if not scale_source.get("header_verified_against_atlas"):
                raise ValueError(f"{record['tensor_key']}: scale header failed atlas verification")
            fetched = packed_source["payload_bytes"] + scale_source["payload_bytes"]
            source_total += fetched
            output_total += result["output_bytes"]
            results.append({
                "expert_id": expert_id,
                "projection": projection,
                "tensor_key": record["tensor_key"],
                "paired_scale_tensor_key": record["paired_tensor_key"],
                "stored_shape": record["stored_shape"],
                "materialized_shape": result["output_shape"],
                "materialized_dtype": result["output_dtype"],
                "source_bytes_fetched": fetched,
                "packed_header_verified": True,
                "scale_header_verified": True,
                "packed_source_sha256": packed_source["payload_sha256"],
                "scale_source_sha256": scale_source["payload_sha256"],
                "materialized_bytes": result["output_bytes"],
                "materialized_sha256": observed_sha,
            })
            # Keep only verified digests/metadata in the report artifact, not weight payloads.
            destination.unlink()

    observed_set = {(r["expert_id"], r["projection"]) for r in results}
    expected_set = {(expert, proj) for expert in ACTIVE_EXPERT_IDS for proj in PROJECTIONS}
    if observed_set != expected_set:
        raise RuntimeError("materialized expert/projection set does not match the request")
    if len({r["expert_id"] for r in results}) != len(ACTIVE_EXPERT_IDS):
        raise RuntimeError("unexpected expert count in materialization results")

    report = {
        "status": "PASS_REQUEST_DRIVEN_FULL_MOE_EXPERT_BANK_MATERIALIZATION",
        "source_model": MODEL_ID,
        "source_revision": REVISION,
        "index_sha256": INDEX_SHA256,
        "atlas_tensor_count": EXPECTED_TENSORS,
        "atlas_status": atlas_summary["status"],
        "request": {
            "layer_index": TARGET_LAYER,
            "active_expert_ids": list(ACTIVE_EXPERT_IDS),
            "projections": list(PROJECTIONS),
        },
        "layer_plan": {
            "resolved_tensor_count": plan["selected_tensor_count"],
            "resolved_routed_expert_tensor_count": plan["selected_routed_expert_tensor_count"],
            "excluded_routed_expert_count": plan["excluded_routed_expert_count"],
            "resolved_metadata_payload_bytes": plan["payload_bytes_to_fetch"],
            "source_shards": plan["source_shards"],
        },
        "projection_materializations": len(results),
        "materialized_source_bytes_total": source_total,
        "materialized_output_bytes_total": output_total,
        "results": results,
        "complete_checkpoint_downloaded": False,
        "whole_checkpoint_loaded_into_ram": False,
        "non_requested_routed_experts_materialized": False,
        "weight_payloads_retained_in_report_artifact": False,
        "neurocore_parameters_modified": False,
        "training_started": False,
        "scope_note": "Real checkpoint range reads, Safetensors header verification, packed/scale pairing, MXFP4/E8M0 decoding, output SHA256 verification, and cleanup are verified for W1/W2/W3 of only the requested experts. No complete Kimi forward pass is claimed.",
    }
    report_path = Path(report_path).expanduser().resolve()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--atlas-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.atlas_dir, args.output_dir, args.report, os.environ.get("HF_TOKEN"))
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
