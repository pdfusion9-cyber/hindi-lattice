#!/usr/bin/env python3
"""Real request-driven layer/expert selection and bounded W1 materialization."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

from neurocore_dynamic_weight_materializer import (
    MODEL_ID, REVISION, INDEX_SHA256,
    ParameterMapResolver, SourcePayloadReader, DynamicWeightMaterializer,
)
from neurocore_kimi_real_family_materialization_probe import (
    EXPECTED_MAP_SHA256, EXPECTED_TENSORS, load_verified_atlas,
)

ACTIVE_EXPERT_IDS = (1, 17)
TARGET_LAYER = 1
PROJECTION = "w1"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def select_w1_expert_records(plan: dict[str, Any]) -> list[dict[str, Any]]:
    """Select exactly one packed W1 matrix for each requested active expert."""
    active = set(plan.get("active_expert_ids", []))
    records = plan.get("records")
    if not active or not isinstance(records, list):
        raise ValueError("layer plan must contain active experts and resolved records")

    routed_ids = {
        row.get("expert_index") for row in records
        if row.get("role") == "routed_expert"
    }
    if not routed_ids.issubset(active):
        raise ValueError("layer plan includes a non-requested routed expert")

    by_key = {row.get("tensor_key"): row for row in records}
    selected: list[dict[str, Any]] = []
    for expert_id in sorted(active):
        matches = [
            row for row in records
            if row.get("role") == "routed_expert"
            and row.get("expert_index") == expert_id
            and row.get("storage_kind") == "mxfp4_packed"
            and str(row.get("tensor_key", "")).endswith(f".{PROJECTION}.weight_packed")
        ]
        if len(matches) != 1:
            raise ValueError(
                f"expected one packed {PROJECTION} matrix for expert {expert_id}; found {len(matches)}"
            )
        packed = matches[0]
        scale_key = packed.get("paired_tensor_key")
        scale = by_key.get(scale_key)
        if not scale or scale.get("storage_kind") != "mxfp4_e8m0_scale":
            raise ValueError(f"{packed['tensor_key']}: paired E8M0 scale is absent from layer plan")
        if scale.get("paired_tensor_key") != packed["tensor_key"]:
            raise ValueError(f"{packed['tensor_key']}: packed/scale pairing is not reciprocal")
        selected.append(packed)

    return selected


def run(atlas_dir: Path, output_dir: Path, report_path: Path, token: str | None) -> dict[str, Any]:
    map_path, atlas_summary = load_verified_atlas(atlas_dir)
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    results = []
    fetched_total = 0
    output_total = 0
    with tempfile.TemporaryDirectory(prefix="neurocore-request-plan-") as temp:
        database = Path(temp) / "parameter-map.sqlite"
        index_report = ParameterMapResolver.build_index(
            map_path, database,
            expected_record_count=EXPECTED_TENSORS,
            expected_map_sha256=EXPECTED_MAP_SHA256,
        )
        resolver = ParameterMapResolver(database)
        plan = resolver.plan_layer(TARGET_LAYER, ACTIVE_EXPERT_IDS)
        selected = select_w1_expert_records(plan)
        if [r["expert_index"] for r in selected] != sorted(ACTIVE_EXPERT_IDS):
            raise RuntimeError("selected expert set differs from request")

        materializer = DynamicWeightMaterializer(
            resolver, SourcePayloadReader(token=token, header_cache_size=4)
        )
        for record in selected:
            expert_id = int(record["expert_index"])
            destination = output_dir / f"layer-{TARGET_LAYER:02d}-expert-{expert_id:03d}-w1.f32"
            result = materializer.materialize(
                record["tensor_key"], destination,
                chunk_bytes=8 * 1024 * 1024,
                max_source_bytes=64 * 1024 * 1024,
                max_output_bytes=128 * 1024 * 1024,
            )
            if not destination.is_file() or sha256_file(destination) != result["output_sha256"]:
                raise ValueError(f"expert {expert_id}: materialized output hash mismatch")
            if not result["packed_source"].get("header_verified_against_atlas"):
                raise ValueError(f"expert {expert_id}: packed source header was not verified")
            if not result["scale_source"].get("header_verified_against_atlas"):
                raise ValueError(f"expert {expert_id}: E8M0 scale header was not verified")
            source_bytes = (
                result["packed_source"]["payload_bytes"]
                + result["scale_source"]["payload_bytes"]
            )
            fetched_total += source_bytes
            output_total += result["output_bytes"]
            results.append({
                "expert_id": expert_id,
                "tensor_key": record["tensor_key"],
                "paired_scale_tensor_key": record["paired_tensor_key"],
                "packed_header_verified": True,
                "scale_header_verified": True,
                "packed_source_sha256": result["packed_source"]["payload_sha256"],
                "scale_source_sha256": result["scale_source"]["payload_sha256"],
                "materialized_dtype": result["output_dtype"],
                "materialized_shape": result["output_shape"],
                "materialized_bytes": result["output_bytes"],
                "materialized_sha256": result["output_sha256"],
                "source_payloads_preserved": result["source_payload_preserved"],
            })

    output = {
        "status": "PASS_REQUEST_DRIVEN_EXPERT_WEIGHT_MATERIALIZATION",
        "source_model": MODEL_ID,
        "source_revision": REVISION,
        "index_sha256": INDEX_SHA256,
        "atlas_tensor_count": EXPECTED_TENSORS,
        "atlas_summary_status": atlas_summary["status"],
        "request": {
            "layer_index": TARGET_LAYER,
            "active_expert_ids": list(ACTIVE_EXPERT_IDS),
            "projection": PROJECTION,
            "selection_policy": "one W1 packed tensor plus its reciprocal E8M0 scale pair per requested expert",
        },
        "layer_plan": {
            "selected_tensor_count": plan["selected_tensor_count"],
            "selected_routed_expert_tensor_count": plan["selected_routed_expert_tensor_count"],
            "excluded_routed_expert_count": plan["excluded_routed_expert_count"],
            "resolved_layer_plan_payload_bytes": plan["payload_bytes_to_fetch"],
            "source_shards": plan["source_shards"],
        },
        "selected_expert_projection_count": len(results),
        "materialized_source_bytes_total": fetched_total,
        "materialized_output_bytes_total": output_total,
        "expert_results": results,
        "complete_checkpoint_downloaded": False,
        "whole_checkpoint_loaded_into_ram": False,
        "non_requested_routed_experts_materialized": False,
        "training_started": False,
        "neurocore_parameters_modified": False,
        "scope_note": "This validates real request-to-layer/expert planning and materializes only the selected W1 matrices plus their E8M0 scale pairs. It is not a full layer forward pass or end-to-end inference test.",
    }
    report_path = Path(report_path).expanduser().resolve()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return output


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
