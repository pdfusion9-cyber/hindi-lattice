#!/usr/bin/env python3
"""Multi-layer request-driven W1/W2/W3 materialization for selected MoE experts."""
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
from neurocore_request_driven_moe_bank_runtime import (
    PROJECTIONS, select_expert_projection_records, sha256_file,
)


def normalize_layer_requests(
    requests: Sequence[tuple[int, Sequence[int]]] | None,
) -> list[tuple[int, tuple[int, ...]]]:
    """Validate the explicit list of (layer, expert IDs) requests."""
    if not requests:
        raise ValueError("provide at least one layer/expert request")
    normalized: list[tuple[int, tuple[int, ...]]] = []
    seen_layers: set[int] = set()
    for layer, expert_ids in requests:
        if type(layer) is not int or not 0 <= layer < 93:
            raise ValueError("layer IDs must be integers in [0, 92]")
        if layer in seen_layers:
            raise ValueError(f"duplicate layer request: {layer}")
        seen_layers.add(layer)
        experts = tuple(expert_ids)
        if not experts or len(experts) > 16 or len(set(experts)) != len(experts):
            raise ValueError(f"layer {layer}: provide 1..16 unique expert IDs")
        if any(type(value) is not int or not 0 <= value < 896 for value in experts):
            raise ValueError(f"layer {layer}: expert IDs must be integers in [0, 895]")
        normalized.append((layer, tuple(sorted(experts))))
    return sorted(normalized, key=lambda item: item[0])


def select_multi_layer_projection_records(
    layer_plans: Sequence[dict[str, Any]],
    projections: Sequence[str] = PROJECTIONS,
) -> list[dict[str, Any]]:
    """Select projection tensors independently per layer, without cross-layer leakage."""
    if not layer_plans:
        raise ValueError("at least one resolved layer plan is required")
    seen_layers: set[int] = set()
    selected: list[dict[str, Any]] = []
    for plan in layer_plans:
        layer = plan.get("layer_index")
        if type(layer) is not int or not 0 <= layer < 93:
            raise ValueError("each layer plan must contain a valid layer_index")
        if layer in seen_layers:
            raise ValueError(f"duplicate layer plan: {layer}")
        seen_layers.add(layer)
        for record in select_expert_projection_records(plan, projections):
            selected.append({**record, "layer_index": layer})
    return sorted(
        selected,
        key=lambda row: (row["layer_index"], row["expert_index"], row["tensor_key"]),
    )


def parse_layer_experts(value: str) -> tuple[int, tuple[int, ...]]:
    """Parse CLI values like '1:1,17'."""
    try:
        layer_text, experts_text = value.split(":", 1)
        layer = int(layer_text.strip())
        experts = tuple(int(part.strip()) for part in experts_text.split(",") if part.strip())
    except (ValueError, TypeError) as exc:
        raise argparse.ArgumentTypeError(
            "expected LAYER:EXPERT[,EXPERT...] (example: 1:1,17)"
        ) from exc
    try:
        normalized = normalize_layer_requests([(layer, experts)])
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    return normalized[0]


def run(
    atlas_dir: Path,
    output_dir: Path,
    report_path: Path,
    token: str | None,
    layer_expert_requests: Sequence[tuple[int, Sequence[int]]] | None = None,
) -> dict[str, Any]:
    requests = normalize_layer_requests(
        layer_expert_requests if layer_expert_requests is not None else [(1, (1, 17))]
    )
    map_path, atlas_summary = load_verified_atlas(atlas_dir)
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    source_total = 0
    output_total = 0
    layer_summaries: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="neurocore-multilayer-index-") as temp:
        database = Path(temp) / "parameter-map.sqlite"
        index_report = ParameterMapResolver.build_index(
            map_path, database,
            expected_record_count=EXPECTED_TENSORS,
            expected_map_sha256=EXPECTED_MAP_SHA256,
        )
        resolver = ParameterMapResolver(database)
        plans = [resolver.plan_layer(layer, experts) for layer, experts in requests]
        selected = select_multi_layer_projection_records(plans)
        expected_count = sum(len(experts) * len(PROJECTIONS) for _, experts in requests)
        if len(selected) != expected_count:
            raise RuntimeError(
                f"selected {len(selected)} projections; expected {expected_count}"
            )

        for plan, (layer, experts) in zip(plans, requests):
            layer_summaries.append({
                "layer_index": layer,
                "active_expert_ids": list(experts),
                "projection_requests": list(PROJECTIONS),
                "resolved_tensor_count": plan["selected_tensor_count"],
                "resolved_routed_expert_tensor_count": plan["selected_routed_expert_tensor_count"],
                "excluded_routed_expert_count": plan["excluded_routed_expert_count"],
                "resolved_metadata_payload_bytes": plan["payload_bytes_to_fetch"],
                "source_shards": plan["source_shards"],
            })

        materializer = DynamicWeightMaterializer(
            resolver, SourcePayloadReader(token=token, header_cache_size=4)
        )
        for record in selected:
            layer = int(record["layer_index"])
            expert_id = int(record["expert_index"])
            projection = record["tensor_key"].rsplit(".", 2)[-2]
            destination = output_dir / (
                f"layer-{layer:02d}-expert-{expert_id:03d}-{projection}.f32"
            )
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
                "layer_index": layer,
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
            # Only one requested tensor is materialized at a time. Keep metadata only.
            destination.unlink()

    expected_set = {
        (layer, expert, projection)
        for layer, experts in requests
        for expert in experts
        for projection in PROJECTIONS
    }
    observed_set = {
        (row["layer_index"], row["expert_id"], row["projection"])
        for row in results
    }
    if observed_set != expected_set or len(results) != len(expected_set):
        raise RuntimeError("materialized layer/expert/projection set differs from the request")

    report = {
        "status": "PASS_MULTI_LAYER_REQUEST_DRIVEN_MOE_MATERIALIZATION",
        "source_model": MODEL_ID,
        "source_revision": REVISION,
        "index_sha256": INDEX_SHA256,
        "atlas_tensor_count": EXPECTED_TENSORS,
        "atlas_status": atlas_summary["status"],
        "index_status": index_report.get("status"),
        "request": {
            "layers": [
                {
                    "layer_index": layer,
                    "active_expert_ids": list(experts),
                    "projections": list(PROJECTIONS),
                }
                for layer, experts in requests
            ],
            "projection_count": len(PROJECTIONS),
            "materialization_count_expected": len(expected_set),
        },
        "layer_plans": layer_summaries,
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
        "scope_note": (
            "Real pinned-checkpoint range reads, per-layer expert selection, Safetensors header "
            "verification, packed/scale pairing, MXFP4/E8M0 decoding, output SHA256 verification, "
            "and cleanup were checked for only the explicitly requested layer/expert/projection "
            "tuples. No complete checkpoint or full model forward/inference is claimed."
        ),
    }
    report_path = Path(report_path).expanduser().resolve()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--atlas-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument(
        "--layer-experts", action="append", type=parse_layer_experts, default=None,
        help="repeat per layer, e.g. --layer-experts 1:1,17 --layer-experts 2:1,17",
    )
    args = parser.parse_args()
    report = run(
        args.atlas_dir, args.output_dir, args.report, os.environ.get("HF_TOKEN"),
        args.layer_experts,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
