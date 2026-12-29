#!/usr/bin/env python3
"""Materialize prompt-routed MoE weights using caller-supplied per-layer gate logits."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Sequence

from neurocore_multi_layer_request_runtime import run as materialize_multi_layer
from neurocore_prompt_conditioned_weight_router import build_prompt_conditioned_route


def run(
    atlas_dir: Path,
    output_dir: Path,
    report_path: Path,
    prompt: str,
    gate_logits_by_layer: dict[str, list[float]] | dict[int, list[float]],
    top_k: int,
    token: str | None,
    gate_logits_origin: str = "caller_supplied",
    materialize_layer_ids: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Route across all supplied layers; optionally materialize a bounded subset."""
    if gate_logits_origin not in ("caller_supplied", "deterministic_workflow_fixture"):
        raise ValueError("gate_logits_origin must identify a supported evidence source")

    route = build_prompt_conditioned_route(prompt, gate_logits_by_layer, top_k)
    route_trace = route["route_trace"]
    route_layer_ids = [row["layer_index"] for row in route_trace]

    if materialize_layer_ids is None:
        selected_layer_ids = route_layer_ids
    else:
        requested_ids = list(materialize_layer_ids)
        if not requested_ids:
            raise ValueError("materialize_layer_ids must be non-empty when supplied")
        if any(type(layer) is not int or not 0 <= layer < 93 for layer in requested_ids):
            raise ValueError("materialize_layer_ids must contain integer layer IDs in [0, 92]")
        if len(set(requested_ids)) != len(requested_ids):
            raise ValueError("materialize_layer_ids must not contain duplicates")
        missing = sorted(set(requested_ids) - set(route_layer_ids))
        if missing:
            raise ValueError(f"materialize_layer_ids are absent from route trace: {missing}")
        requested_set = set(requested_ids)
        selected_layer_ids = [layer for layer in route_layer_ids if layer in requested_set]

    selected_set = set(selected_layer_ids)
    selected_trace = [row for row in route_trace if row["layer_index"] in selected_set]
    layer_requests = [
        (row["layer_index"], row["active_expert_ids"])
        for row in selected_trace
    ]
    report = materialize_multi_layer(
        atlas_dir=atlas_dir,
        output_dir=output_dir,
        report_path=report_path,
        token=token,
        layer_expert_requests=layer_requests,
    )
    report["prompt_conditioned_route"] = {
        **route,
        "gate_logits_origin": gate_logits_origin,
        "full_model_forward_performed_here": False,
        "note": (
            "Expert selection uses supplied per-layer gate logits. A genuine "
            "prompt-conditioned inference caller must compute these logits from the "
            "current prompt's hidden states at each MoE layer. Deterministic workflow "
            "fixture logits validate routing/materializer integration only."
        ),
    }
    report["materialization_scope"] = {
        "route_trace_layer_count": len(route_trace),
        "route_trace_layer_ids": route_layer_ids,
        "materialized_layer_ids": selected_layer_ids,
        "routed_but_not_materialized_layer_ids": [
            layer for layer in route_layer_ids if layer not in selected_set
        ],
        "materialized_projection_count_expected": len(selected_trace) * top_k * 3,
        "all_route_layers_materialized": selected_layer_ids == route_layer_ids,
    }
    path = Path(report_path).expanduser().resolve()
    path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--atlas-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument(
        "--gate-logits-json", type=Path, required=True,
        help="JSON object with prompt and gate_logits_by_layer",
    )
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument(
        "--materialize-layer", type=int, action="append", default=None,
        help="restrict source checkpoint reads to these routed layers; repeat as needed",
    )
    args = parser.parse_args()
    source = json.loads(args.gate_logits_json.read_text(encoding="utf-8"))
    if not isinstance(source, dict) or not isinstance(source.get("prompt"), str):
        raise ValueError("gate logits JSON must contain a string 'prompt'")
    logits = source.get("gate_logits_by_layer")
    if not isinstance(logits, dict):
        raise ValueError("gate logits JSON must contain 'gate_logits_by_layer' object")
    report = run(
        args.atlas_dir, args.output_dir, args.report,
        source["prompt"], logits, args.top_k, os.environ.get("HF_TOKEN"),
        source.get("gate_logits_origin", "caller_supplied"), args.materialize_layer,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
