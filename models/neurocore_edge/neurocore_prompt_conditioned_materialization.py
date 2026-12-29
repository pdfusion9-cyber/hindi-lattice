#!/usr/bin/env python3
"""Materialize only prompt-conditioned MoE weights selected by per-layer gate logits."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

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
) -> dict[str, Any]:
    if gate_logits_origin not in ("caller_supplied", "deterministic_workflow_fixture"):
        raise ValueError("gate_logits_origin must identify a supported evidence source")
    route = build_prompt_conditioned_route(prompt, gate_logits_by_layer, top_k)
    layer_requests = [
        (row["layer_index"], row["active_expert_ids"])
        for row in route["route_trace"]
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
            "The router selects experts only from supplied gate logits. "
            "A genuine prompt-conditioned inference caller must compute these logits "
            "from the current prompt's hidden states at each MoE layer. "
            "Workflow-fixture logits validate the route/materializer interface only."
        ),
    }
    path = Path(report_path).expanduser().resolve()
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--atlas-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--gate-logits-json", type=Path, required=True,
                        help="JSON object with prompt and gate_logits_by_layer")
    parser.add_argument("--top-k", type=int, default=2)
    args = parser.parse_args()
    source = json.loads(args.gate_logits_json.read_text(encoding="utf-8"))
    if not isinstance(source, dict) or not isinstance(source.get("prompt"), str):
        raise ValueError("gate logits JSON must contain a string 'prompt'")
    logits = source.get("gate_logits_by_layer")
    if not isinstance(logits, dict):
        raise ValueError("gate logits JSON must contain 'gate_logits_by_layer' object")
    origin = source.get("gate_logits_origin", "caller_supplied")
    report = run(
        args.atlas_dir, args.output_dir, args.report,
        source["prompt"], logits, args.top_k, os.environ.get("HF_TOKEN"), origin,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
