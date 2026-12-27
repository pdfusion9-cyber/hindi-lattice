#!/usr/bin/env python3
"""Build a metadata-only ordered execution plan for the pinned 93-layer Kimi decoder.

This is a planning/contract artifact, not a full decoder runtime. It reuses the
verified tensor inventory and explicitly records which runtime pieces still
block end-to-end hidden-state chaining and text generation.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping

from audit_kimi_decoder_layer_inventory import (
    MODEL_ID,
    REVISION,
    audit_decoder_inventory,
)

NON_KDA_LAYER_INDICES = (
    3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47,
    51, 55, 59, 63, 67, 71, 75, 79, 83, 87, 91, 92,
)

LAYER_BLOCKERS = (
    "full_decoder_pre_attention_norm_and_residual_wiring",
    "full_decoder_post_attention_norm_and_residual_wiring",
    "feed_forward_or_moe_execution_and_residual_wiring",
    "ordered_hidden_state_chaining_between_decoder_layers",
)


def build_decoder_execution_plan(catalog: Mapping[str, Any]) -> dict[str, Any]:
    """Create an ordered 93-stage plan without reading or downloading weights."""
    inventory = audit_decoder_inventory(
        catalog, expected_layer_count=93, expected_kda_layer_count=69
    )
    if not inventory["status"].startswith("PASS_"):
        raise ValueError("pinned decoder inventory did not pass: " + "; ".join(inventory["issues"]))

    summaries = inventory["layer_summaries"]
    if len(summaries) != 93:
        raise ValueError(f"expected 93 layer summaries, got {len(summaries)}")

    stages: list[dict[str, Any]] = []
    for expected_index, summary in enumerate(summaries):
        layer = summary["layer"]
        if layer != expected_index:
            raise ValueError(
                f"decoder layer order is not contiguous at position {expected_index}: found {layer}"
            )

        family = summary["attention_family"]
        if family == "KDA_LINEAR_ATTENTION":
            attention_backend = "KDA_CPU_REFERENCE"
            layer_attention_payload_smoke = layer in (1, 2)
        elif family == "NON_KDA_ATTENTION_UNCLASSIFIED":
            attention_backend = "DSA_MLA_CPU_REFERENCE"
            layer_attention_payload_smoke = layer == 3
        else:
            raise ValueError(f"layer {layer}: unsupported or missing attention family {family!r}")

        components = summary["component_counts"]
        stages.append({
            "stage": expected_index,
            "layer_index": layer,
            "attention_family": family,
            "attention_backend_reference": attention_backend,
            "attention_tensor_count": summary["attention_tensor_count"],
            "attention_tensor_names": [row["name"] for row in summary["attention_tensors"]],
            "attention_family_markers": summary["attention_family_markers"],
            "normalization_tensor_count": summary["normalization_tensor_count"],
            "normalization_tensor_names": summary["normalization_tensor_names"],
            "router_tensor_names": summary["router_tensor_names"],
            "component_counts": components,
            "routed_or_shared_expert_tensor_count": summary["moe_component_tensor_count"],
            "real_checkpoint_attention_payload_smoke_verified": layer_attention_payload_smoke,
            "hidden_state_input_contract": "previous_decoder_stage_output",
            "hidden_state_output_contract": "next_decoder_stage_input",
            "stage_executable_end_to_end": False,
            "blockers": list(LAYER_BLOCKERS),
        })

    globals_by_component = inventory["global_component_counts"]
    global_names = sorted(
        name for name, row in catalog["tensors"].items()
        if row.get("layer") is None
    )
    embedding_names = [
        name for name in global_names
        if any(token in name.casefold() for token in (
            "embed_tokens", "tok_embeddings", "word_embeddings", ".wte",
        ))
    ]
    output_head_names = [
        name for name in global_names
        if any(token in name.casefold() for token in (
            "lm_head", "output_layer", "output_projection",
        ))
    ]
    global_norm_names = [
        name for name in global_names
        if "norm" in name.casefold()
    ]

    kda_layers = inventory["kda_layer_indices"]
    non_kda_layers = inventory["non_kda_attention_layer_indices"]
    return {
        "status": "PASS_KIMI_ORDERED_DECODER_EXECUTION_PLAN",
        "model_id": MODEL_ID,
        "revision": REVISION,
        "layer_count": len(stages),
        "layer_indices": [row["layer_index"] for row in stages],
        "kda_layer_count": len(kda_layers),
        "kda_layer_indices": kda_layers,
        "non_kda_attention_layer_count": len(non_kda_layers),
        "non_kda_attention_layer_indices": non_kda_layers,
        "ordered_execution_plan": stages,
        "global_components": {
            "component_counts": globals_by_component,
            "global_tensor_count": len(global_names),
            "embedding_tensor_names": embedding_names,
            "output_head_tensor_names": output_head_names,
            "global_normalization_tensor_names": global_norm_names,
            "embedding_execution_ready": False,
            "output_head_execution_ready": False,
        },
        "integration_readiness": {
            "kda_attention_reference_available": True,
            "dsa_mla_attention_reference_available": True,
            "full_93_layer_attention_payloads_smoke_verified": False,
            "all_layer_pre_norm_and_residual_paths_wired": False,
            "all_layer_post_attention_norm_paths_wired": False,
            "all_layer_mlp_moe_paths_wired": False,
            "ordered_hidden_state_chaining_wired": False,
            "embedding_and_output_head_runtime_wired": False,
            "full_decoder_forward_ready": False,
            "autoregressive_text_generation_ready": False,
        },
        "next_integration_order": [
            "implement_and_test exact per-family attention input/output adapters",
            "wire checkpoint pre-attention norm and residual addition",
            "wire checkpoint post-attention norm and MLP/MoE residual block",
            "chain actual hidden states strictly from layer 0 through layer 92",
            "wire token embedding, final norm and output head",
            "validate next-token logits before autoregressive generation",
        ],
        "safety": {
            "metadata_only": True,
            "tensor_payload_bytes_read": 0,
            "tensor_payload_bytes_downloaded": 0,
            "full_shard_downloaded": False,
            "model_weights_modified": False,
            "synthetic_hidden_inputs_used": False,
            "attention_outputs_chained": False,
            "full_decoder_forward_executed": False,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", type=Path, required=True)
    parser.add_argument(
        "--output", type=Path,
        default=Path("kimi-decoder-execution-plan.json"),
    )
    args = parser.parse_args()
    from kimi_full_model_map_codec import decode_full_model_map

    report = build_decoder_execution_plan(decode_full_model_map(args.map))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
