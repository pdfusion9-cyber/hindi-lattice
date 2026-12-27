#!/usr/bin/env python3
"""Validate pinned Kimi non-KDA attention tensor metadata; no weight payloads.

This audits the 24 layers whose map signatures contain q_a/q_b, kv_a/kv_b
and the sparse indexer. It deliberately does not claim to implement attention.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping

MODEL_ID = "moonshotai/Kimi-K3.1-Pro"
REVISION = "c51ef0766d2cef8b78c972f97710245f9866c939"
EXPECTED_NON_KDA_LAYERS = (
    3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47,
    51, 55, 59, 63, 67, 71, 75, 79, 83, 87, 91, 92,
)
EXPECTED_ATTENTION_SHAPES = {
    "self_attention_res_proj.weight": [1, 7168],
    "self_attn.g_proj.weight": [12288, 7168],
    "self_attn.indexer.weights_proj.weight": [32, 7168],
    "self_attn.indexer.wk.weight": [128, 7168],
    "self_attn.indexer.wq_b.weight": [4096, 1536],
    "self_attn.kv_a_proj_with_mqa.weight": [576, 7168],
    "self_attn.kv_b_proj.weight": [24576, 512],
    "self_attn.o_proj.weight": [7168, 12288],
    "self_attn.q_a_proj.weight": [1536, 7168],
    "self_attn.q_b_proj.weight": [18432, 1536],
}
KDA_SIGNATURES = (
    "self_attn.q_conv1d.weight",
    "self_attn.A_log",
    "self_attn.f_a_proj.weight",
)


def audit_non_kda_attention_contract(
    catalog: Mapping[str, Any],
    *,
    expected_layer_indices: tuple[int, ...] = EXPECTED_NON_KDA_LAYERS,
) -> dict[str, Any]:
    if not isinstance(catalog, Mapping):
        raise ValueError("catalog must be a mapping")
    if catalog.get("model_id") != MODEL_ID or catalog.get("revision") != REVISION:
        raise ValueError("catalog does not match the pinned Kimi model revision")
    tensors = catalog.get("tensors")
    if not isinstance(tensors, Mapping):
        raise ValueError("catalog must contain a tensor mapping")
    if not expected_layer_indices or len(set(expected_layer_indices)) != len(expected_layer_indices):
        raise ValueError("expected layer indices must be non-empty and unique")
    if any(type(layer) is not int or layer < 0 for layer in expected_layer_indices):
        raise ValueError("layer indices must be non-negative integers")

    issues: list[str] = []
    reports: list[dict[str, Any]] = []
    verified_total = 0

    for layer in expected_layer_indices:
        prefix = f"language_model.model.layers.{layer}."
        present: list[str] = []
        mismatches: list[dict[str, Any]] = []
        kda_found = [prefix + suffix for suffix in KDA_SIGNATURES
                     if prefix + suffix in tensors]
        for suffix, expected_shape in EXPECTED_ATTENTION_SHAPES.items():
            name = prefix + suffix
            row = tensors.get(name)
            if not isinstance(row, Mapping):
                mismatches.append({"name": name, "problems": ["missing"]})
                continue
            present.append(name)
            problems: list[str] = []
            if row.get("name", name) != name:
                problems.append("tensor name does not match map key")
            if row.get("layer") != layer:
                problems.append(f"layer metadata {row.get('layer')!r} != {layer}")
            if row.get("role") != "attention":
                problems.append(f"role {row.get('role')!r} != 'attention'")
            if row.get("shape") != expected_shape:
                problems.append(f"shape {row.get('shape')!r} != {expected_shape!r}")
            if row.get("dtype") != "BF16":
                problems.append(f"dtype {row.get('dtype')!r} != 'BF16'")
            if row.get("storage_kind") != "native":
                problems.append(
                    f"storage_kind {row.get('storage_kind')!r} != 'native'"
                )
            if row.get("expert") is not None:
                problems.append("attention tensor unexpectedly assigned to an expert")
            if problems:
                mismatches.append({"name": name, "problems": problems})

        valid_present = len(present) - sum(
            1 for item in mismatches if item["name"] in present
        )
        verified_total += valid_present
        if kda_found:
            issues.append(f"layer {layer}: conflicting KDA signatures: {kda_found}")
        if mismatches:
            issues.append(f"layer {layer}: {len(mismatches)} tensor contract mismatch(es)")
        reports.append({
            "layer": layer,
            "attention_tensor_count": len(present),
            "verified_tensor_count": valid_present,
            "status": "PASS" if not mismatches and not kda_found else "FAIL",
            "mismatches": mismatches,
            "kda_signature_conflicts": kda_found,
        })

    expected_total = len(expected_layer_indices) * len(EXPECTED_ATTENTION_SHAPES)
    return {
        "status": "PASS_KIMI_NON_KDA_ATTENTION_TENSOR_CONTRACT" if not issues
                  else "FAIL_KIMI_NON_KDA_ATTENTION_TENSOR_CONTRACT",
        "model_id": MODEL_ID,
        "revision": REVISION,
        "attention_family_signature": "NON_KDA_QA_KVA_WITH_INDEXER",
        "expected_non_kda_layer_count": len(expected_layer_indices),
        "expected_layer_indices": list(expected_layer_indices),
        "expected_attention_tensors_per_layer": len(EXPECTED_ATTENTION_SHAPES),
        "expected_attention_tensor_count": expected_total,
        "verified_attention_tensor_count": verified_total,
        "shape_contract": EXPECTED_ATTENTION_SHAPES,
        "layers": reports,
        "issues": issues,
        "execution_readiness": {
            "metadata_contract_verified": not issues,
            "non_kda_attention_cpu_runtime_implemented": False,
            "indexer_computation_implemented": False,
            "full_decoder_residual_and_norm_path_complete": False,
            "full_transformer_generation_ready": False,
        },
        "safety": {
            "tensor_payload_bytes_read": 0,
            "tensor_payload_bytes_downloaded": 0,
            "full_shard_downloaded": False,
            "remote_model_code_executed": False,
            "model_weights_modified": False,
        },
    }


def main() -> int:
    from kimi_full_model_map_codec import decode_full_model_map

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", required=True, type=Path)
    parser.add_argument(
        "--output", type=Path,
        default=Path("kimi-non-kda-attention-contract.json"),
    )
    args = parser.parse_args()
    report = audit_non_kda_attention_contract(decode_full_model_map(args.map))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["status"].startswith("PASS_") else 1


if __name__ == "__main__":
    raise SystemExit(main())
