#!/usr/bin/env python3
"""Audit every Kimi KDA layer against the pinned tensor-map metadata only.

The audit verifies the real checkpoint's required projection names, shapes,
dtypes, layer ownership and native storage role. It never reads weight payloads.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping

from kimi_full_model_map_codec import decode_full_model_map

MODEL_ID = "moonshotai/Kimi-K3.1-Pro"
REVISION = "c51ef0766d2cef8b78c972f97710245f9866c939"

KDA_SIGNATURES = (
    ".self_attn.q_conv1d.weight",
    ".self_attn.A_log",
    ".self_attn.f_a_proj.weight",
)


class KDAAuditError(ValueError):
    """Invalid pinned Kimi KDA tensor-map metadata."""


def expected_kda_tensors(
    hidden_size: int,
    num_heads: int,
    head_dim: int,
    conv_kernel_size: int,
) -> dict[str, tuple[str, list[int]]]:
    projection = num_heads * head_dim
    return {
        "q_proj.weight": ("BF16", [projection, hidden_size]),
        "k_proj.weight": ("BF16", [projection, hidden_size]),
        "v_proj.weight": ("BF16", [projection, hidden_size]),
        "q_conv1d.weight": ("F32", [projection, 1, conv_kernel_size]),
        "k_conv1d.weight": ("F32", [projection, 1, conv_kernel_size]),
        "v_conv1d.weight": ("F32", [projection, 1, conv_kernel_size]),
        "f_a_proj.weight": ("BF16", [head_dim, hidden_size]),
        "f_b_proj.weight": ("BF16", [projection, head_dim]),
        "b_proj.weight": ("BF16", [num_heads, hidden_size]),
        "A_log": ("F32", [head_dim]),
        "dt_bias": ("F32", [projection]),
        "g_proj.weight": ("BF16", [projection, hidden_size]),
        "o_norm.weight": ("F32", [head_dim]),
        "o_proj.weight": ("BF16", [hidden_size, projection]),
    }


def audit_kda_catalog(
    catalog: Mapping[str, Any],
    *,
    hidden_size: int = 7168,
    num_heads: int = 96,
    head_dim: int = 128,
    conv_kernel_size: int = 4,
    expected_kda_layers: int | None = 69,
) -> dict[str, Any]:
    if not isinstance(catalog, Mapping):
        raise KDAAuditError("catalog must be a mapping")
    if catalog.get("model_id") != MODEL_ID or catalog.get("revision") != REVISION:
        raise KDAAuditError("tensor map does not match the pinned Kimi model revision")
    tensors = catalog.get("tensors")
    if not isinstance(tensors, Mapping):
        raise KDAAuditError("catalog must contain a tensor mapping")
    dims = (hidden_size, num_heads, head_dim, conv_kernel_size)
    if any(type(value) is not int or value <= 0 for value in dims):
        raise KDAAuditError("all KDA geometry values must be positive integers")

    expected = expected_kda_tensors(*dims)
    layer_ids: set[int] = set()
    malformed_layer_records: list[str] = []
    for name, row in tensors.items():
        if not isinstance(name, str) or not isinstance(row, Mapping):
            continue
        if any(name.endswith(signature) for signature in KDA_SIGNATURES):
            layer = row.get("layer")
            if type(layer) is int and layer >= 0:
                layer_ids.add(layer)
            else:
                malformed_layer_records.append(name)

    issues: list[str] = []
    if malformed_layer_records:
        issues.extend(f"{name}: KDA signature has invalid layer metadata"
                      for name in malformed_layer_records[:25])
    ordered_layers = sorted(layer_ids)
    if expected_kda_layers is not None:
        if type(expected_kda_layers) is not int or expected_kda_layers < 1:
            raise KDAAuditError("expected_kda_layers must be a positive integer or None")
        if len(ordered_layers) != expected_kda_layers:
            issues.append(
                f"KDA layer count {len(ordered_layers)} != expected {expected_kda_layers}"
            )

    verified_tensor_count = 0
    audited_layers: list[dict[str, Any]] = []
    for layer in ordered_layers:
        root = f"language_model.model.layers.{layer}.self_attn."
        layer_issues: list[str] = []
        present = 0
        for suffix, (dtype, shape) in expected.items():
            key = root + suffix
            row = tensors.get(key)
            if not isinstance(row, Mapping):
                layer_issues.append(f"{key}: missing")
                continue
            present += 1
            checks = {
                "name": row.get("name") == key,
                "layer": row.get("layer") == layer,
                "role": row.get("role") == "attention",
                "storage_kind": row.get("storage_kind") == "native",
                "dtype": row.get("dtype") == dtype,
                "shape": row.get("shape") == shape,
                "expert": row.get("expert") is None,
            }
            failed = [field for field, ok in checks.items() if not ok]
            if failed:
                layer_issues.append(
                    f"{key}: metadata mismatch in {', '.join(failed)} "
                    f"(dtype={row.get('dtype')}, shape={row.get('shape')}, "
                    f"role={row.get('role')}, storage={row.get('storage_kind')})"
                )
            else:
                verified_tensor_count += 1
        if layer_issues:
            issues.extend(layer_issues)
        audited_layers.append({
            "layer": layer,
            "required_tensor_count": len(expected),
            "present_tensor_count": present,
            "verified": not layer_issues,
        })

    return {
        "status": "PASS_PINNED_KIMI_KDA_TENSOR_MAP_AUDIT" if not issues
                  else "FAIL_PINNED_KIMI_KDA_TENSOR_MAP_AUDIT",
        "model_id": MODEL_ID,
        "revision": REVISION,
        "catalog_tensor_count": len(tensors),
        "catalog_shard_count": len(catalog.get("shards", {}))
            if isinstance(catalog.get("shards", {}), Mapping) else None,
        "kda_layer_count": len(ordered_layers),
        "kda_layer_indices": ordered_layers,
        "expected_kda_layer_count": expected_kda_layers,
        "required_tensors_per_layer": len(expected),
        "verified_tensor_count": verified_tensor_count,
        "audited_layers": audited_layers,
        "issues": issues[:100],
        "safety": {
            "tensor_payload_bytes_read": 0,
            "tensor_payload_bytes_downloaded": 0,
            "full_shard_downloaded": False,
            "remote_model_code_executed": False,
            "model_weights_modified": False,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", required=True, type=Path)
    parser.add_argument("--output", default="kimi-kda-tensor-map-audit.json", type=Path)
    parser.add_argument("--expected-kda-layers", type=int, default=69)
    args = parser.parse_args()

    catalog = decode_full_model_map(args.map)
    report = audit_kda_catalog(
        catalog, expected_kda_layers=args.expected_kda_layers
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["status"].startswith("PASS_") else 1


if __name__ == "__main__":
    raise SystemExit(main())
