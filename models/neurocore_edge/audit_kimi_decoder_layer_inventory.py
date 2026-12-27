#!/usr/bin/env python3
"""Build an exact, metadata-only ordered decoder inventory for pinned Kimi.

Classification is conservative: KDA is identified only by the presence of
its verified q-convolution, A_log and factor-projection signatures. Other
attention-bearing layers are reported as NON_KDA_ATTENTION with their exact
tensor names; this tool does not guess DSA/MLA family labels.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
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

ATTENTION_FAMILY_MARKERS = (
    "q_a_proj", "q_b_proj", "kv_a_proj", "kv_b_proj",
    "qk_nope", "qk_rope", "indexer", "sparse_attn",
    "dsa", "mla", "linear_attn",
)


def _kind(name: str, row: Mapping[str, Any]) -> str:
    low = name.casefold()
    role = str(row.get("role", "")).casefold()
    if role == "routed_expert" or ".experts." in low or "routed_expert" in low:
        return "routed_expert"
    if role in {"shared_expert", "shared"} or "shared_expert" in low:
        return "shared_expert"
    if "norm" in low or role in {"normalization", "norm"}:
        return "normalization"
    if any(token in low for token in (
        "block_sparse_moe", ".router.", "router.", "gate.weight",
        "e_score_correction_bias",
    )) or role == "router":
        return "router"
    if role == "attention" or ".self_attn." in low or ".linear_attn." in low:
        return "attention"
    if any(token in low for token in (".mlp.", ".feed_forward.", ".ffn.")):
        return "feed_forward"
    if any(token in low for token in (
        "embed_tokens", "tok_embeddings", "word_embeddings", ".wte",
    )):
        return "token_embedding"
    if any(token in low for token in ("lm_head", "output_layer", "output_projection")):
        return "output_head"
    return "other"


def audit_decoder_inventory(
    catalog: Mapping[str, Any],
    *,
    expected_layer_count: int | None = 93,
    expected_kda_layer_count: int | None = 69,
) -> dict[str, Any]:
    if not isinstance(catalog, Mapping):
        raise ValueError("catalog must be a mapping")
    if catalog.get("model_id") != MODEL_ID or catalog.get("revision") != REVISION:
        raise ValueError("catalog does not match the pinned Kimi model revision")
    tensors = catalog.get("tensors")
    if not isinstance(tensors, Mapping):
        raise ValueError("catalog must contain a tensor mapping")

    by_layer: dict[int, list[tuple[str, Mapping[str, Any]]]] = {}
    globals_: list[tuple[str, Mapping[str, Any]]] = []
    malformed: list[str] = []
    for name, row in tensors.items():
        if not isinstance(name, str) or not isinstance(row, Mapping):
            malformed.append(str(name))
            continue
        layer = row.get("layer")
        if layer is None:
            globals_.append((name, row))
        elif type(layer) is int and layer >= 0:
            by_layer.setdefault(layer, []).append((name, row))
        else:
            malformed.append(name)

    summaries: list[dict[str, Any]] = []
    kda_layers: list[int] = []
    non_kda_attention_layers: list[int] = []
    no_attention_layers: list[int] = []

    for layer_index in sorted(by_layer):
        rows = sorted(by_layer[layer_index], key=lambda item: item[0])
        names = [name for name, _ in rows]
        kinds = Counter(_kind(name, row) for name, row in rows)
        attention = [
            {"name": name, "shape": row.get("shape"), "dtype": row.get("dtype"),
             "storage_kind": row.get("storage_kind"), "role": row.get("role")}
            for name, row in rows if _kind(name, row) == "attention"
        ]
        norm_names = [name for name, row in rows if _kind(name, row) == "normalization"]
        router_names = [name for name, row in rows if _kind(name, row) == "router"]
        moe_names = [
            name for name, row in rows
            if _kind(name, row) in {"router", "routed_expert", "shared_expert"}
        ]
        present_signatures = [
            suffix for suffix in KDA_SIGNATURES
            if any(name.endswith(suffix) for name in names)
        ]
        is_kda = len(present_signatures) == len(KDA_SIGNATURES)
        if is_kda:
            family = "KDA_LINEAR_ATTENTION"
            kda_layers.append(layer_index)
        elif attention:
            family = "NON_KDA_ATTENTION_UNCLASSIFIED"
            non_kda_attention_layers.append(layer_index)
        else:
            family = "NO_ATTENTION_TENSORS_FOUND"
            no_attention_layers.append(layer_index)

        family_markers = sorted({
            marker for name in names for marker in ATTENTION_FAMILY_MARKERS
            if marker in name.casefold()
        })
        summaries.append({
            "layer": layer_index,
            "tensor_count": len(rows),
            "component_counts": dict(sorted(kinds.items())),
            "attention_family": family,
            "kda_signature_matches": present_signatures,
            "attention_family_markers": family_markers,
            "attention_tensor_count": len(attention),
            "attention_tensors": attention,
            "normalization_tensor_names": norm_names,
            "router_tensor_names": router_names,
            "moe_component_tensor_count": len(moe_names),
            "normalization_tensor_count": len(norm_names),
            "all_tensor_names": names,
        })

    global_components = Counter(_kind(name, row) for name, row in globals_)
    issues: list[str] = []
    if malformed:
        issues.append(f"{len(malformed)} tensor rows have malformed layer metadata")
    if expected_layer_count is not None and len(by_layer) != expected_layer_count:
        issues.append(
            f"decoder layer count {len(by_layer)} != expected {expected_layer_count}"
        )
    if expected_kda_layer_count is not None and len(kda_layers) != expected_kda_layer_count:
        issues.append(
            f"KDA layer count {len(kda_layers)} != expected {expected_kda_layer_count}"
        )
    if no_attention_layers:
        issues.append(
            "layers without identified attention tensors: "
            + ",".join(map(str, no_attention_layers))
        )

    return {
        "status": "PASS_PINNED_KIMI_DECODER_LAYER_INVENTORY" if not issues
                  else "FAIL_PINNED_KIMI_DECODER_LAYER_INVENTORY",
        "model_id": MODEL_ID,
        "revision": REVISION,
        "catalog_tensor_count": len(tensors),
        "catalog_shard_count": len(catalog.get("shards", {}))
            if isinstance(catalog.get("shards"), Mapping) else None,
        "decoder_layer_count": len(by_layer),
        "decoder_layer_indices": sorted(by_layer),
        "kda_layer_count": len(kda_layers),
        "kda_layer_indices": kda_layers,
        "non_kda_attention_layer_count": len(non_kda_attention_layers),
        "non_kda_attention_layer_indices": non_kda_attention_layers,
        "no_attention_layer_indices": no_attention_layers,
        "global_tensor_count": len(globals_),
        "global_component_counts": dict(sorted(global_components.items())),
        "layer_summaries": summaries,
        "issues": issues,
        "execution_readiness": {
            "mapped_kda_reference_runtime_exists": True,
            "non_kda_attention_runtime_complete": False,
            "full_decoder_residual_and_norm_path_complete": False,
            "embedding_and_output_head_path_complete": False,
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", required=True, type=Path)
    parser.add_argument("--output", default="kimi-decoder-layer-inventory.json", type=Path)
    parser.add_argument("--expected-layers", type=int, default=93)
    parser.add_argument("--expected-kda-layers", type=int, default=69)
    args = parser.parse_args()
    catalog = decode_full_model_map(args.map)
    report = audit_decoder_inventory(
        catalog,
        expected_layer_count=args.expected_layers,
        expected_kda_layer_count=args.expected_kda_layers,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["status"].startswith("PASS_") else 1


if __name__ == "__main__":
    raise SystemExit(main())
