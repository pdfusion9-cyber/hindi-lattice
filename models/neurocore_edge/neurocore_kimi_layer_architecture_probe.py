#!/usr/bin/env python3
"""Metadata-only probe of the pinned Kimi tensor map before transformer integration.

No tensor payload ranges are fetched and no remote model code is imported.
The report records exact tensor names/shapes/dtypes from the verified map.
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path
from typing import Any

from kimi_full_model_map_codec import decode_full_model_map

MODEL_ID = "moonshotai/Kimi-K3.1-Pro"
REVISION = "c51ef0766d2cef8b78c972f97710245f9866c939"


def classify_name(name: str) -> str:
    low = name.casefold()
    if any(token in low for token in ("embed_tokens", "tok_embeddings", "word_embeddings", ".wte")):
        return "token_embedding"
    if any(token in low for token in ("lm_head", "output_layer", "output_projection")):
        return "output_head"
    if any(token in low for token in ("linear_attn", "self_attn", "attention", "q_proj", "k_proj", "v_proj", "o_proj", "kda", "dsa", "conv1d")):
        return "attention_candidate"
    if any(token in low for token in ("norm", "layernorm", "rmsnorm")):
        return "normalization"
    if any(token in low for token in ("mlp", "feed_forward", "ffn")):
        return "feed_forward"
    if "gate.weight" in low or "router" in low:
        return "router"
    return "other"


def compact_row(name: str, row: dict[str, Any]) -> dict[str, Any]:
    return {
        "name": name,
        "shape": row.get("shape"),
        "dtype": row.get("dtype"),
        "storage_kind": row.get("storage_kind"),
        "role": row.get("role"),
        "expert": row.get("expert"),
        "shared_expert": row.get("shared_expert"),
        "shard": row.get("shard"),
        "payload_bytes": row.get("payload_bytes"),
        "category": classify_name(name),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--map", required=True)
    parser.add_argument("--layer", type=int, default=1)
    parser.add_argument("--output", default="kimi-layer-architecture-probe.json")
    args = parser.parse_args()
    if args.layer < 0:
        raise ValueError("layer must be non-negative")

    catalog = decode_full_model_map(args.map)
    if catalog.get("model_id") != MODEL_ID or catalog.get("revision") != REVISION:
        raise RuntimeError("tensor map is not the pinned Kimi model/revision")
    tensors = catalog.get("tensors")
    if not isinstance(tensors, dict):
        raise RuntimeError("decoded tensor map has no tensor inventory")

    by_layer: dict[int, list[tuple[str, dict[str, Any]]]] = collections.defaultdict(list)
    globals_: list[tuple[str, dict[str, Any]]] = []
    for name, row in tensors.items():
        if not isinstance(name, str) or not isinstance(row, dict):
            continue
        layer = row.get("layer")
        if type(layer) is int:
            by_layer[layer].append((name, row))
        elif layer is None:
            globals_.append((name, row))

    if args.layer not in by_layer:
        raise RuntimeError(f"layer {args.layer} is absent from the pinned tensor map")

    rows = by_layer[args.layer]
    non_expert = [(name, row) for name, row in rows
                  if row.get("expert") is None and row.get("role") != "routed_expert"]
    attention = [(name, row) for name, row in non_expert
                 if classify_name(name) == "attention_candidate"]
    norms = [(name, row) for name, row in non_expert
             if classify_name(name) == "normalization"]
    routers = [(name, row) for name, row in non_expert
               if classify_name(name) == "router"]
    embeddings = [(name, row) for name, row in globals_
                  if classify_name(name) == "token_embedding"]
    heads = [(name, row) for name, row in globals_
             if classify_name(name) == "output_head"]

    layer_summaries = {}
    for layer, items in sorted(by_layer.items()):
        roles = collections.Counter(str(row.get("role", "unknown")) for _, row in items)
        cats = collections.Counter(classify_name(name) for name, row in items
                                   if row.get("expert") is None)
        layer_summaries[str(layer)] = {
            "tensor_count": len(items),
            "non_expert_tensor_count": sum(1 for _, row in items if row.get("expert") is None),
            "role_counts": dict(sorted(roles.items())),
            "non_expert_name_categories": dict(sorted(cats.items())),
        }

    report = {
        "status": "PASS_PINNED_TENSOR_MAP_ARCHITECTURE_PROBE",
        "model_id": MODEL_ID,
        "revision": REVISION,
        "index_sha256": catalog.get("index_sha256"),
        "catalog_tensor_count": len(tensors),
        "catalog_shard_count": len(catalog.get("shards", {})),
        "layer_count_in_map": len(by_layer),
        "target_layer": args.layer,
        "target_layer_tensor_count": len(rows),
        "target_layer_non_expert_count": len(non_expert),
        "attention_candidate_count": len(attention),
        "normalization_count": len(norms),
        "router_count": len(routers),
        "token_embedding_candidate_count": len(embeddings),
        "output_head_candidate_count": len(heads),
        "attention_candidates": [compact_row(n, r) for n, r in sorted(attention)],
        "normalization_tensors": [compact_row(n, r) for n, r in sorted(norms)],
        "router_tensors": [compact_row(n, r) for n, r in sorted(routers)],
        "token_embedding_candidates": [compact_row(n, r) for n, r in sorted(embeddings)],
        "output_head_candidates": [compact_row(n, r) for n, r in sorted(heads)],
        "target_layer_non_expert_tensors": [compact_row(n, r) for n, r in sorted(non_expert)],
        "layer_summaries": layer_summaries,
        "safety": {
            "tensor_payload_bytes_downloaded": 0,
            "full_shard_downloaded": False,
            "remote_model_code_executed": False,
            "model_weights_modified": False,
        },
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
