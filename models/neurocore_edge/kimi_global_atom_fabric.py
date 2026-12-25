#!/usr/bin/env python3
"""Build a complete Kimi tensor map and produce map-driven on-demand load plans.

This is the metadata/scheduler layer for the Global Canonical Atom Fabric.
It deliberately does not pretend to decode the future atom archive: the map
identifies every source tensor and the scheduler selects the exact records a
real Kimi forward pass requests after each layer's router has selected experts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from collections import OrderedDict, Counter
from pathlib import Path
from typing import Any, Callable, Iterable

MODEL_ID = "moonshotai/Kimi-K3.1-Pro"
REVISION = "c51ef0766d2cef8b78c972f97710245f9866c939"
EXPECTED_INDEX_SHA256 = "6500b553254ae3955e19bbf93d8cf3eee17101df4430493b33ce44d8ea1e2925"

_LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)(?:\.|$)", re.IGNORECASE)
_EXPERT_RE = re.compile(r"(?:^|\.)(?:experts|routed_experts)\.(\d+)(?:\.|$)", re.IGNORECASE)


def classify_tensor_key(key: str) -> dict[str, Any]:
    """Classify names conservatively; unknown names remain in the layer plan."""
    lowered = key.casefold()
    layer_match = _LAYER_RE.search(key)
    layer = int(layer_match.group(1)) if layer_match else None

    shared_match = re.search(r"(?:^|\.)(?:shared_experts|shared_expert)(?:\.(\d+))?(?:\.|$)", key, re.I)
    expert_match = _EXPERT_RE.search(key)
    if any(token in lowered for token in ("vision", "moonvit", "visual")):
        role = "vision"
    elif shared_match:
        role = "shared_expert"
    elif expert_match and "shared_expert" not in lowered and "shared_experts" not in lowered:
        role = "routed_expert"
    elif "block_sparse_moe.routed_expert_" in lowered:
        role = "routed_latent"
    elif any(token in lowered for token in ("router", "block_sparse_moe.gate", "expert_gate")):
        role = "router"
    elif any(token in lowered for token in ("self_attn", "attention", ".kda.", ".mla.", ".dsa.", "indexer")):
        role = "attention"
    elif any(token in lowered for token in ("embed_tokens", "tok_embeddings", "word_embeddings")):
        role = "embedding"
    elif "lm_head" in lowered or "output_projection" in lowered:
        role = "output_head"
    elif "mm_projector." in lowered:
        role = "multimodal_projector"
    elif "res_proj." in lowered or "res_proj" in lowered:
        role = "residual_projection"
    elif lowered.endswith("norm.weight") or "layernorm.weight" in lowered:
        role = "normalization"
    elif any(token in lowered for token in (".mlp.", "dense_h_to_4h", "dense_4h_to_h")):
        role = "mlp"
    else:
        role = "other"

    expert = int(expert_match.group(1)) if expert_match and role == "routed_expert" else None
    shared_expert = int(shared_match.group(1)) if shared_match and shared_match.group(1) is not None else None
    return {
        "role": role,
        "layer": layer,
        "expert": expert,
        "shared_expert": shared_expert,
    }


def _validate_shape_and_offsets(key: str, meta: dict[str, Any]) -> tuple[list[int], list[int], int]:
    shape = meta.get("shape")
    offsets = meta.get("data_offsets")
    if not isinstance(shape, list) or not shape or not isinstance(offsets, list) or len(offsets) != 2:
        raise ValueError(f"{key}: malformed Safetensors shape/data_offsets")
    if any(isinstance(x, bool) or not isinstance(x, int) or x <= 0 for x in shape):
        raise ValueError(f"{key}: shape must contain positive integers")
    if any(isinstance(x, bool) or not isinstance(x, int) or x < 0 for x in offsets):
        raise ValueError(f"{key}: offsets must contain nonnegative integers")
    if offsets[1] < offsets[0]:
        raise ValueError(f"{key}: reversed data offsets")
    import math
    byte_count = offsets[1] - offsets[0]
    if byte_count != math.prod(shape) * _dtype_itemsize(meta.get("dtype")):
        # Packed U8 tensors and all ordinary safetensors dtypes are byte-sized
        # or wider; dtype width is checked explicitly rather than inferred from
        # a model-wide quantization setting.
        raise ValueError(f"{key}: shape/dtype byte count does not match data_offsets")
    return [int(x) for x in shape], [int(x) for x in offsets], byte_count


def _dtype_itemsize(dtype: Any) -> int:
    widths = {
        "BOOL": 1, "U8": 1, "I8": 1,
        "F8_E4M3": 1, "F8_E5M2": 1,
        "U16": 2, "I16": 2, "F16": 2, "BF16": 2,
        "U32": 4, "I32": 4, "F32": 4,
        "U64": 8, "I64": 8, "F64": 8,
    }
    if dtype not in widths:
        raise ValueError(f"unsupported or unknown Safetensors dtype {dtype!r}")
    return widths[dtype]


def build_tensor_catalog(
    config: dict[str, Any],
    index: dict[str, Any],
    *,
    revision: str = REVISION,
    config_sha256: str | None = None,
    index_sha256: str | None = None,
    headers: dict[str, tuple[dict[str, Any], int, int]] | None = None,
) -> dict[str, Any]:
    """Build a complete indexed tensor map; optionally validate all shard headers."""
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError("Safetensors index has no nonempty weight_map")

    tensor_records: dict[str, dict[str, Any]] = {}
    shard_to_keys: dict[str, list[str]] = {}
    for key, shard in weight_map.items():
        if not isinstance(key, str) or not key or not isinstance(shard, str) or not shard:
            raise ValueError("weight_map contains an invalid tensor key or shard")
        if shard.startswith("/") or ".." in Path(shard).parts:
            raise ValueError(f"{key}: unsafe shard path {shard!r}")
        role = classify_tensor_key(key)
        storage_kind = (
            "mxfp4_packed"
            if key.endswith(".weight_packed")
            else "mxfp4_e8m0_scale"
            if key.endswith(".weight_scale")
            else "native"
        )
        tensor_records[key] = {"name": key, "shard": shard, "storage_kind": storage_kind, **role}
        shard_to_keys.setdefault(shard, []).append(key)

    shard_records: dict[str, dict[str, Any]] = {}
    total_payload_bytes = 0
    if headers is not None:
        if set(headers) != set(shard_to_keys):
            missing = sorted(set(shard_to_keys) - set(headers))
            extra = sorted(set(headers) - set(shard_to_keys))
            raise ValueError(f"shard header inventory mismatch; missing={missing[:5]}, extra={extra[:5]}")
        for shard, expected_keys in shard_to_keys.items():
            header, data_start, shard_size = headers[shard]
            if not isinstance(header, dict) or data_start < 8 or shard_size < data_start:
                raise ValueError(f"{shard}: malformed header boundary metadata")
            actual_keys = set(header) - {"__metadata__"}
            if actual_keys != set(expected_keys):
                missing = sorted(set(expected_keys) - actual_keys)
                extra = sorted(actual_keys - set(expected_keys))
                raise ValueError(f"{shard}: index/header tensor inventory mismatch; missing={missing[:5]}, extra={extra[:5]}")
            shard_payload = 0
            for key in expected_keys:
                meta = header[key]
                if not isinstance(meta, dict):
                    raise ValueError(f"{key}: invalid Safetensors tensor metadata")
                shape, offsets, byte_count = _validate_shape_and_offsets(key, meta)
                if offsets[1] > shard_size - data_start:
                    raise ValueError(f"{key}: data range exceeds shard boundary")
                record = tensor_records[key]
                record.update({
                    "dtype": meta["dtype"],
                    "shape": shape,
                    "data_offsets": offsets,
                    "payload_start": data_start + offsets[0],
                    "payload_end": data_start + offsets[1],
                    "payload_bytes": byte_count,
                })
                shard_payload += byte_count
            shard_records[shard] = {
                "shard_size": shard_size,
                "data_start": data_start,
                "tensor_count": len(expected_keys),
                "payload_bytes": shard_payload,
            }
            total_payload_bytes += shard_payload

    role_counts = Counter(record["role"] for record in tensor_records.values())
    layer_records: dict[str, dict[str, Any]] = {}
    for key, record in tensor_records.items():
        if record["layer"] is None:
            continue
        item = layer_records.setdefault(str(record["layer"]), {
            "tensor_count": 0, "role_counts": Counter(), "expert_ids": set()
        })
        item["tensor_count"] += 1
        item["role_counts"][record["role"]] += 1
        if record["expert"] is not None:
            item["expert_ids"].add(record["expert"])

    for layer in layer_records.values():
        layer["role_counts"] = dict(sorted(layer["role_counts"].items()))
        layer["expert_ids"] = sorted(layer["expert_ids"])

    text_config = config.get("text_config") or {}
    architecture_fields = (
        "model_type", "num_hidden_layers", "num_experts", "num_experts_per_tok",
        "num_shared_experts", "vocab_size", "hidden_size", "intermediate_size",
        "num_attention_heads", "max_position_embeddings", "layer_types",
    )
    architecture = {
        key: text_config[key] for key in architecture_fields if key in text_config
    }
    architecture["root_model_type"] = config.get("model_type")
    architecture["architectures"] = config.get("architectures", [])
    return {
        "schema": "neurocore.kimi.global_atom_fabric.tensor_map.v1",
        "model_id": MODEL_ID,
        "revision": revision,
        "config_sha256": config_sha256,
        "index_sha256": index_sha256,
        "architecture": architecture,
        "quantization_config": text_config.get("quantization_config", config.get("quantization_config")),
        "tensor_count": len(tensor_records),
        "shard_count": len(shard_to_keys),
        "role_counts": dict(sorted(role_counts.items())),
        "indexed_payload_bytes": total_payload_bytes if headers is not None else None,
        "headers_validated": headers is not None,
        "layers": {key: layer_records[key] for key in sorted(layer_records, key=int)},
        "shards": shard_records,
        "tensors": tensor_records,
    }


def plan_layer_loads(
    catalog: dict[str, Any],
    layer_index: int,
    selected_expert_ids: Iterable[int] = (),
) -> list[str]:
    """Return all non-routed layer tensors plus only router-selected experts.

    The caller must supply IDs emitted by the actual layer router. Prompt text
    must never be used as a substitute for the model's routing computation.
    """
    expert_ids = set(selected_expert_ids)
    if any(isinstance(x, bool) or not isinstance(x, int) or x < 0 or x >= 896 for x in expert_ids):
        raise ValueError("selected expert IDs must be integers in 0..895")
    selected = []
    for key, record in catalog.get("tensors", {}).items():
        if record.get("layer") != layer_index:
            continue
        if record.get("role") == "routed_expert":
            if record.get("expert") in expert_ids:
                selected.append(key)
        else:
            # Attention, router, shared experts, dense MLP and unknown layer
            # tensors are retained; never silently drop an unfamiliar role.
            selected.append(key)
    return sorted(selected)


def plan_forward_loads(
    catalog: dict[str, Any],
    expert_routing_by_layer: dict[int, Iterable[int]],
) -> dict[str, Any]:
    """Plan global tensors and layer tensors from actual per-layer router output."""
    tensors = catalog.get("tensors", {})
    global_keys = sorted(key for key, record in tensors.items() if record.get("layer") is None)
    layers = {}
    for layer in sorted(expert_routing_by_layer):
        layers[str(layer)] = plan_layer_loads(
            catalog, layer, expert_routing_by_layer[layer]
        )
    return {
        "global_tensor_keys": global_keys,
        "layers": layers,
        "routing_source": "actual_model_router_outputs",
    }


class BoundedWeightBuffer:
    """Byte-bounded LRU for reconstructed weight blocks; not a model decoder."""
    def __init__(self, capacity_bytes: int):
        if isinstance(capacity_bytes, bool) or capacity_bytes <= 0:
            raise ValueError("capacity_bytes must be a positive integer")
        self.capacity_bytes = int(capacity_bytes)
        self._items: OrderedDict[str, bytes] = OrderedDict()
        self.current_bytes = 0
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def get(self, key: str, loader: Callable[[], bytes]) -> bytes:
        if key in self._items:
            self.hits += 1
            self._items.move_to_end(key)
            return self._items[key]
        self.misses += 1
        value = loader()
        if not isinstance(value, (bytes, bytearray, memoryview)):
            raise TypeError("weight block loader must return bytes-like data")
        immutable = bytes(value)
        size = len(immutable)
        if size > self.capacity_bytes:
            return immutable
        while self._items and self.current_bytes + size > self.capacity_bytes:
            _, old = self._items.popitem(last=False)
            self.current_bytes -= len(old)
            self.evictions += 1
        self._items[key] = immutable
        self.current_bytes += size
        return immutable

    def clear(self) -> None:
        self._items.clear()
        self.current_bytes = 0

    def stats(self) -> dict[str, int]:
        return {
            "capacity_bytes": self.capacity_bytes,
            "current_bytes": self.current_bytes,
            "entries": len(self._items),
            "hits": self.hits,
            "misses": self.misses,
            "evictions": self.evictions,
        }


def build_remote_catalog(output_path: Path, token: str | None = None,
                         validate_all_headers: bool = True) -> dict[str, Any]:
    """Fetch pinned config/index and optionally every Safetensors header only."""
    from huggingface_hub import HfApi, hf_hub_download
    from kimi_live_checkpoint_probe import read_header, validate_config

    info = HfApi(token=token).model_info(MODEL_ID, revision=REVISION)
    if info.sha != REVISION:
        raise ValueError(f"Hub revision mismatch: {info.sha} != {REVISION}")
    config_path = Path(hf_hub_download(MODEL_ID, "config.json", revision=REVISION, token=token))
    index_path = Path(hf_hub_download(MODEL_ID, "model.safetensors.index.json",
                                      revision=REVISION, token=token))
    config_bytes, index_bytes = config_path.read_bytes(), index_path.read_bytes()
    config_sha = hashlib.sha256(config_bytes).hexdigest()
    index_sha = hashlib.sha256(index_bytes).hexdigest()
    if index_sha != EXPECTED_INDEX_SHA256:
        raise ValueError(f"pinned index SHA mismatch: {index_sha}")
    config = json.loads(config_bytes)
    validate_config(config)
    index = json.loads(index_bytes)
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict):
        raise ValueError("Safetensors index weight_map is missing")

    headers = None
    if validate_all_headers:
        headers = {}
        for shard in sorted(set(weight_map.values())):
            headers[shard] = read_header(MODEL_ID, shard, token)

    catalog = build_tensor_catalog(
        config, index, revision=REVISION, config_sha256=config_sha,
        index_sha256=index_sha, headers=headers,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(catalog, sort_keys=True, separators=(",", ":")) + "\n",
                           encoding="utf-8")
    return catalog


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=Path("artifacts/kimi-full-global-atom-map.json"))
    parser.add_argument("--token", default=os.environ.get("HF_TOKEN"))
    parser.add_argument("--skip-header-validation", action="store_true",
                        help="map the index only; does not validate every shard header")
    args = parser.parse_args()
    catalog = build_remote_catalog(
        args.output, args.token, validate_all_headers=not args.skip_header_validation
    )
    summary = {
        key: catalog[key] for key in (
            "schema", "model_id", "revision", "tensor_count", "shard_count",
            "role_counts", "indexed_payload_bytes", "headers_validated",
        )
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
