#!/usr/bin/env python3
"""Create the complete pinned Kimi tensor locator map from 20 worker manifests.

Every tensor name, shape, dtype, layer/expert role, source shard and byte range
is encoded. Weight payload bytes are deliberately not downloaded or embedded.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from collections import Counter
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi, hf_hub_download
from kimi_global_atom_fabric import EXPECTED_INDEX_SHA256, MODEL_ID, REVISION, classify_tensor_key
from kimi_full_model_map_codec import decode_full_model_map, encode_full_model_map
from open_model_weight_reader import DTYPE_BYTES

WORKERS = 20
DECLARED_TOTAL_PARAMETERS = 2_800_000_000_000
DECLARED_ACTIVE_PARAMETERS = 104_000_000_000


def canonical_json(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def stable_id(prefix: str, *parts: str) -> str:
    return prefix + hashlib.sha256("\0".join(parts).encode("utf-8")).hexdigest()


def fetch_config(token: str | None) -> tuple[dict[str, Any], str]:
    info = HfApi(token=token).model_info(MODEL_ID, revision=REVISION)
    if info.sha != REVISION:
        raise ValueError(f"Hub revision mismatch: {info.sha} != {REVISION}")
    path = Path(hf_hub_download(MODEL_ID, "config.json", revision=REVISION, token=token))
    raw = path.read_bytes()
    config = json.loads(raw)
    if not isinstance(config, dict) or config.get("model_type") != "kimi_k31":
        raise ValueError("pinned config is not the expected Kimi K3.1 model")
    if "KimiK31ForConditionalGeneration" not in (config.get("architectures") or []):
        raise ValueError("pinned Kimi architecture mismatch")
    text = config.get("text_config") or {}
    if text.get("model_type") != "kimi_linear" or int(text.get("num_hidden_layers", 0)) != 93:
        raise ValueError("pinned Kimi text model/layer count mismatch")
    if int(text.get("num_experts", 0)) != 896:
        raise ValueError("pinned Kimi expert count mismatch")
    qconfig = text.get("quantization_config") or config.get("quantization_config") or {}
    if qconfig.get("format") != "mxfp4-pack-quantized":
        raise ValueError("pinned Kimi quantization format mismatch")
    return config, sha256_bytes(raw)


def read_merged(input_dir: Path) -> tuple[dict[str, dict], dict[str, dict], dict]:
    summary_path = input_dir / "kimi-checkpoint-inventory-summary.json"
    tensor_path = input_dir / "kimi-all-tensors.jsonl"
    shard_path = input_dir / "kimi-all-shards.json"
    if not all(path.is_file() for path in (summary_path, tensor_path, shard_path)):
        raise FileNotFoundError("20-worker merged inventory is incomplete")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("status") != "ALL_SHARD_HEADERS_AND_TENSOR_INDEX_ENTRIES_VALIDATED":
        raise ValueError("worker merge did not validate complete index/header coverage")
    if int(summary.get("worker_count", 0)) != WORKERS:
        raise ValueError("inventory was not merged from exactly 20 worker slots")
    if summary.get("source_model") != MODEL_ID or summary.get("source_revision") != REVISION:
        raise ValueError("merged source model/revision mismatch")
    if summary.get("index_sha256") != EXPECTED_INDEX_SHA256:
        raise ValueError("pinned source index SHA-256 mismatch")

    shards: dict[str, dict] = {}
    for row in json.loads(shard_path.read_text(encoding="utf-8")):
        name = row.get("source_shard")
        if not isinstance(name, str) or Path(name).name != name or not name.endswith(".safetensors"):
            raise ValueError(f"unsafe shard path: {name!r}")
        if name in shards:
            raise ValueError(f"duplicate shard record: {name}")
        shards[name] = row

    tensors: dict[str, dict] = {}
    with tensor_path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            name = row.get("tensor_key")
            if not isinstance(name, str) or not name or name in tensors:
                raise ValueError(f"invalid or duplicate tensor key at line {line_number}")
            if row.get("source_model") != MODEL_ID or row.get("source_revision") != REVISION:
                raise ValueError(f"{name}: source provenance mismatch")
            if row.get("index_sha256") != EXPECTED_INDEX_SHA256:
                raise ValueError(f"{name}: index hash mismatch")
            tensors[name] = row

    if len(shards) != int(summary["shard_count"]) or len(tensors) != int(summary["tensor_count"]):
        raise ValueError("merged tensor/shard counts do not reconcile")
    expected_shards = set()
    for worker in summary.get("worker_summaries", []):
        if worker.get("index_sha256") != EXPECTED_INDEX_SHA256:
            raise ValueError("workers used different source index hashes")
        expected_shards.update(worker.get("expected_shards", []))
    if expected_shards and expected_shards != set(shards):
        raise ValueError("merged shard inventory does not cover source index shard set")
    if {row["source_shard"] for row in tensors.values()} != set(shards):
        raise ValueError("tensor map does not touch every source shard")
    return tensors, shards, summary


def build_document(tensors_in: dict[str, dict], shards_in: dict[str, dict],
                   summary: dict, config: dict[str, Any], config_sha: str) -> dict[str, Any]:
    shard_map: dict[str, dict] = {}
    for name, row in shards_in.items():
        start, total, count, payload = (
            int(row["header_bytes"]), int(row["shard_size_bytes"]),
            int(row["tensor_count"]), int(row["tensor_payload_bytes"])
        )
        if start < 8 or total <= start or payload > total - start:
            raise ValueError(f"{name}: invalid header/payload boundaries")
        shard_map[name] = {
            "data_start": start, "shard_size": total,
            "tensor_count": count, "payload_bytes": payload,
            "header_sha256": row["header_sha256"],
        }

    tensor_map: dict[str, dict[str, Any]] = {}
    roles: Counter[str] = Counter()
    dtypes: Counter[str] = Counter()
    per_shard_count: Counter[str] = Counter()
    per_shard_bytes: Counter[str] = Counter()
    layers: dict[str, dict[str, Any]] = {}
    chromosomes: dict[str, dict[str, Any]] = {}
    stored_elements = packed_elements = native_elements = scale_elements = payload_total = 0

    for name in sorted(tensors_in):
        src = tensors_in[name]
        shard_name = src["source_shard"]
        if shard_name not in shard_map:
            raise ValueError(f"{name}: missing shard reference")
        shape, dtype, offsets = src.get("shape"), src.get("stored_dtype"), src.get("data_offsets")
        if not isinstance(shape, list) or not shape or any(type(n) is not int or n <= 0 for n in shape):
            raise ValueError(f"{name}: invalid tensor shape")
        if dtype not in DTYPE_BYTES or not isinstance(offsets, list) or len(offsets) != 2:
            raise ValueError(f"{name}: unsupported dtype or invalid offsets")
        if any(type(n) is not int for n in offsets):
            raise ValueError(f"{name}: tensor offsets must be integers")
        start, end = offsets
        elements = math.prod(shape)
        nbytes = end - start
        if start < 0 or nbytes != elements * DTYPE_BYTES[dtype]:
            raise ValueError(f"{name}: tensor shape/dtype/offset size mismatch")
        shard = shard_map[shard_name]
        if shard["data_start"] + end > shard["shard_size"]:
            raise ValueError(f"{name}: tensor extends past shard end")

        cls = classify_tensor_key(name)
        role, layer, expert, shared_expert = (
            cls["role"], cls["layer"], cls["expert"], cls["shared_expert"]
        )
        if layer is not None and not 0 <= layer < 93:
            raise ValueError(f"{name}: layer index outside 93-layer architecture")
        if expert is not None and not 0 <= expert < 896:
            raise ValueError(f"{name}: expert index outside 896-expert architecture")
        if name.endswith(".weight_packed"):
            storage_kind = "mxfp4_packed"
            packed_elements += elements * 2
        elif name.endswith(".weight_scale"):
            storage_kind = "mxfp4_e8m0_scale"
            scale_elements += elements
        else:
            storage_kind = "native"
            native_elements += elements
        stored_elements += elements
        roles[role] += 1
        dtypes[dtype] += nbytes
        payload_total += nbytes
        per_shard_count[shard_name] += 1
        per_shard_bytes[shard_name] += nbytes

        tensor_map[name] = {
            "name": name, "shard": shard_name,
            "data_offsets": [start, end],
            "payload_start": shard["data_start"] + start,
            "payload_end": shard["data_start"] + end,
            "payload_bytes": nbytes, "dtype": dtype, "shape": shape,
            "role": role, "storage_kind": storage_kind,
            "layer": layer, "expert": expert, "shared_expert": shared_expert,
        }

        layer_key = str(layer) if layer is not None else "shared"
        layer_row = layers.setdefault(layer_key, {
            "tensor_count": 0, "role_counts": Counter(), "expert_ids": set()
        })
        layer_row["tensor_count"] += 1
        layer_row["role_counts"][role] += 1
        if expert is not None:
            layer_row["expert_ids"].add(expert)

        chr_key = f"layer-{layer:03d}" if layer is not None else "shared"
        chr_row = chromosomes.setdefault(chr_key, {
            "layer_index": layer, "tensor_count": 0,
            "role_counts": Counter(), "expert_ids": set()
        })
        chr_row["tensor_count"] += 1
        chr_row["role_counts"][role] += 1
        if expert is not None:
            chr_row["expert_ids"].add(expert)

    for name, row in shard_map.items():
        if per_shard_count[name] != row["tensor_count"] or per_shard_bytes[name] != row["payload_bytes"]:
            raise ValueError(f"{name}: tensor count or payload byte reconciliation failed")
    if payload_total != int(summary["tensor_payload_bytes"]):
        raise ValueError("per-tensor payload bytes do not match 20-worker merge total")

    clean_layers = {}
    for key, row in sorted(layers.items(), key=lambda pair: (-1 if pair[0] == "shared" else int(pair[0]))):
        clean_layers[key] = {
            "tensor_count": row["tensor_count"],
            "role_counts": dict(sorted(row["role_counts"].items())),
            "expert_ids": sorted(row["expert_ids"]),
        }
    clean_chromosomes = [
        {
            "chromosome_id": stable_id("NCGF1-CHR:", MODEL_ID, REVISION, key),
            "name": key, "layer_index": row["layer_index"],
            "tensor_count": row["tensor_count"],
            "role_counts": dict(sorted(row["role_counts"].items())),
            "expert_ids": sorted(row["expert_ids"]),
        }
        for key, row in sorted(chromosomes.items())
    ]
    text_config = config.get("text_config") or {}
    fields = (
        "model_type", "num_hidden_layers", "num_experts", "num_experts_per_tok",
        "num_shared_experts", "vocab_size", "hidden_size", "intermediate_size",
        "num_attention_heads", "max_position_embeddings", "layer_types",
    )
    architecture = {key: text_config[key] for key in fields if key in text_config}
    architecture["root_model_type"] = config.get("model_type")
    architecture["architectures"] = config.get("architectures", [])
    root_id = stable_id("NCGF1-ROOT:", MODEL_ID, REVISION, EXPECTED_INDEX_SHA256)

    return {
        "schema": "neurocore.kimi.global_atom_fabric.tensor_map.v1",
        "model_id": MODEL_ID,
        "revision": REVISION,
        "config_sha256": config_sha,
        "index_sha256": EXPECTED_INDEX_SHA256,
        "architecture": architecture,
        "quantization_config": text_config.get("quantization_config", config.get("quantization_config")),
        "tensor_count": len(tensor_map),
        "shard_count": len(shard_map),
        "role_counts": dict(sorted(roles.items())),
        "indexed_payload_bytes": payload_total,
        "headers_validated": True,
        "layers": clean_layers,
        "shards": shard_map,
        "tensors": tensor_map,
        "neurocore_internal_atlas": {
            "genome_root_id": root_id,
            "chromosomes": clean_chromosomes,
            "gene_id_rule": "NCGF1-GENE:sha256(model_id\\0revision\\0tensor_name)",
            "atom_id_rule": "NCGF1-ATOM:sha256(model_id\\0revision\\0tensor_name)",
            "hierarchy": "genome_root -> layer_or_shared_chromosome -> tensor_gene -> shard_byte_span",
            "on_demand_locator": "source_shard + payload_start + payload_end + pinned_source_revision",
            "unique_ids_are_deterministically_recomputed_from_tensor_names": True,
        },
        "source_scale": {
            "documented_total_parameters_approx": DECLARED_TOTAL_PARAMETERS,
            "documented_active_parameters_approx": DECLARED_ACTIVE_PARAMETERS,
            "stored_tensor_shape_elements": stored_elements,
            "mxfp4_packed_logical_elements_estimate": packed_elements,
            "native_tensor_shape_elements": native_elements,
            "quantization_scale_shape_elements": scale_elements,
            "logical_parameter_elements_estimate": native_elements + packed_elements,
            "estimate_note": "Shape-derived estimate only; it may include non-parameter buffers and excludes scale tensors.",
            "checkpoint_shard_file_bytes": int(summary["checkpoint_shard_file_bytes"]),
            "indexed_tensor_payload_bytes": payload_total,
            "dtype_payload_bytes": dict(sorted(dtypes.items())),
        },
        "worker_inventory": {
            "worker_count": WORKERS,
            "worker_coverage": "20/20 manifests required and merged",
            "shard_header_count": len(shard_map),
            "tensor_header_count": len(tensor_map),
            "all_index_shards_covered": True,
            "all_index_tensor_keys_covered": True,
            "merge_status": summary["status"],
        },
        "payload_policy": {
            "weight_payload_embedded": False,
            "weight_payload_downloaded_during_mapping": False,
            "source_weight_bytes_are_external": True,
            "runtime_requires_range_fetch_or_local_mirror": True,
        },
    }


def build_and_encode(input_dir: Path, output_dir: Path, token: str | None) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    tensors, shards, merge_summary = read_merged(input_dir)
    config, config_sha = fetch_config(token)
    document = build_document(tensors, shards, merge_summary, config, config_sha)
    json_path = output_dir / "kimi-full-global-atom-map.json"
    archive_path = output_dir / "kimi-full-global-atom-map.ncmap"
    report_path = output_dir / "kimi-full-global-atom-map-codec-report.json"
    canonical = canonical_json(document)
    json_path.write_bytes(canonical)
    codec = encode_full_model_map(document, archive_path)
    decoded = decode_full_model_map(archive_path)
    if decoded != document:
        raise RuntimeError("NCMAP decode did not reproduce the exact complete tensor map")
    archive_size = archive_path.stat().st_size
    report = {
        "status": "PASS_COMPLETE_20_WORKER_TENSOR_MAP_AND_NCMAP_ROUNDTRIP",
        "source_model": MODEL_ID, "source_revision": REVISION,
        "config_sha256": config_sha, "index_sha256": EXPECTED_INDEX_SHA256,
        "worker_count": WORKERS, "worker_coverage": "20/20",
        "shard_count": len(shards), "tensor_count": len(tensors),
        "indexed_tensor_payload_bytes": document["indexed_payload_bytes"],
        "source_checkpoint_shard_file_bytes": int(merge_summary["checkpoint_shard_file_bytes"]),
        "stored_tensor_shape_elements": document["source_scale"]["stored_tensor_shape_elements"],
        "documented_total_parameters_approx": DECLARED_TOTAL_PARAMETERS,
        "logical_parameter_elements_estimate": document["source_scale"]["logical_parameter_elements_estimate"],
        "chromosome_count": len(document["neurocore_internal_atlas"]["chromosomes"]),
        "archive_bytes": archive_size, "archive_sha256": sha256_bytes(archive_path.read_bytes()),
        "raw_map_json_bytes": len(canonical),
        "metadata_archive_to_weight_payload_ratio": archive_size / max(document["indexed_payload_bytes"], 1),
        "target_156mb_bytes": 156_000_000,
        "target_156mb_pass": archive_size <= 156_000_000,
        "one_gb_hard_cap_bytes": 1_000_000_000,
        "one_gb_hard_cap_pass": archive_size <= 1_000_000_000,
        "exact_roundtrip": decoded == document,
        "weight_payload_embedded": False,
        "weight_payload_downloaded": False,
        "runtime_inference_ready": False,
        "next_stage": "connect tensor byte locators to pinned-revision on-demand loader and Kimi MXFP4 runtime",
        "codec": codec,
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--token", default=os.environ.get("HF_TOKEN"))
    args = parser.parse_args()
    report = build_and_encode(args.input_dir, args.output_dir, args.token)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
