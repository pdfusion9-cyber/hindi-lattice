#!/usr/bin/env python3
"""Materialize a bounded real-weight sample across 10 Kimi tensor families."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

from neurocore_dynamic_weight_materializer import (
    INDEX_SHA256, MODEL_ID, REVISION, DynamicWeightMaterializer,
    ParameterMapResolver, SourcePayloadReader,
)

EXPECTED_MAP_SHA256 = "c6896965a3f9e3cb23e516234c3658818aa78c72437e36eedf11b3a9c108d8a1"
EXPECTED_TENSORS = 497340
SAMPLES = (
    ("attention.dsa_mla", "language_model.model.layers.11.self_attn.indexer.k_norm.weight"),
    ("attention.kda", "language_model.model.layers.1.self_attn.o_norm.weight"),
    ("attnres", "language_model.model.layers.1.mlp_res_proj.weight"),
    ("normalization", "language_model.model.layers.1.input_layernorm.weight"),
    ("moe.router", "language_model.model.layers.1.block_sparse_moe.gate.e_score_correction_bias"),
    ("moe.routed_latent", "language_model.model.layers.1.block_sparse_moe.routed_expert_norm.weight"),
    ("moe.routed_expert", "language_model.model.layers.1.block_sparse_moe.experts.1.w1.weight_packed"),
    ("moe.shared_expert", "language_model.model.layers.1.block_sparse_moe.shared_experts.gate_proj.weight"),
    ("vision", "vision_tower.encoder.blocks.0.norm0.weight"),
    ("multimodal_projector", "mm_projector.post_norm.weight"),
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_verified_atlas(atlas_dir: Path) -> tuple[Path, dict]:
    atlas_dir = Path(atlas_dir).resolve()
    summaries = list(atlas_dir.rglob("neurocore-kimi-full-internal-parameter-map-summary.json"))
    maps = list(atlas_dir.rglob("neurocore-kimi-full-internal-parameter-map.jsonl.gz"))
    if len(summaries) != 1 or len(maps) != 1:
        raise FileNotFoundError("expected exactly one complete atlas summary and map")
    summary = json.loads(summaries[0].read_text(encoding="utf-8"))
    required = {
        "model_id": MODEL_ID,
        "revision": REVISION,
        "index_sha256": INDEX_SHA256,
        "tensor_count": EXPECTED_TENSORS,
        "parameter_map_sha256": EXPECTED_MAP_SHA256,
    }
    if summary.get("status") != "PASS_COMPLETE_OPERATION_AWARE_PARAMETER_MAP":
        raise ValueError("atlas status is not complete and operation-aware")
    for key, expected in required.items():
        if summary.get(key) != expected:
            raise ValueError(f"atlas {key} mismatch")
    map_path = maps[0]
    if sha256_file(map_path) != EXPECTED_MAP_SHA256:
        raise ValueError("gzip parameter map SHA256 mismatch")
    return map_path, summary


def run(atlas_dir: Path, output: Path, token: str | None) -> dict:
    map_path, summary = load_verified_atlas(atlas_dir)
    results = []
    source_bytes_total = 0
    output_bytes_total = 0
    with tempfile.TemporaryDirectory(prefix="neurocore-family-materialization-") as temp:
        work = Path(temp)
        database = work / "parameter-map.sqlite"
        index_report = ParameterMapResolver.build_index(
            map_path, database,
            expected_record_count=EXPECTED_TENSORS,
            expected_map_sha256=EXPECTED_MAP_SHA256,
        )
        resolver = ParameterMapResolver(database)
        reader = SourcePayloadReader(token=token, header_cache_size=4)
        materializer = DynamicWeightMaterializer(resolver, reader)

        for ordinal, (expected_family, tensor_key) in enumerate(SAMPLES):
            record = resolver.lookup(tensor_key)
            if record.get("operation_family") != expected_family:
                raise ValueError(
                    f"{tensor_key}: family {record.get('operation_family')!r} != {expected_family!r}"
                )
            target = work / f"sample-{ordinal:02d}.bin"
            report = materializer.materialize(
                tensor_key, target,
                chunk_bytes=8 * 1024 * 1024,
                max_source_bytes=128 * 1024 * 1024,
                max_output_bytes=256 * 1024 * 1024,
            )
            if not target.is_file():
                raise RuntimeError(f"{tensor_key}: materialized output file is missing")
            observed_output_sha = sha256_file(target)
            if observed_output_sha != report["output_sha256"]:
                raise ValueError(f"{tensor_key}: materialized output hash mismatch")
            source_records = []
            if record["storage_kind"] == "native":
                source_records.append(report["source"])
                if not report["source"].get("header_verified_against_atlas"):
                    raise ValueError(f"{tensor_key}: native Safetensors header was not verified")
            else:
                source_records.extend((report["packed_source"], report["scale_source"]))
                if not all(item.get("header_verified_against_atlas") for item in source_records):
                    raise ValueError(f"{tensor_key}: MXFP4 packed/scale Safetensors header mismatch")
            source_bytes = sum(item["payload_bytes"] for item in source_records)
            source_bytes_total += source_bytes
            output_bytes_total += report["output_bytes"]
            results.append({
                "family": expected_family,
                "tensor_key": tensor_key,
                "storage_kind": record["storage_kind"],
                "stored_dtype": record["stored_dtype"],
                "stored_shape": record["stored_shape"],
                "paired_scale_tensor": record.get("paired_tensor_key"),
                "source_bytes_fetched": source_bytes,
                "source_sha256": [item["payload_sha256"] for item in source_records],
                "header_verified_against_atlas": True,
                "materialized_dtype": report["output_dtype"],
                "materialized_shape": report.get("output_shape", record["stored_shape"]),
                "materialized_bytes": report["output_bytes"],
                "materialized_sha256": observed_output_sha,
                "payload_preserved": True,
            })

    if len(results) != len(SAMPLES) or len({r["family"] for r in results}) != len(SAMPLES):
        raise RuntimeError("not all ten distinct requested families were materialized")
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "status": "PASS_REAL_MULTI_FAMILY_WEIGHT_MATERIALIZATION",
        "source_model": MODEL_ID,
        "source_revision": REVISION,
        "index_sha256": INDEX_SHA256,
        "atlas_status": summary["status"],
        "atlas_tensor_count": EXPECTED_TENSORS,
        "atlas_map_sha256": EXPECTED_MAP_SHA256,
        "sqlite_index": index_report,
        "family_count": len(results),
        "distinct_families": [r["family"] for r in results],
        "tensor_count_materialized": len(results),
        "source_bytes_fetched_total": source_bytes_total,
        "materialized_output_bytes_total": output_bytes_total,
        "samples": results,
        "complete_checkpoint_downloaded": False,
        "whole_checkpoint_loaded_into_ram": False,
        "neurocore_parameters_modified": False,
        "training_started": False,
        "decoded_weight_payloads_retained_in_artifact": False,
        "scope_note": "This verifies source lookup, header/offset fidelity, payload retrieval and materialization for sampled tensors. It does not yet execute full Kimi forward operations or prove end-to-end inference.",
    }
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--atlas-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.atlas_dir, args.output, os.environ.get("HF_TOKEN"))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
