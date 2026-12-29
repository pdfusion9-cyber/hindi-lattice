#!/usr/bin/env python3
"""Materialize one real pinned Kimi MXFP4 tensor through the NeuroCore atlas."""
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

ATLAS_STATUS = "PASS_COMPLETE_OPERATION_AWARE_PARAMETER_MAP"
EXPECTED_MAP_SHA256 = "c6896965a3f9e3cb23e516234c3658818aa78c72437e36eedf11b3a9c108d8a1"
EXPECTED_TENSORS = 497340
SELECTED_TENSOR = "language_model.model.layers.1.block_sparse_moe.experts.0.w1.weight_packed"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run(atlas_dir: Path, output: Path, token: str | None) -> dict:
    atlas_dir = Path(atlas_dir).resolve()
    summaries = list(atlas_dir.rglob("neurocore-kimi-full-internal-parameter-map-summary.json"))
    maps = list(atlas_dir.rglob("neurocore-kimi-full-internal-parameter-map.jsonl.gz"))
    if len(summaries) != 1 or len(maps) != 1:
        raise FileNotFoundError("expected exactly one full atlas summary and one gzip parameter map")
    summary = json.loads(summaries[0].read_text(encoding="utf-8"))
    if summary.get("status") != ATLAS_STATUS:
        raise ValueError("downloaded atlas status is not the verified complete operation-aware map")
    for name, expected in (
        ("model_id", MODEL_ID), ("revision", REVISION), ("index_sha256", INDEX_SHA256),
        ("tensor_count", EXPECTED_TENSORS), ("parameter_map_sha256", EXPECTED_MAP_SHA256),
    ):
        if summary.get(name) != expected:
            raise ValueError(f"atlas {name} mismatch: {summary.get(name)!r} != {expected!r}")
    map_path = maps[0]
    actual_map_sha = sha256(map_path)
    if actual_map_sha != EXPECTED_MAP_SHA256:
        raise ValueError("downloaded gzip parameter map SHA256 mismatch")

    with tempfile.TemporaryDirectory(prefix="neurocore-real-materialization-") as temp:
        work = Path(temp)
        database = work / "parameter-map.sqlite"
        index_report = ParameterMapResolver.build_index(
            map_path, database, expected_record_count=EXPECTED_TENSORS,
            expected_map_sha256=EXPECTED_MAP_SHA256,
        )
        resolver = ParameterMapResolver(database)
        record = resolver.lookup(SELECTED_TENSOR)
        if record.get("storage_kind") != "mxfp4_packed":
            raise ValueError("selected real tensor is not an MXFP4 packed tensor")
        if record.get("paired_tensor_key") != (
            "language_model.model.layers.1.block_sparse_moe.experts.0.w1.weight_scale"
        ):
            raise ValueError("selected tensor scale pair does not match expected layer/expert/projection")
        raw_output = work / "expert-0-w1.fp32"
        reader = SourcePayloadReader(token=token)
        materialized = DynamicWeightMaterializer(resolver, reader).materialize(
            SELECTED_TENSOR, raw_output,
            chunk_bytes=8 * 1024 * 1024,
            max_source_bytes=16 * 1024 * 1024,
            max_output_bytes=128 * 1024 * 1024,
        )
        if materialized.get("status") != "PASS_MXFP4_WEIGHT_MATERIALIZED":
            raise ValueError("real tensor materialization did not report success")
        if not materialized.get("source_payload_preserved"):
            raise ValueError("packed/scale source bytes were not preserved")
        if not materialized.get("packed_source", {}).get("header_verified_against_atlas"):
            raise ValueError("packed source header was not verified against atlas")
        if not materialized.get("scale_source", {}).get("header_verified_against_atlas"):
            raise ValueError("scale source header was not verified against atlas")
        if not raw_output.is_file() or raw_output.stat().st_size != materialized["output_bytes"]:
            raise ValueError("decoded tensor output file size mismatch")
        decoded_sha = sha256(raw_output)
        if decoded_sha != materialized["output_sha256"]:
            raise ValueError("decoded tensor output SHA256 mismatch")

        report = {
            "status": "PASS_REAL_PINNED_KIMI_TENSOR_MATERIALIZED",
            "source_model": MODEL_ID,
            "source_revision": REVISION,
            "index_sha256": INDEX_SHA256,
            "atlas_status": summary["status"],
            "atlas_tensor_count": EXPECTED_TENSORS,
            "atlas_map_sha256": actual_map_sha,
            "sqlite_index": index_report,
            "selected_tensor": SELECTED_TENSOR,
            "paired_scale_tensor": materialized["paired_scale_tensor_key"],
            "layer_index": record["layer_index"],
            "expert_index": record["expert_index"],
            "projection": "w1",
            "packed_shape": materialized["stored_shape"],
            "decoded_shape": materialized["output_shape"],
            "source_bytes_fetched": (
                materialized["packed_source"]["payload_bytes"]
                + materialized["scale_source"]["payload_bytes"]
            ),
            "packed_source_sha256": materialized["packed_source"]["payload_sha256"],
            "scale_source_sha256": materialized["scale_source"]["payload_sha256"],
            "decoded_fp32_bytes": materialized["output_bytes"],
            "decoded_fp32_sha256": decoded_sha,
            "packed_header_verified_against_atlas": materialized["packed_source"]["header_verified_against_atlas"],
            "scale_header_verified_against_atlas": materialized["scale_source"]["header_verified_against_atlas"],
            "source_weight_values_changed": False,
            "complete_checkpoint_downloaded": False,
            "whole_checkpoint_loaded_into_ram": False,
            "neurocore_parameters_modified": False,
            "training_started": False,
            "decoded_tensor_retained_in_artifact": False,
        }
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--atlas-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.atlas_dir, args.output, os.environ.get("HF_TOKEN"))
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
