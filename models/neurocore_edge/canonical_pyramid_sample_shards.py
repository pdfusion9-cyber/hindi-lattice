#!/usr/bin/env python3
"""Build and merge globally deduplicated NeuroCore pyramid shards from real MXFP4 samples.

This is an exact FP32-tile identity baseline, not a lossy weight compressor. Each of
20 workers builds a local NCIP shard; the merger interns identical content IDs into
one global pyramid and validates every node/edge before publishing a report.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
import zipfile
import zlib
from collections import defaultdict
from pathlib import Path
from typing import Any

from canonical_id_pyramid import CanonicalIdPyramid, CanonicalPyramidError

ATOM_WIDTH = 32
ATOM_BYTES = ATOM_WIDTH * 4
EXPECTED_SCHEMA = "neurocore.kimi.decoded_weight_sample_shard.v1"


class SamplePyramidError(ValueError):
    """Invalid sample shard or canonical pyramid merge."""


def _read_sample_zip(path: Path) -> tuple[dict[str, Any], bytes]:
    try:
        with zipfile.ZipFile(path, "r") as archive:
            manifest = json.loads(archive.read("manifest.json").decode("utf-8"))
            decoded = archive.read("decoded_samples.f32")
    except (OSError, KeyError, zipfile.BadZipFile, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SamplePyramidError(f"invalid decoded sample archive: {path}") from exc
    if manifest.get("schema") != EXPECTED_SCHEMA or manifest.get("status") != "REAL_MXFP4_WEIGHT_SAMPLES_DECODED":
        raise SamplePyramidError("unsupported real-weight sample shard")
    if manifest.get("safety", {}).get("source_checkpoint_modified") is not False:
        raise SamplePyramidError("sample manifest does not confirm an unmodified source checkpoint")
    if int(manifest.get("decoded_fp32_bytes", -1)) != len(decoded):
        raise SamplePyramidError("decoded sample byte count does not match manifest")
    return manifest, decoded


def _atom_decoder(payload: object) -> list[float]:
    if not isinstance(payload, dict) or not isinstance(payload.get("f32le"), bytes):
        raise SamplePyramidError("canonical atom payload is missing f32le bytes")
    raw = payload["f32le"]
    if not raw or len(raw) % 4:
        raise SamplePyramidError("canonical atom payload has an invalid FP32 byte width")
    return list(struct.unpack("<" + "f" * (len(raw) // 4), raw))


def build_worker_pyramid(sample_zip: Path, output_zip: Path, expected_worker_id: int) -> dict[str, Any]:
    manifest, decoded = _read_sample_zip(Path(sample_zip))
    worker_id = int(manifest.get("worker_id", -1))
    worker_count = int(manifest.get("worker_count", 0))
    if worker_id != expected_worker_id or worker_count != 20 or not 0 <= worker_id < worker_count:
        raise SamplePyramidError("worker ID/count does not match the 20-runner plan")
    records = manifest.get("records")
    if not isinstance(records, list) or not records:
        raise SamplePyramidError("worker sample archive has no tensor records")

    graph = CanonicalIdPyramid()
    coefficient_id = graph.add_node("coefficient_vector", {"values": [1.0]})
    layer_tensors: dict[int, list[str]] = defaultdict(list)
    atom_ids: set[str] = set()
    tile_count = 0
    first_tile_id: str | None = None
    first_tile_expected: list[float] | None = None
    cursor = 0

    for record in sorted(records, key=lambda item: int(item["decoded_offset"])):
        offset = int(record["decoded_offset"])
        byte_count = int(record["decoded_bytes"])
        row_count = int(record["rows"])
        value_count = int(record["values"])
        if offset != cursor or byte_count <= 0 or byte_count % 4 or row_count <= 0:
            raise SamplePyramidError("sample records contain gaps, overlaps, or invalid lengths")
        end = offset + byte_count
        if end > len(decoded) or value_count * 4 != byte_count or value_count % row_count:
            raise SamplePyramidError("sample record dimensions do not reconcile")
        raw_record = decoded[offset:end]
        if hashlib.sha256(raw_record).hexdigest() != record.get("decoded_sha256"):
            raise SamplePyramidError(f"decoded sample digest mismatch for {record.get('task_id')}")
        row_width = value_count // row_count
        if row_width <= 0 or row_width % ATOM_WIDTH:
            raise SamplePyramidError("sample row width must be divisible by the 32-value canonical atom width")

        tensor_tiles = []
        tiles_per_row = row_width // ATOM_WIDTH
        for row in range(row_count):
            row_base = offset + row * row_width * 4
            for tile_index in range(tiles_per_row):
                start = row_base + tile_index * ATOM_BYTES
                atom_bytes = decoded[start:start + ATOM_BYTES]
                if len(atom_bytes) != ATOM_BYTES:
                    raise SamplePyramidError("truncated canonical atom tile")
                atom_id = graph.add_node("atom", {"f32le": atom_bytes})
                tile_id = graph.add_node(
                    "tile",
                    {"dimension": ATOM_WIDTH, "representation": "identity-fp32"},
                    [("atom", 0, atom_id), ("coefficient_vector", 0, coefficient_id)],
                )
                atom_ids.add(atom_id)
                tensor_tiles.append(tile_id)
                tile_count += 1
                if first_tile_id is None:
                    first_tile_id = tile_id
                    first_tile_expected = list(struct.unpack("<32f", atom_bytes))

        tensor_id = graph.add_node(
            "tensor",
            {
                "task_id": str(record["task_id"]),
                "expert": int(record["expert"]),
                "projection": str(record["projection"]),
                "row_start": int(record["row_start"]),
                "rows": row_count,
                "row_width": row_width,
                "tile_width": ATOM_WIDTH,
            },
            [("tile", index, tile_id) for index, tile_id in enumerate(tensor_tiles)],
        )
        layer_tensors[int(record["layer"])].append(tensor_id)
        cursor = end

    if cursor != len(decoded) or first_tile_id is None or first_tile_expected is None:
        raise SamplePyramidError("sample records do not cover the complete decoded byte stream")

    layer_ids = []
    for slot, (layer_index, tensor_ids) in enumerate(sorted(layer_tensors.items())):
        layer_ids.append(graph.add_node(
            "layer",
            {"layer_index": layer_index, "sample_worker_id": worker_id},
            [("tensor", index, tensor_id) for index, tensor_id in enumerate(tensor_ids)],
        ))
    section_id = graph.add_node(
        "section",
        {"sample_worker_id": worker_id, "plan_sha256": manifest["plan_sha256"]},
        [("layer", index, layer_id) for index, layer_id in enumerate(layer_ids)],
    )
    root_id = graph.add_node(
        "model_root",
        {
            "model_id": manifest["model_id"],
            "revision": manifest["revision"],
            "plan_sha256": manifest["plan_sha256"],
            "worker_count": worker_count,
            "representation": "exact-fp32-tile-identity-baseline",
        },
        [("section", 0, section_id)],
    )
    validation = graph.validate(root_id)
    restored = graph.reconstruct_tile(first_tile_id, {"atom": _atom_decoder})
    if restored != first_tile_expected:
        raise SamplePyramidError("random-access tile reconstruction differs from the source FP32 sample")

    raw_archive = graph.to_json_bytes(root_id)
    compressed_archive = zlib.compress(raw_archive, level=9)
    worker_report = {
        "schema": "neurocore.canonical_id_pyramid.sample_worker.v1",
        "status": "VALID_WORKER_PYRAMID",
        "worker_id": worker_id,
        "worker_count": worker_count,
        "model_id": manifest["model_id"],
        "revision": manifest["revision"],
        "plan_sha256": manifest["plan_sha256"],
        "task_count": len(records),
        "tile_reference_count": tile_count,
        "unique_atom_count": len(atom_ids),
        "node_count": validation["node_count"],
        "edge_count": validation["edge_count"],
        "shared_node_count": validation["shared_node_count"],
        "decoded_fp32_bytes": len(decoded),
        "pyramid_json_bytes": len(raw_archive),
        "pyramid_zlib_bytes": len(compressed_archive),
        "random_access_reconstruction": "PASS",
        "validation": validation,
        "scope": "sampled routed-expert W1/W2/W3 values only; exact 32-value FP32 tile identity; no lossy compression",
    }
    output_zip = Path(output_zip)
    output_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        archive.writestr("worker-report.json", json.dumps(worker_report, sort_keys=True, indent=2) + "\n")
        archive.writestr("pyramid.ncip.zlib", compressed_archive)
    worker_report["artifact_bytes"] = output_zip.stat().st_size
    return worker_report


def _read_worker_pyramid(path: Path) -> tuple[dict[str, Any], CanonicalIdPyramid]:
    try:
        with zipfile.ZipFile(path, "r") as archive:
            report = json.loads(archive.read("worker-report.json").decode("utf-8"))
            raw = zlib.decompress(archive.read("pyramid.ncip.zlib"))
        graph = CanonicalIdPyramid.from_json_bytes(raw)
    except (OSError, KeyError, zipfile.BadZipFile, zlib.error, UnicodeDecodeError, json.JSONDecodeError, CanonicalPyramidError) as exc:
        raise SamplePyramidError(f"invalid worker pyramid artifact: {path}") from exc
    if report.get("schema") != "neurocore.canonical_id_pyramid.sample_worker.v1" or report.get("status") != "VALID_WORKER_PYRAMID":
        raise SamplePyramidError("worker pyramid report is not valid")
    if report.get("random_access_reconstruction") != "PASS":
        raise SamplePyramidError("worker did not pass random-access reconstruction")
    return report, graph


def merge_worker_pyramids(shard_dir: Path, output_zip: Path, expected_workers: int = 20) -> dict[str, Any]:
    # actions/download-artifact extracts each artifact's inner filename as
    # pyramid-worker-<id>.zip; also accept worker-<id>.zip for direct local runs.
    artifacts = sorted(Path(shard_dir).rglob("*worker-*.zip"))
    if len(artifacts) != expected_workers:
        raise SamplePyramidError(f"expected {expected_workers} worker archives; found {len(artifacts)}")
    worker_data = [_read_worker_pyramid(path) for path in artifacts]
    reports = [item[0] for item in worker_data]
    worker_ids = [int(report["worker_id"]) for report in reports]
    if sorted(worker_ids) != list(range(expected_workers)):
        raise SamplePyramidError("worker IDs are missing or duplicated")
    identities = {
        (report["model_id"], report["revision"], report["plan_sha256"], int(report["worker_count"]))
        for report in reports
    }
    if len(identities) != 1 or next(iter(identities))[3] != expected_workers:
        raise SamplePyramidError("worker artifacts do not belong to the same pinned plan/checkpoint")

    model_id, revision, plan_sha256, _ = next(iter(identities))
    merged = CanonicalIdPyramid()
    section_refs = []
    candidate_node_count = 0
    source_bytes = 0
    total_tiles = 0
    total_tasks = 0
    for report, local_graph in sorted(worker_data, key=lambda item: int(item[0]["worker_id"])):
        local_roots = [node_id for node_id, node in local_graph._nodes.items() if node.kind == "model_root"]
        if len(local_roots) != 1:
            raise SamplePyramidError("worker pyramid must contain exactly one local model root")
        local_root = local_graph.get_node(local_roots[0])
        if len(local_root["children"]) != 1 or local_root["children"][0]["role"] != "section":
            raise SamplePyramidError("worker root must reference exactly one section")
        section_id = local_root["children"][0]["child_id"]

        candidate_node_count += local_graph.node_count - 1
        source_bytes += int(report["decoded_fp32_bytes"])
        total_tiles += int(report["tile_reference_count"])
        total_tasks += int(report["task_count"])

        ordered = sorted(
            (node for node in local_graph._nodes.values() if node.kind != "model_root"),
            key=lambda node: (-node.level, node.node_id),
        )
        for local_node in ordered:
            value = local_graph.get_node(local_node.node_id)
            children = [(child["role"], child["slot"], child["child_id"]) for child in value["children"]]
            merged_id = merged.add_node(value["kind"], value["payload"], children)
            if merged_id != local_node.node_id:
                raise SamplePyramidError("global interning changed a worker's canonical ID")
        section_refs.append(("section", int(report["worker_id"]), section_id))

    root_id = merged.add_node(
        "model_root",
        {
            "model_id": model_id,
            "revision": revision,
            "plan_sha256": plan_sha256,
            "worker_count": expected_workers,
            "representation": "global-exact-fp32-tile-identity-baseline",
        },
        section_refs,
    )
    validation = merged.validate(root_id)
    atom_parent_counts: dict[str, int] = defaultdict(int)
    for edge in merged._edges.values():
        if merged._nodes[edge.child_id].kind == "atom":
            atom_parent_counts[edge.child_id] += 1
    unique_atoms = sum(1 for node in merged._nodes.values() if node.kind == "atom")
    shared_atoms = sum(1 for count in atom_parent_counts.values() if count > 1)
    duplicate_records_eliminated = candidate_node_count - (merged.node_count - 1)
    if duplicate_records_eliminated < 0:
        raise SamplePyramidError("global graph contains more nodes than the worker shards combined")

    raw_archive = merged.to_json_bytes(root_id)
    compressed_archive = zlib.compress(raw_archive, level=9)
    report = {
        "schema": "neurocore.canonical_id_pyramid.global_sample_report.v1",
        "status": "VALID_GLOBAL_CANONICAL_ID_PYRAMID",
        "model_id": model_id,
        "revision": revision,
        "plan_sha256": plan_sha256,
        "worker_count_expected": expected_workers,
        "worker_count_received": len(reports),
        "worker_ids": sorted(worker_ids),
        "source_decoded_fp32_bytes": source_bytes,
        "sample_task_count": total_tasks,
        "tile_reference_count": total_tiles,
        "unique_global_atom_count": unique_atoms,
        "shared_global_atom_count": shared_atoms,
        "worker_node_records_before_global_interning": candidate_node_count,
        "global_node_records_after_interning_excluding_root": merged.node_count - 1,
        "duplicate_node_records_eliminated": duplicate_records_eliminated,
        "global_node_count": validation["node_count"],
        "global_edge_count": validation["edge_count"],
        "shared_node_count": validation["shared_node_count"],
        "pyramid_json_bytes": len(raw_archive),
        "pyramid_zlib_bytes": len(compressed_archive),
        "sample_values_to_compressed_pyramid_ratio": source_bytes / max(1, len(compressed_archive)),
        "all_nodes_reachable": validation["all_nodes_reachable"],
        "duplicate_node_records": validation["duplicate_node_records"],
        "duplicate_edges": validation["duplicate_edges"],
        "random_access_reconstruction": "PASS_PER_WORKER",
        "full_model_archive_built": False,
        "full_model_weight_compression_proven": False,
        "ten_thousand_x_goal_proven": False,
        "scope": "stratified routed-expert W1/W2/W3 sample only; exact 32-value FP32 tile content-addressing baseline; not a full-model weight archive or a factorized compressor",
        "worker_reports": reports,
        "validation": validation,
    }
    output_zip = Path(output_zip)
    output_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        archive.writestr("global-pyramid.ncip.zlib", compressed_archive)
        archive.writestr("global-pyramid-report.json", json.dumps(report, sort_keys=True, indent=2) + "\n")
    report["artifact_bytes"] = output_zip.stat().st_size
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    worker = commands.add_parser("worker")
    worker.add_argument("--input-zip", type=Path, required=True)
    worker.add_argument("--worker-id", type=int, required=True)
    worker.add_argument("--output", type=Path, required=True)
    merge = commands.add_parser("merge")
    merge.add_argument("--shards-dir", type=Path, required=True)
    merge.add_argument("--output", type=Path, required=True)
    merge.add_argument("--expected-workers", type=int, default=20)
    args = parser.parse_args()
    if args.command == "worker":
        report = build_worker_pyramid(args.input_zip, args.output, args.worker_id)
    else:
        report = merge_worker_pyramids(args.shards_dir, args.output, args.expected_workers)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
