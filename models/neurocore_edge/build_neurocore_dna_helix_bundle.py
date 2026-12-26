from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path, PurePosixPath
from typing import Any

from neurocore_dna_helix_map import decode_helix_map, encode_helix_map, validate_helix_archive

SCHEMA = "neurocore.model_map_bundle.v1"
MODEL_CONFIG = "models/neurocore_edge/config.json"
SNAPSHOT_PATHS = (
    MODEL_CONFIG,
    "models/neurocore_edge/expert_manifest.json",
    "models/neurocore_edge/open_model_registry.json",
    "models/neurocore_edge/dataset_approval.json",
    "models/neurocore_edge/benchmarks/external_source_registry.json",
    "models/neurocore_edge/canonical_parameter_budget.json",
)
WEIGHT_SUFFIXES = {".safetensors", ".pt", ".pth", ".ckpt", ".onnx", ".gguf", ".ggml", ".bin"}
SCOPE_ROOTS = ("models/neurocore_edge", "docs/neurocore_edge")


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def stable_id(prefix: str, material: str) -> str:
    return prefix + sha256_bytes(material.encode("utf-8"))


def git_text(root: Path, *args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=root, text=True).strip()


def is_scoped_path(path: str) -> bool:
    if any(path == root or path.startswith(root + "/") for root in SCOPE_ROOTS):
        return True
    return bool(re.fullmatch(r"\.github/workflows/neurocore.*\.ya?ml", path))


def classify_path(path: str) -> str:
    lower = path.lower()
    if path.startswith(".github/workflows/"):
        return "automation"
    if path.startswith("docs/"):
        return "documentation"
    if any(token in lower for token in ("token", "vocab", "language", "indic")):
        return "tokenizer_language"
    if any(token in lower for token in ("memory", "cache", "hippocamp")):
        return "memory_runtime"
    if any(token in lower for token in ("operator", "primitive", "kernel", "arithmetic")):
        return "operators_kernels"
    if any(token in lower for token in ("expert", "router", "moe")):
        return "routing_experts"
    if any(token in lower for token in ("safety", "security", "quality", "guard")):
        return "safety_quality"
    if any(token in lower for token in ("weight", "tensor", "checkpoint", "shard")):
        return "weights_tensor_storage"
    if any(token in lower for token in ("dataset", "corpus", "sft", "benchmark")):
        return "data_evaluation"
    if path.endswith(".py"):
        return "model_implementation"
    if path.endswith(".json"):
        return "configuration_manifest"
    return "model_support"


def tracked_inventory(root: Path) -> list[dict[str, Any]]:
    raw = subprocess.check_output(["git", "ls-files", "-z"], cwd=root)
    paths = sorted(path.decode("utf-8") for path in raw.split(b"\0")
                   if path and is_scoped_path(path.decode("utf-8")))
    rows: list[dict[str, Any]] = []
    for rel in paths:
        source = root / rel
        if not source.is_file():
            continue
        data = source.read_bytes()
        rows.append({
            "path": rel,
            "kind": classify_path(rel),
            "suffix": PurePosixPath(rel).suffix.lower(),
            "size_bytes": len(data),
            "sha256": sha256_bytes(data),
        })
    if not rows:
        raise RuntimeError("No tracked NeuroCore model-map files found in declared scope")
    return rows


def load_snapshots(root: Path, inventory_paths: set[str]) -> dict[str, Any]:
    snapshots: dict[str, Any] = {}
    for rel in SNAPSHOT_PATHS:
        path = root / rel
        if rel not in inventory_paths or not path.is_file():
            continue
        try:
            snapshots[rel] = json.loads(path.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Tracked JSON manifest is invalid: {rel}: {exc}") from exc
    return snapshots


def walk_registry_records(value: Any, origin: str = ""):
    if isinstance(value, dict):
        if isinstance(value.get("repo_id"), str) and value["repo_id"]:
            yield "model", value["repo_id"], value, origin
        if isinstance(value.get("dataset_id"), str) and value["dataset_id"]:
            yield "dataset", value["dataset_id"], value, origin
        for key, child in value.items():
            yield from walk_registry_records(child, f"{origin}/{key}" if origin else key)
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from walk_registry_records(child, f"{origin}[{index}]")


def external_registry_entities(snapshots: dict[str, Any]) -> tuple[list[dict], list[dict]]:
    unique: dict[tuple[str, str], dict[str, Any]] = {}
    origins: dict[tuple[str, str], set[str]] = {}
    for source_path, snapshot in snapshots.items():
        for kind, reference, record, json_path in walk_registry_records(snapshot):
            key = (kind, reference)
            origins.setdefault(key, set()).add(f"{source_path}:{json_path}")
            if key not in unique:
                fields = (
                    "source_key", "intended_specialist", "candidate_modalities", "revision",
                    "license_id", "license_reviewed", "internal_research_allowed",
                    "commercial_training_allowed", "public_redistribution_allowed",
                    "access", "readiness", "transfer_preference", "status", "purpose",
                    "split", "language", "approved", "expert_id", "expert_name",
                    "blocker", "decision", "license",
                )
                unique[key] = {
                    "entity_id": stable_id("EXT:MODEL:" if kind == "model" else "EXT:DATASET:",
                                           kind + "\0" + reference),
                    "kind": "external_model_candidate" if kind == "model" else "external_dataset_reference",
                    "domain": "external_models" if kind == "model" else "external_datasets",
                    "reference": reference,
                    "reference_type": kind,
                    "registry_metadata": {field: record[field] for field in fields if field in record},
                }
    entities = [unique[key] for key in sorted(unique)]
    links = []
    for key in sorted(origins):
        entity = unique[key]
        for origin in sorted(origins[key]):
            source_path = origin.split(":", 1)[0]
            links.append({
                "source_path": source_path,
                "target_id": entity["entity_id"],
                "relation": "declares_external_model_candidate" if key[0] == "model"
                           else "declares_external_dataset_reference",
            })
    return entities, links


def build_bundle(repo_root: str | Path) -> tuple[dict[str, Any], dict[str, Any]]:
    root = Path(repo_root).resolve()
    revision = git_text(root, "rev-parse", "HEAD")
    try:
        branch = git_text(root, "branch", "--show-current")
    except subprocess.CalledProcessError:
        branch = "detached"

    inventory = tracked_inventory(root)
    inventory_paths = {row["path"] for row in inventory}
    snapshots = load_snapshots(root, inventory_paths)
    config = snapshots.get(MODEL_CONFIG, {})
    model_id = "neurocore_edge"
    root_id = stable_id("NC:ROOT:", model_id + "\0" + revision)

    file_ids = {row["path"]: stable_id("NC:ARTIFACT:", row["path"]) for row in inventory}
    directory_paths: set[str] = set()
    for row in inventory:
        parts = PurePosixPath(row["path"]).parts
        for depth in range(1, len(parts)):
            directory_paths.add("/".join(parts[:depth]))
    directory_ids = {path: stable_id("NC:MODULE:", path) for path in sorted(directory_paths)}

    internal_entities: list[dict[str, Any]] = [{
        "entity_id": root_id,
        "kind": "model_root",
        "domain": "neurocore_model",
        "model_id": model_id,
        "revision": revision,
        "architecture_version": config.get("architecture_version"),
        "training_status": config.get("status"),
    }]
    for path in sorted(directory_paths, key=lambda item: (item.count("/"), item)):
        internal_entities.append({
            "entity_id": directory_ids[path],
            "kind": "module_directory",
            "domain": path.split("/", 1)[0],
            "path_prefix": path,
        })
    for row in inventory:
        internal_entities.append({
            "entity_id": file_ids[row["path"]],
            "kind": "source_artifact",
            "domain": row["kind"],
            **row,
        })

    cross_links: list[dict[str, str]] = []

    def add_link(source: str, target: str, relation: str) -> None:
        cross_links.append({
            "link_id": stable_id("NC:LINK:", source + "\0" + target + "\0" + relation + "\0" + str(len(cross_links))),
            "from_id": source,
            "to_id": target,
            "relation": relation,
        })

    for path in sorted(directory_paths, key=lambda item: (item.count("/"), item)):
        parent = "/".join(PurePosixPath(path).parts[:-1])
        add_link(directory_ids.get(parent, root_id), directory_ids[path], "contains_module")
    for row in inventory:
        path = row["path"]
        parent = "/".join(PurePosixPath(path).parts[:-1])
        add_link(directory_ids.get(parent, root_id), file_ids[path], "contains_artifact")

    external_entities, external_link_specs = external_registry_entities(snapshots)
    for spec in external_link_specs:
        source_id = file_ids.get(spec["source_path"])
        if source_id:
            add_link(source_id, spec["target_id"], spec["relation"])

    weight_files = [
        row for row in inventory
        if row["suffix"] in WEIGHT_SUFFIXES
        and not row["path"].endswith(".safetensors.index.json")
    ]
    lfs_pointers = []
    for row in weight_files:
        prefix = (root / row["path"]).read_bytes()[:256]
        if prefix.startswith(b"version https://git-lfs.github.com/spec/v1"):
            lfs_pointers.append(row["path"])

    architecture_paths = [row["path"] for row in inventory if row["path"].endswith(".py")]
    tokenizer_paths = [row["path"] for row in inventory
                       if any(token in row["path"].lower() for token in ("token", "vocab", "indic"))]
    operator_paths = [row["path"] for row in inventory
                      if any(token in row["path"].lower()
                             for token in ("operator", "primitive", "arithmetic", "kernel"))]
    memory_paths = [row["path"] for row in inventory
                    if any(token in row["path"].lower()
                           for token in ("memory", "cache", "hippocamp", "consolidation"))]
    modality_paths = [row["path"] for row in inventory
                      if any(token in row["path"].lower()
                             for token in ("modality", "multilingual", "vision", "audio"))]
    safety_paths = [row["path"] for row in inventory
                    if any(token in row["path"].lower()
                           for token in ("safety", "security", "quality_guard", "policy"))]

    internal_map = {
        "entities": internal_entities,
        "inventory": inventory,
        "inventory_scope": {
            "roots": list(SCOPE_ROOTS),
            "workflow_pattern": ".github/workflows/neurocore*.yml",
            "tracked_only": True,
            "source_revision": revision,
        },
        "architecture_snapshot": {
            "config": config,
            "expert_manifest": snapshots.get("models/neurocore_edge/expert_manifest.json", []),
            "architecture_source_paths": architecture_paths,
        },
        "hierarchy": {
            "shape": "root -> module_directory_pyramid -> tracked_artifact",
            "directory_count": len(directory_paths),
            "artifact_count": len(inventory),
            "global_ids": "deterministic SHA-256-derived identifiers",
        },
    }
    bundle = {
        "schema": SCHEMA,
        "model": {
            "model_id": model_id,
            "revision": revision,
            "architecture": config.get("architecture_version", config.get("model_type", "unknown")),
            "status": config.get("status", "unknown"),
        },
        "internal_map": internal_map,
        "external_map": {
            "entities": external_entities,
            "registry_snapshots": snapshots,
            "weight_payload_policy": "external_reference_only",
            "candidate_sources_are_not_loaded_weights": True,
        },
        "cross_links": cross_links,
        "runtime_contract": {
            "map_decoder": "neurocore_dna_helix_map.decode_helix_map",
            "on_demand_map_decode": True,
            "runtime_inference_ready": False,
            "weights_embedded": False,
            "external_weight_resolution": "reference_only; verify availability and hashes before load",
            "source_revision": revision,
        },
        "epigenetic_marks": {
            "annotation_policy": "versioned_and_non_mutating",
            "active_map_revision": revision,
            "activation_is_runtime_data": False,
        },
        "provenance": {
            "repository": "pdfusion9-cyber/hindi-lattice",
            "branch": branch,
            "source_revision": revision,
            "inventory_file_count": len(inventory),
            "inventory_sha256": sha256_bytes(canonical_json_bytes(inventory)),
            "tracked_weight_payload_file_count": len(weight_files),
            "tracked_lfs_pointer_count": len(lfs_pointers),
            "lfs_pointer_paths": lfs_pointers,
        },
        "memory_map": {
            "implementation_artifact_paths": memory_paths,
            "scope": "source and runtime map; no inferred learned memory contents",
        },
        "tokenizer_map": {
            "implementation_artifact_paths": tokenizer_paths,
            "config_vocab_size": config.get("vocab_size"),
            "config_num_control_codes": config.get("num_control_codes"),
            "tokenizer_payload_is_embedded": False,
        },
        "operator_map": {"implementation_artifact_paths": operator_paths},
        "modality_map": {"implementation_artifact_paths": modality_paths},
        "safety_map": {
            "implementation_artifact_paths": safety_paths,
            "external_source_default_policy": "approval_required_before_download_or_training",
        },
    }
    summary = {
        "source_revision": revision,
        "branch": branch,
        "tracked_inventory_files": len(inventory),
        "directory_entities": len(directory_paths),
        "internal_entities": len(internal_entities),
        "external_entities": len(external_entities),
        "cross_links": len(cross_links),
        "tracked_weight_payload_files": len(weight_files),
        "tracked_lfs_pointers": len(lfs_pointers),
        "config_training_status": config.get("training", {}).get("status"),
        "config_model_status": config.get("status"),
        "training_enabled": config.get("training", {}).get("enabled"),
        "dataset_approval_status": snapshots.get("models/neurocore_edge/dataset_approval.json", {}).get("status"),
        "inventory_bytes": sum(row["size_bytes"] for row in inventory),
    }
    return bundle, summary


def build_archive(repo_root: str | Path, archive_path: str | Path,
                  report_path: str | Path, restored_json_path: str | Path | None = None) -> dict[str, Any]:
    bundle, summary = build_bundle(repo_root)
    archive = Path(archive_path).resolve()
    report_file = Path(report_path).resolve()
    archive.parent.mkdir(parents=True, exist_ok=True)
    report_file.parent.mkdir(parents=True, exist_ok=True)
    codec_report = encode_helix_map(bundle, archive)
    decoded = decode_helix_map(archive)
    exact_roundtrip = decoded == bundle
    if not exact_roundtrip:
        raise RuntimeError("Decoded NDHM bundle differs from the exact source bundle")
    validation = validate_helix_archive(archive)
    archive_bytes = archive.stat().st_size
    canonical_bytes = len(canonical_json_bytes(bundle))
    report = {
        "schema": "neurocore.ndhm.build_report.v1",
        "status": "PASS_EXACT_MAP_ROUNDTRIP_AND_HELIX_VALIDATION",
        "source": summary,
        "archive": {
            "path": archive.name,
            "size_bytes": archive_bytes,
            "size_mb_decimal": round(archive_bytes / 1_000_000, 6),
            "size_mib": round(archive_bytes / (1024 * 1024), 6),
            "sha256": sha256_bytes(archive.read_bytes()),
            "canonical_bundle_json_bytes": canonical_bytes,
            "canonical_json_to_archive_ratio": round(canonical_bytes / archive_bytes, 6) if archive_bytes else None,
            "target_156mb_bytes": 156_000_000,
            "target_156mb_pass": archive_bytes <= 156_000_000,
        },
        "codec": codec_report,
        "validation": validation,
        "roundtrip": {
            "exact_object_equality": exact_roundtrip,
            "source_bundle_sha256": sha256_bytes(canonical_json_bytes(bundle)),
            "decoded_bundle_sha256": sha256_bytes(canonical_json_bytes(decoded)),
        },
        "limitations": {
            "trained_checkpoint_payload_embedded": False,
            "external_model_weights_embedded": False,
            "tokenizer_asset_bytes_embedded": False,
            "runtime_inference_ready": False,
            "dna_alphabet_is_not_itself_a_compression_gain": True,
            "scope": "tracked repository architecture, source, map and external-reference inventory",
        },
    }
    report_file.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if restored_json_path:
        restored = Path(restored_json_path).resolve()
        restored.parent.mkdir(parents=True, exist_ok=True)
        restored.write_bytes(canonical_json_bytes(decoded) + b"\n")
        report["restored_json"] = {
            "path": restored.name,
            "size_bytes": restored.stat().st_size,
            "sha256": sha256_bytes(restored.read_bytes().rstrip(b"\n")),
        }
        report_file.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Build a real tracked NeuroCore NDHM structural-map bundle.")
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--archive-path", default="artifacts/neurocore_model_map.ndhm")
    parser.add_argument("--report-path", default="artifacts/neurocore_model_map_report.json")
    parser.add_argument("--restored-json-path", default="artifacts/neurocore_model_map_restored.json")
    args = parser.parse_args()
    try:
        report = build_archive(args.repo_root, args.archive_path, args.report_path, args.restored_json_path)
    except Exception as exc:
        print(f"NDHM_BUILD_FAIL: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
