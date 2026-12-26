#!/usr/bin/env python3
"""Internal on-demand weight generator over a self-contained NCBAF3 archive.

No source checkpoint fetch is performed by this module. It reconstructs tensors
from the compressed archive's global basis, per-tensor codes and residuals.
NCBAF3 is a lossy representation; exact fidelity must be measured against the
original checkpoint during offline archive creation.
"""
from __future__ import annotations

import hashlib
import json
import math
import struct
from pathlib import Path
from typing import Any

from canonical_atom_lazy_runtime import (
    BoundedTensorBuffer,
    LazyAtomArchiveError,
    LazyModelAtomArchive,
)


class InternalWeightGeneratorError(ValueError):
    """Invalid internal archive, tensor request or generator manifest."""


class InternalWeightGenerator:
    """Generate only requested tensor weights from an internal compressed map."""

    def __init__(self, archive_path: str | Path, manifest_path: str | Path,
                 cache_bytes: int = 512 * 1024 * 1024):
        if type(cache_bytes) is not int or cache_bytes <= 0:
            raise InternalWeightGeneratorError("cache_bytes must be a positive integer")
        self.archive_path = Path(archive_path)
        self.manifest_path = Path(manifest_path)
        try:
            self.manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise InternalWeightGeneratorError("internal generator manifest is unavailable or invalid") from exc
        if self.manifest.get("schema") != "neurocore.internal_weight_generator_manifest.v1":
            raise InternalWeightGeneratorError("unsupported generator manifest schema")
        if self.manifest.get("weight_source") != "self_contained_compressed_archive":
            raise InternalWeightGeneratorError("generator must use internal archive, not remote source")
        try:
            self.archive = LazyModelAtomArchive.open(self.archive_path)
        except (OSError, LazyAtomArchiveError) as exc:
            raise InternalWeightGeneratorError("internal compressed archive failed validation") from exc
        if self.manifest.get("archive_sha256") != self._sha_file(self.archive_path):
            raise InternalWeightGeneratorError("internal archive SHA-256 mismatch")
        expected = self.manifest.get("tensors")
        if not isinstance(expected, dict) or set(expected) != set(self.archive.tensor_names()):
            raise InternalWeightGeneratorError("manifest tensor coverage differs from internal archive")
        for name, record in expected.items():
            if list(self.archive.tensor_shape(name)) != record.get("shape"):
                raise InternalWeightGeneratorError(f"{name}: tensor shape differs from generator manifest")
        self.cache = BoundedTensorBuffer(cache_bytes)
        self.generated_count = 0
        self.generated_bytes = 0

    @staticmethod
    def _sha_file(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()

    def tensor_names(self) -> tuple[str, ...]:
        return self.archive.tensor_names()

    def tensor_shape(self, name: str) -> tuple[int, ...]:
        if name not in self.manifest["tensors"]:
            raise InternalWeightGeneratorError(f"tensor not mapped internally: {name}")
        return self.archive.tensor_shape(name)

    def generate_tensor_f32(self, name: str) -> bytes:
        """Reconstruct a requested tensor as little-endian FP32 bytes."""
        if name not in self.manifest["tensors"]:
            raise InternalWeightGeneratorError(f"tensor not mapped internally: {name}")
        payload = self.archive.load_tensor(name, self.cache)
        expected_bytes = math.prod(self.archive.tensor_shape(name)) * 4
        if len(payload) != expected_bytes:
            raise InternalWeightGeneratorError(f"{name}: reconstructed FP32 byte count mismatch")
        if hashlib.sha256(payload).hexdigest() != self.manifest["tensors"][name].get("decoded_f32_sha256"):
            raise InternalWeightGeneratorError(f"{name}: reconstructed tensor hash mismatch")
        self.generated_count += 1
        self.generated_bytes += len(payload)
        return payload

    def generate_router_plan(self, plan: dict[str, Any]) -> dict[str, bytes]:
        if not isinstance(plan, dict) or plan.get("routing_source") != "actual_model_router_outputs":
            raise InternalWeightGeneratorError("only actual router output may select tensor generation")
        names = list(plan.get("global_tensor_keys", []))
        layers = plan.get("layers", {})
        if not isinstance(layers, dict):
            raise InternalWeightGeneratorError("router plan layers must be a mapping")
        for layer in sorted(layers, key=lambda value: int(value)):
            if not isinstance(layers[layer], list):
                raise InternalWeightGeneratorError("router plan tensor keys must be lists")
            names.extend(layers[layer])
        if len(names) != len(set(names)):
            raise InternalWeightGeneratorError("router plan has duplicate tensor requests")
        return {name: self.generate_tensor_f32(name) for name in names}

    def release_tensor(self, name: str) -> None:
        """Drop cached tensor bytes; subsequent request regenerates from archive."""
        key = str(self.archive_path.resolve()) + "::" + name
        if key in self.cache._items:
            old = self.cache._items.pop(key)
            self.cache.current_bytes -= len(old)

    def release_all(self) -> None:
        self.cache.clear()

    def stats(self) -> dict[str, Any]:
        return {
            "status": "PASS_INTERNAL_ARCHIVE_WEIGHT_GENERATOR",
            "weight_source": "self_contained_compressed_archive",
            "network_fetch_during_generation": False,
            "original_checkpoint_required_at_runtime": False,
            "tensor_count_in_map": len(self.archive.tensor_names()),
            "generated_tensor_count": self.generated_count,
            "generated_fp32_bytes_total": self.generated_bytes,
            "cache": self.cache.stats(),
            "archive_io": self.archive.io_stats(),
            "reconstruction_fidelity": self.manifest.get("reconstruction_fidelity", "unverified"),
            "exact_original_weight_reconstruction": self.manifest.get("exact_original_weight_reconstruction", False),
        }


def build_manifest(archive_path: str | Path, archive: LazyModelAtomArchive,
                  decoded_tensor_sha256: dict[str, str], *,
                  source_model: str, source_revision: str,
                  source_checkpoint_sha256: str | None,
                  fidelity: str, exact: bool) -> dict[str, Any]:
    names = archive.tensor_names()
    if set(decoded_tensor_sha256) != set(names):
        raise InternalWeightGeneratorError("decoded hashes must cover every archive tensor")
    if fidelity not in {"lossless", "approximate", "unverified"}:
        raise InternalWeightGeneratorError("fidelity must be lossless, approximate, or unverified")
    if exact and fidelity != "lossless":
        raise InternalWeightGeneratorError("exact reconstruction requires lossless fidelity label")
    return {
        "schema": "neurocore.internal_weight_generator_manifest.v1",
        "generator": "NCWG1",
        "weight_source": "self_contained_compressed_archive",
        "source_model": source_model,
        "source_revision": source_revision,
        "source_checkpoint_sha256": source_checkpoint_sha256,
        "archive_path": str(Path(archive_path)),
        "archive_sha256": InternalWeightGenerator._sha_file(Path(archive_path)),
        "tensor_count": len(names),
        "tensors": {
            name: {"shape": list(archive.tensor_shape(name)),
                  "decoded_f32_sha256": decoded_tensor_sha256[name]}
            for name in names
        },
        "reconstruction_fidelity": fidelity,
        "exact_original_weight_reconstruction": bool(exact),
        "network_fetch_during_generation": False,
        "original_checkpoint_required_at_runtime": False,
    }
