#!/usr/bin/env python3
"""Pack verified, locally cached Kimi tensor ranges into a self-contained sparse NCPAY2 layer archive."""
from __future__ import annotations

import hashlib
import json
import os
import struct
import tempfile
import zlib
from pathlib import Path
from typing import Any, Mapping

MAGIC = b"NCPAY2\\0\\0"
SCHEMA = "neurocore.kimi.self_contained_weight_payload.v2"
WORKERS = 20
MAX_CHUNK_BYTES = 256 * 1024 * 1024


class SparseLayerPackError(RuntimeError):
    """Invalid sparse payload manifest or failed archive integrity check."""


def _hash_file(path: Path) -> tuple[int, str]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            size += len(block)
            digest.update(block)
    return size, digest.hexdigest()


def _write_chunk(out, tensor_name: str, chunk_index: int, source_offset: int,
                 raw: bytes, compression_level: int) -> dict[str, Any]:
    compressed = zlib.compress(raw, compression_level)
    raw_hash = hashlib.sha256(raw).hexdigest()
    header = json.dumps({
        "tensor": tensor_name,
        "chunk": chunk_index,
        "source_offset": source_offset,
        "raw_bytes": len(raw),
        "compressed_bytes": len(compressed),
        "raw_sha256": raw_hash,
        "codec": "zlib",
    }, sort_keys=True, separators=(",", ":")).encode("utf-8")
    archive_offset = out.tell()
    out.write(struct.pack("<I", len(header)))
    out.write(header)
    out.write(struct.pack("<Q", len(compressed)))
    out.write(compressed)
    return {
        "chunk_index": chunk_index,
        "source_offset": source_offset,
        "raw_bytes": len(raw),
        "compressed_bytes": len(compressed),
        "raw_sha256": raw_hash,
        "chunk_header_sha256": hashlib.sha256(header).hexdigest(),
        "archive_offset": archive_offset,
        "record_bytes": 4 + len(header) + 8 + len(compressed),
    }


def pack_sparse_layer_archive(
    catalog: Mapping[str, Any],
    payload_manifest: Mapping[str, Mapping[str, Any]],
    payload_root: Path | str,
    output_path: Path | str,
    *,
    layer_index: int,
    selected_experts: list[int],
    chunk_bytes: int = 8 * 1024 * 1024,
    compression_level: int = 6,
) -> dict[str, Any]:
    """Build a 20-part NCPAY2 archive from exact verified source tensor ranges.

    This archive is intentionally scoped to one layer and its selected experts;
    it is not marked as a complete model payload.
    """
    if catalog.get("schema") != "neurocore.kimi.global_atom_fabric.tensor_map.v1":
        raise SparseLayerPackError("unsupported Kimi tensor catalog schema")
    if not isinstance(catalog.get("tensors"), Mapping):
        raise SparseLayerPackError("catalog tensor index is missing")
    if type(layer_index) is not int or layer_index < 0:
        raise SparseLayerPackError("layer_index must be nonnegative")
    if (not isinstance(selected_experts, list) or not selected_experts
            or any(type(value) is not int or value < 0 for value in selected_experts)
            or len(set(selected_experts)) != len(selected_experts)):
        raise SparseLayerPackError("selected_experts must be unique nonnegative IDs")
    if type(chunk_bytes) is not int or not 1 <= chunk_bytes <= MAX_CHUNK_BYTES:
        raise SparseLayerPackError("chunk_bytes outside safe bounds")
    if type(compression_level) is not int or compression_level not in range(1, 10):
        raise SparseLayerPackError("compression_level must be in 1..9")
    if not isinstance(payload_manifest, Mapping) or not payload_manifest:
        raise SparseLayerPackError("sparse payload manifest is empty")

    root = Path(payload_root).resolve()
    output = Path(output_path).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    selected_set = set(selected_experts)
    tensor_names = sorted(payload_manifest)
    records: list[dict[str, Any]] = []
    raw_total = compressed_total = 0

    with tempfile.TemporaryDirectory(prefix="ncpay2-sparse-", dir=str(output.parent)) as temp:
        temp_root = Path(temp)
        part_paths = [temp_root / f"worker-{i:02d}.part" for i in range(WORKERS)]
        part_streams = []
        try:
            for part_path in part_paths:
                stream = part_path.open("wb")
                stream.write(MAGIC)
                part_streams.append(stream)

            for ordinal, tensor_name in enumerate(tensor_names):
                if not isinstance(tensor_name, str) or not tensor_name:
                    raise SparseLayerPackError("invalid tensor key in payload manifest")
                source = catalog["tensors"].get(tensor_name)
                item = payload_manifest[tensor_name]
                if not isinstance(source, Mapping) or not isinstance(item, Mapping):
                    raise SparseLayerPackError(f"{tensor_name}: missing catalog/manifest row")
                if source.get("name") != tensor_name or source.get("layer") != layer_index:
                    raise SparseLayerPackError(f"{tensor_name}: tensor identity/layer mismatch")
                expert_id = source.get("expert")
                if expert_id is not None and expert_id not in selected_set:
                    raise SparseLayerPackError(f"{tensor_name}: non-selected expert payload rejected")
                relative = item.get("file")
                if (not isinstance(relative, str) or Path(relative).is_absolute()
                        or ".." in Path(relative).parts):
                    raise SparseLayerPackError(f"{tensor_name}: unsafe cached payload path")
                source_path = (root / relative).resolve()
                if root not in source_path.parents or not source_path.is_file():
                    raise SparseLayerPackError(f"{tensor_name}: cached payload file missing")
                expected_bytes = int(source.get("payload_bytes", -1))
                if item.get("bytes") != expected_bytes or expected_bytes <= 0:
                    raise SparseLayerPackError(f"{tensor_name}: cached payload byte count mismatch")
                source_range = item.get("source_range")
                if (not isinstance(source_range, list) or len(source_range) != 2
                        or any(type(value) is not int for value in source_range)
                        or source_range[1] - source_range[0] != expected_bytes):
                    raise SparseLayerPackError(f"{tensor_name}: source byte range invalid")
                expected_hash = item.get("sha256")
                if not isinstance(expected_hash, str) or len(expected_hash) != 64:
                    raise SparseLayerPackError(f"{tensor_name}: manifest SHA-256 invalid")

                worker_id = ordinal % WORKERS
                part_stream = part_streams[worker_id]
                chunks = []
                digest = hashlib.sha256()
                received = 0
                compressed_bytes = 0
                with source_path.open("rb") as raw_file:
                    while True:
                        block = raw_file.read(chunk_bytes)
                        if not block:
                            break
                        chunks.append(_write_chunk(
                            part_stream, tensor_name, len(chunks),
                            source_range[0] + received, block, compression_level,
                        ))
                        digest.update(block)
                        received += len(block)
                        compressed_bytes += chunks[-1]["compressed_bytes"]
                if received != expected_bytes or digest.hexdigest() != expected_hash:
                    raise SparseLayerPackError(f"{tensor_name}: cached payload digest/length mismatch")

                row = {
                    "tensor": tensor_name,
                    "worker_id": worker_id,
                    "source_shard": source.get("shard"),
                    "dtype": source.get("dtype"),
                    "shape": source.get("shape"),
                    "storage_kind": source.get("storage_kind", "native"),
                    "role": source.get("role"),
                    "layer": layer_index,
                    "expert": expert_id,
                    "shared_expert": source.get("shared_expert"),
                    "source_payload_start": source_range[0],
                    "source_payload_bytes": received,
                    "source_payload_sha256": digest.hexdigest(),
                    "chunks": chunks,
                }
                records.append(row)
                raw_total += received
                compressed_total += compressed_bytes

            for stream in part_streams:
                stream.close()
            part_streams.clear()

            worker_parts = []
            data_offset = 0
            for worker_id, part_path in enumerate(part_paths):
                # NCPAY2 requires every worker slot to contain more than its magic.
                if part_path.stat().st_size == len(MAGIC):
                    with part_path.open("ab") as stream:
                        stream.write(b"\\0")
                size, digest = _hash_file(part_path)
                worker_parts.append({
                    "worker_id": worker_id,
                    "file": part_path.name,
                    "bytes": size,
                    "sha256": digest,
                    "data_offset": data_offset,
                })
                data_offset += size

            manifest = {
                "schema": SCHEMA,
                "status": "PASS_SELF_CONTAINED_SPARSE_LAYER_PAYLOAD_ARCHIVE",
                "scope": "sparse_layer_subset",
                "model_id": catalog.get("model_id"),
                "source_revision": catalog.get("revision"),
                "index_sha256": catalog.get("index_sha256"),
                "worker_count": WORKERS,
                "tensor_count": len(records),
                "layer_index": layer_index,
                "selected_experts": sorted(selected_set),
                "raw_weight_payload_bytes": raw_total,
                "compressed_payload_bytes": compressed_total,
                "worker_parts": worker_parts,
                "tensor_records": records,
                "runtime_source_fetch_required": False,
                "lossless_payload_storage": True,
                "random_access_chunk_index": True,
                "full_model_inference_ready": False,
            }
            raw_manifest = json.dumps(
                manifest, sort_keys=True, separators=(",", ":")
            ).encode("utf-8")
            temporary_output = output.with_suffix(output.suffix + ".tmp")
            with temporary_output.open("wb") as final:
                final.write(MAGIC)
                final.write(struct.pack("<Q", len(raw_manifest)))
                final.write(raw_manifest)
                for part_path in part_paths:
                    with part_path.open("rb") as source_file:
                        for block in iter(lambda: source_file.read(8 * 1024 * 1024), b""):
                            final.write(block)
                final.flush()
                os.fsync(final.fileno())
            os.replace(temporary_output, output)
        finally:
            for stream in part_streams:
                stream.close()

    archive_bytes, archive_hash = _hash_file(output)
    report = {
        "status": manifest["status"],
        "scope": manifest["scope"],
        "model_id": manifest["model_id"],
        "source_revision": manifest["source_revision"],
        "index_sha256": manifest["index_sha256"],
        "layer_index": layer_index,
        "selected_experts": sorted(selected_set),
        "tensor_count": len(records),
        "raw_weight_payload_bytes": raw_total,
        "compressed_payload_bytes": compressed_total,
        "archive_bytes": archive_bytes,
        "archive_sha256": archive_hash,
        "full_model_inference_ready": False,
        "runtime_source_fetch_required": False,
    }
    output.with_suffix(output.suffix + ".report.json").write_text(
        json.dumps(report, sort_keys=True, indent=2) + "\\n",
        encoding="utf-8",
    )
    return report


__all__ = ["SparseLayerPackError", "pack_sparse_layer_archive"]
