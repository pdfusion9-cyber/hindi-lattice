#!/usr/bin/env python3
"""NeuroCore Genome Format (NCGF) v1: lossless chunk map for on-demand weights.

This module builds a directory-based, self-contained genome from a complete
Safetensors tensor inventory and its original shard files. It chunks complete
shards independently, stores each unique chunk once by content hash, and maps
individual tensor payloads to the chunk spans needed for random-access restore.

NCGF is a DNA-inspired data-format metaphor, not a biological encoding. The
format preserves source bytes; it does not claim that metadata alone compresses
or reconstructs model weights.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import zlib
from pathlib import Path, PurePosixPath
from typing import Any, Mapping

FORMAT = "neurocore.genome"
SCHEMA_VERSION = 1
GENE_DOMAIN = b"NCGF-GENE-V1\0"
CHROMOSOME_DOMAIN = b"NCGF-CHROMOSOME-V1\0"
ROOT_DOMAIN = b"NCGF-ROOT-V1\0"
CHUNK_DOMAIN = b"NCGF-CHUNK-V1\0"


class GenomeFormatError(ValueError):
    """Invalid NCGF manifest, chunk, tensor span, or reconstructed payload."""


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def _stable_id(domain: bytes, value: str, prefix: str) -> str:
    return f"{prefix}:{hashlib.sha256(domain + value.encode('utf-8')).hexdigest()}"


def gene_id(model_id: str, revision: str, tensor_name: str) -> str:
    if not all(isinstance(x, str) and x for x in (model_id, revision, tensor_name)):
        raise GenomeFormatError("model_id, revision and tensor_name must be non-empty strings")
    return _stable_id(GENE_DOMAIN, f"{model_id}\0{revision}\0{tensor_name}", "NCGF1-GENE")


def chromosome_id(role: str) -> str:
    if not isinstance(role, str) or not role:
        raise GenomeFormatError("chromosome role must be a non-empty string")
    return _stable_id(CHROMOSOME_DOMAIN, role, "NCGF1-CHROMOSOME")


def _chunk_id(raw: bytes) -> str:
    return "NCGF1-CHUNK:" + hashlib.sha256(CHUNK_DOMAIN + raw).hexdigest()


def _safe_relative_path(value: str) -> str:
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise GenomeFormatError("chunk path must be a safe relative path")
    return path.as_posix()


def _encode_chunk(raw: bytes, level: int) -> tuple[bytes, str]:
    if not isinstance(raw, bytes) or not raw:
        raise GenomeFormatError("empty or non-byte chunks are not supported")
    compressed = zlib.compress(raw, level)
    if len(compressed) < len(raw):
        return compressed, "zlib"
    return raw, "raw"


def _decode_chunk(stored: bytes, descriptor: dict) -> bytes:
    codec = descriptor.get("codec")
    if codec == "raw":
        raw = stored
    elif codec == "zlib":
        try:
            raw = zlib.decompress(stored)
        except zlib.error as exc:
            raise GenomeFormatError("corrupt zlib genome chunk") from exc
    else:
        raise GenomeFormatError(f"unsupported chunk codec: {codec!r}")
    if len(stored) != int(descriptor["stored_bytes"]):
        raise GenomeFormatError("stored chunk byte count mismatch")
    if len(raw) != int(descriptor["raw_bytes"]):
        raise GenomeFormatError("decoded chunk byte count mismatch")
    if _sha(stored) != descriptor["stored_sha256"]:
        raise GenomeFormatError("stored chunk SHA-256 mismatch")
    if _sha(raw) != descriptor["raw_sha256"]:
        raise GenomeFormatError("raw chunk SHA-256 mismatch")
    if _chunk_id(raw) != descriptor["chunk_id"]:
        raise GenomeFormatError("content-addressed chunk ID mismatch")
    return raw


def _write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())


def _inventory_rows(document: dict) -> tuple[str, str, dict, dict]:
    if not isinstance(document, dict):
        raise GenomeFormatError("inventory must be a JSON object")
    if document.get("schema") != "neurocore.kimi.global_atom_fabric.tensor_map.v1":
        raise GenomeFormatError("unsupported source tensor inventory schema")
    model_id, revision = document.get("model_id"), document.get("revision")
    tensors, shards = document.get("tensors"), document.get("shards")
    if not isinstance(model_id, str) or not model_id or not isinstance(revision, str) or not revision:
        raise GenomeFormatError("source model_id/revision are missing")
    if not isinstance(tensors, dict) or not tensors or not isinstance(shards, dict) or not shards:
        raise GenomeFormatError("source tensor/shard inventories must be non-empty")
    if len(tensors) != int(document.get("tensor_count", -1)):
        raise GenomeFormatError("source tensor count does not reconcile")
    if len(shards) != int(document.get("shard_count", -1)):
        raise GenomeFormatError("source shard count does not reconcile")
    return model_id, revision, tensors, shards


def _chunk_shard(source: Path, shard_name: str, output_dir: Path,
                 chunk_bytes: int, compression_level: int) -> tuple[list[dict], dict[str, dict]]:
    if not source.is_file():
        raise FileNotFoundError(source)
    if chunk_bytes < 64 * 1024:
        raise GenomeFormatError("chunk_bytes must be at least 64 KiB")
    if not 0 <= compression_level <= 9:
        raise GenomeFormatError("zlib compression level must be in [0, 9]")

    chunks_dir = output_dir / "chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    catalog: dict[str, dict] = {}
    shard_hash = hashlib.sha256()
    offset = 0
    with source.open("rb") as handle:
        chunk_index = 0
        while True:
            raw = handle.read(chunk_bytes)
            if not raw:
                break
            shard_hash.update(raw)
            stored, codec = _encode_chunk(raw, compression_level)
            identifier = _chunk_id(raw)
            suffix = "zlib" if codec == "zlib" else "raw"
            relative_file = f"chunks/{identifier.split(':', 1)[1]}.{suffix}"
            descriptor = {
                "chunk_id": identifier,
                "codec": codec,
                "file": relative_file,
                "raw_bytes": len(raw),
                "raw_sha256": _sha(raw),
                "stored_bytes": len(stored),
                "stored_sha256": _sha(stored),
                "storage": "embedded",
            }
            prior = catalog.get(identifier)
            if prior is not None and prior != descriptor:
                raise GenomeFormatError("content-address collision or inconsistent duplicate chunk")
            if prior is None:
                target = output_dir / relative_file
                if target.exists():
                    existing = target.read_bytes()
                    _decode_chunk(existing, descriptor)
                else:
                    _write_bytes(target, stored)
                catalog[identifier] = descriptor
            rows.append({
                "chunk_id": identifier,
                "chunk_offset": offset,
                "raw_bytes": len(raw),
                "chunk_index": chunk_index,
            })
            offset += len(raw)
            chunk_index += 1
    return rows, {"_catalog": catalog, "_source_sha256": shard_hash.hexdigest(),
                  "_source_bytes": offset}


class _ChunkReader:
    """Small LRU cache for independently compressed chunks."""
    def __init__(self, genome_dir: Path, catalog: dict[str, dict], max_cached: int = 2):
        self.genome_dir = genome_dir
        self.catalog = catalog
        self.max_cached = max_cached
        self.cache: dict[str, bytes] = {}
        self.order: list[str] = []

    def get(self, chunk_id_value: str) -> bytes:
        if chunk_id_value in self.cache:
            self.order.remove(chunk_id_value)
            self.order.append(chunk_id_value)
            return self.cache[chunk_id_value]
        try:
            descriptor = self.catalog[chunk_id_value]
        except KeyError as exc:
            raise GenomeFormatError(f"unknown chunk reference: {chunk_id_value}") from exc
        relative = _safe_relative_path(descriptor["file"])
        stored = (self.genome_dir / relative).read_bytes()
        raw = _decode_chunk(stored, descriptor)
        self.cache[chunk_id_value] = raw
        self.order.append(chunk_id_value)
        while len(self.order) > self.max_cached:
            evicted = self.order.pop(0)
            del self.cache[evicted]
        return raw


def _tensor_spans(start: int, end: int, chunk_rows: list[dict]) -> list[dict]:
    spans = []
    cursor = start
    for chunk in chunk_rows:
        chunk_start = int(chunk["chunk_offset"])
        chunk_end = chunk_start + int(chunk["raw_bytes"])
        left = max(start, chunk_start)
        right = min(end, chunk_end)
        if right <= left:
            continue
        if left != cursor:
            raise GenomeFormatError("tensor payload has a gap or overlapping chunk coverage")
        spans.append({
            "chunk_id": chunk["chunk_id"],
            "chunk_offset": left - chunk_start,
            "tensor_offset": left - start,
            "raw_bytes": right - left,
        })
        cursor = right
    if cursor != end:
        raise GenomeFormatError("tensor payload is not fully covered by source shard chunks")
    return spans


def build_genome_directory(inventory: dict, shards_dir: str | Path,
                           output_dir: str | Path, *, chunk_bytes: int = 8 * 1024 * 1024,
                           compression_level: int = 6, pyramid_root_id: str | None = None) -> dict:
    """Build a lossless self-contained NCGF directory from all model shards.

    The source is copied into independently decodable chunk files. Memory use
    is bounded by a chunk plus a two-chunk LRU; no full shard/model is loaded.
    """
    model_id, revision, tensors, shards = _inventory_rows(inventory)
    source_dir = Path(shards_dir).expanduser().resolve()
    destination = Path(output_dir).expanduser().resolve()
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f"NCGF output directory must be empty: {destination}")
    destination.mkdir(parents=True, exist_ok=True)

    shard_catalog: dict[str, dict] = {}
    shard_rows: dict[str, dict] = {}
    for shard_name in sorted(shards):
        if Path(shard_name).name != shard_name:
            raise GenomeFormatError("source shard names must be basename-only")
        source = source_dir / shard_name
        if not source.is_file():
            raise FileNotFoundError(source)
        expected_size = int(shards[shard_name]["shard_size"])
        if source.stat().st_size != expected_size:
            raise GenomeFormatError(f"{shard_name}: source shard size mismatch")
        chunk_rows, details = _chunk_shard(source, shard_name, destination,
                                           chunk_bytes, compression_level)
        if details["_source_bytes"] != expected_size:
            raise GenomeFormatError(f"{shard_name}: chunked source byte count mismatch")
        for key, value in details["_catalog"].items():
            prior = shard_catalog.get(key)
            if prior is not None and prior != value:
                raise GenomeFormatError("global chunk catalog contains inconsistent duplicate IDs")
            shard_catalog[key] = value
        shard_rows[shard_name] = {
            "source_bytes": expected_size,
            "source_sha256": details["_source_sha256"],
            "chunks": chunk_rows,
        }

    reader = _ChunkReader(destination, shard_catalog)
    genes: list[dict] = []
    chromosome_genes: dict[str, list[str]] = {}
    seen_gene_ids: set[str] = set()
    observed_payload_bytes = 0
    for name in sorted(tensors):
        item = tensors[name]
        if not isinstance(item, dict) or item.get("name") != name:
            raise GenomeFormatError(f"{name}: tensor name/key mismatch")
        shard_name = item.get("shard")
        if shard_name not in shard_rows:
            raise GenomeFormatError(f"{name}: source shard is missing")
        start, end = item.get("payload_start"), item.get("payload_end")
        raw_bytes = item.get("payload_bytes")
        if any(type(x) is not int for x in (start, end, raw_bytes)) or start < 0 or end < start or end - start != raw_bytes:
            raise GenomeFormatError(f"{name}: invalid payload byte range")
        if end > shard_rows[shard_name]["source_bytes"]:
            raise GenomeFormatError(f"{name}: tensor payload extends beyond shard")
        spans = _tensor_spans(start, end, shard_rows[shard_name]["chunks"])
        digest = hashlib.sha256()
        for span in spans:
            raw_chunk = reader.get(span["chunk_id"])
            begin = int(span["chunk_offset"])
            piece = raw_chunk[begin:begin + int(span["raw_bytes"])]
            if len(piece) != int(span["raw_bytes"]):
                raise GenomeFormatError(f"{name}: truncated tensor payload span")
            digest.update(piece)
        tensor_sha = digest.hexdigest()
        gene = gene_id(model_id, revision, name)
        if gene in seen_gene_ids:
            raise GenomeFormatError("duplicate semantic gene ID")
        seen_gene_ids.add(gene)
        role = item.get("role") if isinstance(item.get("role"), str) and item.get("role") else "unclassified"
        chrom = chromosome_id(role)
        chromosome_genes.setdefault(chrom, []).append(gene)
        genes.append({
            "gene_id": gene,
            "tensor_name": name,
            "chromosome_id": chrom,
            "role": role,
            "layer": item.get("layer"),
            "expert": item.get("expert"),
            "shared_expert": item.get("shared_expert"),
            "dtype": item.get("dtype"),
            "shape": item.get("shape"),
            "raw_bytes": raw_bytes,
            "payload_sha256": tensor_sha,
            "payload_content_id": "NCGF1-CONTENT:" + tensor_sha,
            "source_shard": shard_name,
            "payload_spans": spans,
            "reconstruction": "byte_exact",
        })
        observed_payload_bytes += raw_bytes

    indexed_bytes = int(inventory.get("indexed_payload_bytes", -1))
    if observed_payload_bytes != indexed_bytes:
        raise GenomeFormatError(
            f"tensor payload coverage mismatch: genes={observed_payload_bytes}, inventory={indexed_bytes}"
        )

    chromosomes = []
    for role_id, ids in sorted(chromosome_genes.items()):
        role = next(row["role"] for row in genes if row["chromosome_id"] == role_id)
        chromosomes.append({"chromosome_id": role_id, "role": role,
                            "gene_count": len(ids), "gene_ids": ids})

    model_meta = {
        "model_id": model_id,
        "revision": revision,
        "config_sha256": inventory.get("config_sha256"),
        "index_sha256": inventory.get("index_sha256"),
        "tokenizer_sha256": inventory.get("tokenizer_sha256"),
    }
    root_material = {
        "model": model_meta,
        "pyramid_root_id": pyramid_root_id,
        "genes": [row["gene_id"] for row in genes],
        "chunks": sorted(shard_catalog),
    }
    root_hash = hashlib.sha256(ROOT_DOMAIN + _canonical_json(root_material)).hexdigest()
    manifest = {
        "format": FORMAT,
        "schema_version": SCHEMA_VERSION,
        "format_name": "NeuroCore Genome Format",
        "encoding_metaphor": "DNA-inspired hierarchical content-addressed pyramid; not biological data",
        "genome_root_id": "NCGF1-ROOT:" + root_hash,
        "pyramid_root_id": pyramid_root_id,
        "model": model_meta,
        "decoder": {
            "reconstruction": "original_safetensors_shard_bytes_v1",
            "chunk_codecs": sorted({x["codec"] for x in shard_catalog.values()}),
            "random_access": "gene_payload_spans",
            "runtime_inference_ready": False,
        },
        "storage": {
            "mode": "embedded_lossless",
            "weight_payload_self_contained": True,
            "runtime_bundle_self_contained": False,
            "weights_embedded": True,
            "lossless": True,
            "external_weight_reference_required": False,
        },
        "runtime_assets": {
            "embedded": False,
            "required_for_inference": [
                "model_config_and_architecture",
                "tokenizer_vocabulary_and_rules",
                "MXFP4_or_other_dtype_decoders",
                "inference_runtime_and_operator_kernels",
            ],
        },
        "coverage": {
            "tensor_count_expected": int(inventory["tensor_count"]),
            "tensor_count_embedded": len(genes),
            "tensor_coverage_ratio": len(genes) / max(1, int(inventory["tensor_count"])),
            "weight_payload_bytes_expected": indexed_bytes,
            "weight_payload_bytes_indexed": observed_payload_bytes,
            "weight_payload_coverage_ratio": observed_payload_bytes / max(1, indexed_bytes),
            "source_shard_count": len(shard_rows),
            "source_shard_bytes": sum(x["source_bytes"] for x in shard_rows.values()),
            "unique_chunk_count": len(shard_catalog),
            "embedded_chunk_bytes": sum(x["stored_bytes"] for x in shard_catalog.values()),
        },
        "chromosomes": chromosomes,
        "genes": genes,
        "chunks": sorted(shard_catalog.values(), key=lambda x: x["chunk_id"]),
        "shards": shard_rows,
        "target_156mb_proven": False,
        "compression_10000x_proven": False,
    }
    manifest_bytes = _canonical_json(manifest)
    manifest_path = destination / "manifest.json"
    _write_bytes(manifest_path, manifest_bytes)
    return {
        "status": "PASS_NCGF_SELF_CONTAINED_WEIGHT_PAYLOAD_CREATED",
        "format": FORMAT,
        "genome_root_id": manifest["genome_root_id"],
        "manifest_path": str(manifest_path),
        "manifest_bytes": len(manifest_bytes),
        "gene_count": len(genes),
        "chromosome_count": len(chromosomes),
        "shard_count": len(shard_rows),
        "unique_chunk_count": len(shard_catalog),
        "source_shard_bytes": manifest["coverage"]["source_shard_bytes"],
        "weight_payload_bytes": observed_payload_bytes,
        "embedded_chunk_bytes": manifest["coverage"]["embedded_chunk_bytes"],
        "archive_directory_bytes": sum(p.stat().st_size for p in destination.rglob("*") if p.is_file()),
        "tensor_coverage_ratio": manifest["coverage"]["tensor_coverage_ratio"],
        "weight_payload_coverage_ratio": manifest["coverage"]["weight_payload_coverage_ratio"],
        "weight_payload_self_contained": True,
        "runtime_bundle_self_contained": False,
        "lossless": True,
        "runtime_inference_ready": False,
        "target_156mb_proven": False,
        "compression_10000x_proven": False,
    }


def load_manifest(genome_dir: str | Path) -> dict:
    path = Path(genome_dir).expanduser().resolve() / "manifest.json"
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise GenomeFormatError("cannot read NCGF manifest") from exc
    if not isinstance(manifest, dict) or manifest.get("format") != FORMAT or manifest.get("schema_version") != SCHEMA_VERSION:
        raise GenomeFormatError("unsupported NCGF manifest")
    return manifest


def _validated_indexes(manifest: dict) -> tuple[dict[str, dict], dict[str, dict]]:
    if manifest.get("format") != FORMAT or manifest.get("schema_version") != SCHEMA_VERSION:
        raise GenomeFormatError("unsupported NCGF format")
    genes = manifest.get("genes")
    chunks = manifest.get("chunks")
    if not isinstance(genes, list) or not isinstance(chunks, list):
        raise GenomeFormatError("NCGF gene/chunk tables are missing")
    gene_index: dict[str, dict] = {}
    seen_names: set[str] = set()
    for row in genes:
        if not isinstance(row, dict) or not isinstance(row.get("gene_id"), str):
            raise GenomeFormatError("invalid NCGF gene record")
        if row["gene_id"] in gene_index:
            raise GenomeFormatError("duplicate gene ID")
        name = row.get("tensor_name")
        if not isinstance(name, str) or not name or name in seen_names:
            raise GenomeFormatError("missing or duplicate semantic tensor name")
        seen_names.add(name)
        expected_id = gene_id(manifest["model"]["model_id"], manifest["model"]["revision"], name)
        if expected_id != row["gene_id"]:
            raise GenomeFormatError("gene ID does not match semantic tensor identity")
        if row.get("reconstruction") != "byte_exact":
            raise GenomeFormatError("only explicitly byte-exact genes are accepted by v1")
        if row.get("chromosome_id") != chromosome_id(row.get("role")):
            raise GenomeFormatError("gene chromosome ID does not match its role")
        gene_index[row["gene_id"]] = row
    chunk_index: dict[str, dict] = {}
    for row in chunks:
        if not isinstance(row, dict) or not isinstance(row.get("chunk_id"), str):
            raise GenomeFormatError("invalid NCGF chunk record")
        if row["chunk_id"] in chunk_index:
            raise GenomeFormatError("duplicate chunk ID")
        if row.get("storage") != "embedded":
            raise GenomeFormatError("self-contained NCGF v1 cannot contain external chunks")
        _safe_relative_path(row.get("file", ""))
        chunk_index[row["chunk_id"]] = row
    if len(gene_index) != int(manifest.get("coverage", {}).get("tensor_count_embedded", -1)):
        raise GenomeFormatError("gene count does not match coverage manifest")
    if len(chunk_index) != int(manifest.get("coverage", {}).get("unique_chunk_count", -1)):
        raise GenomeFormatError("chunk count does not match coverage manifest")

    # Check chromosome membership is a complete, duplicate-free partition of genes.
    chromosomes = manifest.get("chromosomes")
    if not isinstance(chromosomes, list):
        raise GenomeFormatError("NCGF chromosome table is missing")
    seen_members: set[str] = set()
    seen_chromosomes: set[str] = set()
    for chromosome in chromosomes:
        if not isinstance(chromosome, dict):
            raise GenomeFormatError("invalid chromosome record")
        cid = chromosome.get("chromosome_id")
        role = chromosome.get("role")
        members = chromosome.get("gene_ids")
        if cid in seen_chromosomes or cid != chromosome_id(role) or not isinstance(members, list):
            raise GenomeFormatError("duplicate or invalid chromosome identity/membership")
        seen_chromosomes.add(cid)
        if len(members) != int(chromosome.get("gene_count", -1)):
            raise GenomeFormatError("chromosome gene count does not reconcile")
        for member in members:
            if member not in gene_index or member in seen_members:
                raise GenomeFormatError("chromosome references a missing or duplicate gene")
            if gene_index[member]["chromosome_id"] != cid:
                raise GenomeFormatError("gene is assigned to the wrong chromosome")
            seen_members.add(member)
    if seen_members != set(gene_index):
        raise GenomeFormatError("not every gene is assigned to exactly one chromosome")

    # Check every tensor's ordered spans, byte bounds and semantic offsets.
    for row in gene_index.values():
        cursor = 0
        spans = row.get("payload_spans")
        if not isinstance(spans, list):
            raise GenomeFormatError("gene payload span table is missing")
        for span in spans:
            if not isinstance(span, dict) or span.get("chunk_id") not in chunk_index:
                raise GenomeFormatError("gene references an unknown payload chunk")
            chunk = chunk_index[span["chunk_id"]]
            chunk_offset = span.get("chunk_offset")
            tensor_offset = span.get("tensor_offset")
            length = span.get("raw_bytes")
            if any(type(x) is not int for x in (chunk_offset, tensor_offset, length)):
                raise GenomeFormatError("gene span offsets/lengths must be integers")
            if chunk_offset < 0 or tensor_offset != cursor or length <= 0 or chunk_offset + length > int(chunk["raw_bytes"]):
                raise GenomeFormatError("gene span is out of range or not contiguous")
            cursor += length
        if cursor != int(row.get("raw_bytes", -1)):
            raise GenomeFormatError("gene span bytes do not reconcile with tensor payload length")

    root_material = {
        "model": manifest["model"],
        "pyramid_root_id": manifest.get("pyramid_root_id"),
        "genes": [row["gene_id"] for row in genes],
        "chunks": sorted(chunk_index),
    }
    expected_root = "NCGF1-ROOT:" + hashlib.sha256(ROOT_DOMAIN + _canonical_json(root_material)).hexdigest()
    if manifest.get("genome_root_id") != expected_root:
        raise GenomeFormatError("genome root hash does not match its gene/chunk inventory")
    return gene_index, chunk_index


def validate_genome_directory(genome_dir: str | Path) -> dict:
    root = Path(genome_dir).expanduser().resolve()
    manifest = load_manifest(root)
    gene_index, chunk_index = _validated_indexes(manifest)
    reader = _ChunkReader(root, chunk_index)
    for name, shard in manifest.get("shards", {}).items():
        cursor = 0
        shard_hash = hashlib.sha256()
        for row in shard.get("chunks", []):
            if int(row["chunk_offset"]) != cursor:
                raise GenomeFormatError(f"{name}: shard chunk coverage has a gap/overlap")
            raw = reader.get(row["chunk_id"])
            if len(raw) != int(row["raw_bytes"]):
                raise GenomeFormatError(f"{name}: shard chunk length mismatch")
            shard_hash.update(raw)
            cursor += len(raw)
        if cursor != int(shard["source_bytes"]):
            raise GenomeFormatError(f"{name}: shard raw bytes do not reconcile")
        if shard_hash.hexdigest() != shard["source_sha256"]:
            raise GenomeFormatError(f"{name}: original shard digest mismatch")

    payload_total = 0
    for row in gene_index.values():
        digest = hashlib.sha256()
        raw_total = 0
        for span in row.get("payload_spans", []):
            chunk = reader.get(span["chunk_id"])
            start, count = int(span["chunk_offset"]), int(span["raw_bytes"])
            piece = chunk[start:start + count]
            if len(piece) != count:
                raise GenomeFormatError(f"{row['tensor_name']}: truncated gene span")
            digest.update(piece)
            raw_total += len(piece)
        if raw_total != int(row["raw_bytes"]) or digest.hexdigest() != row["payload_sha256"]:
            raise GenomeFormatError(f"{row['tensor_name']}: gene payload integrity mismatch")
        payload_total += raw_total
    coverage = manifest["coverage"]
    if len(gene_index) != int(coverage["tensor_count_expected"]):
        raise GenomeFormatError("not all source tensors have NCGF genes")
    if payload_total != int(coverage["weight_payload_bytes_expected"]):
        raise GenomeFormatError("not all source weight payload bytes are represented")
    if not manifest["storage"].get("weight_payload_self_contained") or not manifest["storage"].get("weights_embedded"):
        raise GenomeFormatError("manifest falsely labels external-reference weight data as self-contained")
    if manifest["storage"].get("runtime_bundle_self_contained"):
        raise GenomeFormatError("v1 must not claim inference assets are embedded")
    return {
        "status": "PASS_NCGF_FULL_PAYLOAD_INTEGRITY",
        "genome_root_id": manifest["genome_root_id"],
        "gene_count": len(gene_index),
        "chunk_count": len(chunk_index),
        "shard_count": len(manifest["shards"]),
        "weight_payload_bytes_verified": payload_total,
        "weight_payload_self_contained": True,
        "runtime_bundle_self_contained": False,
        "lossless": True,
    }


def reconstruct_gene(genome_dir: str | Path, gene_identifier: str) -> bytes:
    root = Path(genome_dir).expanduser().resolve()
    manifest = load_manifest(root)
    genes, chunks = _validated_indexes(manifest)
    if gene_identifier not in genes:
        raise GenomeFormatError("unknown NCGF gene ID")
    row = genes[gene_identifier]
    reader = _ChunkReader(root, chunks)
    output = bytearray()
    for span in row["payload_spans"]:
        raw = reader.get(span["chunk_id"])
        start, count = int(span["chunk_offset"]), int(span["raw_bytes"])
        output.extend(raw[start:start + count])
    result = bytes(output)
    if len(result) != int(row["raw_bytes"]) or _sha(result) != row["payload_sha256"]:
        raise GenomeFormatError("reconstructed gene bytes failed length/hash validation")
    return result


def reconstruct_shard(genome_dir: str | Path, shard_name: str, output_path: str | Path) -> dict:
    root = Path(genome_dir).expanduser().resolve()
    manifest = load_manifest(root)
    _, chunks = _validated_indexes(manifest)
    if shard_name not in manifest.get("shards", {}):
        raise GenomeFormatError("unknown NCGF source shard")
    row = manifest["shards"][shard_name]
    reader = _ChunkReader(root, chunks)
    target = Path(output_path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    total = 0
    with target.open("wb") as handle:
        for span in row["chunks"]:
            raw = reader.get(span["chunk_id"])
            handle.write(raw)
            digest.update(raw)
            total += len(raw)
        handle.flush()
        os.fsync(handle.fileno())
    if total != int(row["source_bytes"]) or digest.hexdigest() != row["source_sha256"]:
        target.unlink(missing_ok=True)
        raise GenomeFormatError("reconstructed shard is not byte-identical to source")
    return {"status": "PASS_BYTE_EXACT_SHARD_RECONSTRUCTION", "bytes": total,
            "sha256": digest.hexdigest(), "output": str(target)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build")
    build.add_argument("--inventory", type=Path, required=True)
    build.add_argument("--shards-dir", type=Path, required=True)
    build.add_argument("--output-dir", type=Path, required=True)
    build.add_argument("--chunk-bytes", type=int, default=8 * 1024 * 1024)
    build.add_argument("--compression-level", type=int, default=6)
    build.add_argument("--pyramid-root-id")
    validate = sub.add_parser("validate")
    validate.add_argument("--genome-dir", type=Path, required=True)
    restore = sub.add_parser("restore-shard")
    restore.add_argument("--genome-dir", type=Path, required=True)
    restore.add_argument("--shard-name", required=True)
    restore.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "build":
        try:
            inventory = json.loads(args.inventory.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise SystemExit(f"cannot read input inventory: {exc}") from exc
        report = build_genome_directory(
            inventory, args.shards_dir, args.output_dir,
            chunk_bytes=args.chunk_bytes,
            compression_level=args.compression_level,
            pyramid_root_id=args.pyramid_root_id,
        )
    elif args.command == "validate":
        report = validate_genome_directory(args.genome_dir)
    else:
        report = reconstruct_shard(args.genome_dir, args.shard_name, args.output)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
