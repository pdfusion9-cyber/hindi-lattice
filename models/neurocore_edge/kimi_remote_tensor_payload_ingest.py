#!/usr/bin/env python3
"""Fetch bounded, resumable byte ranges for tensors in a pinned Safetensors checkpoint.

The default CLI budget is one chunk. Bytes are stored opaquely with SHA-256
verification; this code does not decode MXFP4, change NeuroCore, or train it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sqlite3
import sys
from pathlib import Path
from typing import Any, Callable

import requests
from huggingface_hub import hf_hub_url

DEFAULT_MODEL_ID = "moonshotai/Kimi-K3.1-Pro"
DEFAULT_REVISION = "c51ef0766d2cef8b78c972f97710245f9866c939"
REVISION_RE = re.compile(r"^[0-9a-f]{40}$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
ATOM_RE = re.compile(r"^[0-9a-f]{32}$")
RANGE_RE = re.compile(r"^bytes (\d+)-(\d+)/(\d+)$")
MAX_CHUNK_BYTES = 256 * 1024 * 1024


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=60)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA synchronous=FULL")
    db.executescript("""
      CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY,value TEXT NOT NULL);
      CREATE TABLE IF NOT EXISTS chunks(
        atom_id TEXT NOT NULL, tensor_key TEXT NOT NULL, source_shard TEXT NOT NULL,
        chunk_index INTEGER NOT NULL, relative_offset INTEGER NOT NULL,
        source_start INTEGER NOT NULL, nbytes INTEGER NOT NULL, sha256 TEXT NOT NULL,
        blob_relpath TEXT NOT NULL, PRIMARY KEY(atom_id,chunk_index));
      CREATE INDEX IF NOT EXISTS chunks_by_tensor ON chunks(tensor_key);
    """)
    return db


def _check_identity(db: sqlite3.Connection, model_id: str, revision: str,
                    index_sha256: str, chunk_bytes: int, worker_count: int, worker_index: int) -> None:
    expected = {
        "schema": "1", "model_id": model_id, "revision": revision,
        "index_sha256": index_sha256, "chunk_bytes": str(chunk_bytes),
        "worker_count": str(worker_count), "worker_index": str(worker_index),
    }
    existing = {row["key"]: row["value"] for row in db.execute("SELECT key,value FROM meta")}
    if existing and any(existing.get(k) != v for k, v in expected.items()):
        raise ValueError("resume DB identity mismatch: model/revision/index/chunk/worker plan changed")
    with db:
        db.executemany("INSERT OR REPLACE INTO meta(key,value) VALUES(?,?)", list(expected.items()))


def _download_range(url: str, start: int, end: int, token: str | None,
                    expected_total: int) -> bytes:
    if start < 0 or end < start or expected_total <= end:
        raise ValueError("invalid requested source byte range")
    headers = {
        "Range": f"bytes={start}-{end}",
        "Accept-Encoding": "identity",
        "User-Agent": "NeuroCore-Kimi-Resumable-Payload-Ingest/1.0",
    }
    if token:
        headers["Authorization"] = "Bearer " + token
    response = requests.get(url, headers=headers, timeout=(20, 180), stream=True)
    try:
        if response.status_code != 206:
            raise RuntimeError(
                f"source did not honor bounded Range request (HTTP {response.status_code}); "
                "refusing a full-shard response"
            )
        match = RANGE_RE.fullmatch(response.headers.get("Content-Range", ""))
        if not match:
            raise RuntimeError("source returned missing or invalid Content-Range")
        got_start, got_end, got_total = map(int, match.groups())
        if (got_start, got_end, got_total) != (start, end, expected_total):
            raise RuntimeError(
                f"source Content-Range mismatch: got {got_start}-{got_end}/{got_total}, "
                f"expected {start}-{end}/{expected_total}"
            )
        expected_length = end - start + 1
        content_length = response.headers.get("Content-Length")
        if content_length is not None and int(content_length) != expected_length:
            raise RuntimeError("source Content-Length does not match requested range")
        body = response.raw.read(expected_length + 1)
        if len(body) != expected_length:
            raise RuntimeError("source returned truncated or oversized range bytes")
        return body
    finally:
        response.close()


def _safe_blob_path(root: Path, relative: str) -> Path:
    candidate = Path(relative)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise ValueError("unsafe blob path in resume database")
    root = root.resolve()
    path = (root / candidate).resolve()
    if root not in path.parents:
        raise ValueError("blob path escaped output directory")
    return path


def _persist_blob(root: Path, atom_id: str, chunk_index: int, payload: bytes) -> tuple[str, str]:
    relative = f"blobs/{atom_id}/{chunk_index:08d}.bin"
    destination = _safe_blob_path(root, relative)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".part")
    temporary.unlink(missing_ok=True)
    digest = _sha(payload)
    try:
        with temporary.open("xb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return relative, digest


def _valid_existing_blob(root: Path, row: sqlite3.Row, expected_offset: int,
                         expected_size: int) -> bool:
    if row["relative_offset"] != expected_offset or row["nbytes"] != expected_size:
        raise ValueError("saved chunk geometry mismatch; refusing unsafe resume")
    path = _safe_blob_path(root, row["blob_relpath"])
    if not path.is_file() or path.stat().st_size != expected_size:
        return False
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest() == row["sha256"]


def _load_manifests(tensor_manifest: Path, shard_manifest: Path,
                    model_id: str, revision: str) -> tuple[dict[str, dict[str, Any]], str]:
    shard_rows = json.loads(shard_manifest.read_text(encoding="utf-8"))
    if not isinstance(shard_rows, list) or not shard_rows:
        raise ValueError("shard manifest must be a non-empty JSON array")
    shards: dict[str, dict[str, Any]] = {}
    for row in shard_rows:
        name = row.get("source_shard")
        if not isinstance(name, str) or Path(name).name != name or not name.endswith(".safetensors"):
            raise ValueError("shard manifest contains an unsafe shard name")
        size, header_bytes = row.get("shard_size_bytes"), row.get("header_bytes")
        if any(isinstance(v, bool) or not isinstance(v, int) for v in (size, header_bytes)):
            raise ValueError(f"{name}: invalid shard sizes in manifest")
        if size <= 0 or header_bytes < 8 or header_bytes >= size:
            raise ValueError(f"{name}: impossible shard/header size")
        if name in shards:
            raise ValueError(f"duplicate shard row: {name}")
        shards[name] = {"shard_size_bytes": size, "header_bytes": header_bytes}
    index_hashes: set[str] = set()
    with tensor_manifest.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("source_model") != model_id or row.get("source_revision") != revision:
                raise ValueError(f"tensor manifest line {line_number}: source model/revision mismatch")
            index_hash = row.get("index_sha256")
            if not isinstance(index_hash, str) or not SHA256_RE.fullmatch(index_hash):
                raise ValueError(f"tensor manifest line {line_number}: invalid index SHA-256")
            index_hashes.add(index_hash)
            name = row.get("source_shard")
            if name not in shards:
                raise ValueError(f"tensor manifest line {line_number}: shard absent from shard manifest")
            atom = row.get("atlas_atom_id")
            if not isinstance(atom, str) or not ATOM_RE.fullmatch(atom):
                raise ValueError(f"tensor manifest line {line_number}: invalid Atlas atom ID")
            offsets = row.get("data_offsets")
            stored_bytes = row.get("stored_bytes")
            if not isinstance(offsets, list) or len(offsets) != 2:
                raise ValueError(f"tensor manifest line {line_number}: invalid data_offsets")
            start, end = offsets
            if any(isinstance(v, bool) or not isinstance(v, int) for v in offsets):
                raise ValueError(f"tensor manifest line {line_number}: offsets must be integers")
            shard = shards[name]
            if start < 0 or end < start or end - start != stored_bytes:
                raise ValueError(f"tensor manifest line {line_number}: tensor byte size mismatch")
            if shard["header_bytes"] + end > shard["shard_size_bytes"]:
                raise ValueError(f"tensor manifest line {line_number}: tensor extends beyond shard")
            if not isinstance(row.get("tensor_key"), str) or not row["tensor_key"]:
                raise ValueError(f"tensor manifest line {line_number}: missing tensor key")
    if len(index_hashes) != 1:
        raise ValueError("tensor manifest is empty or mixes multiple source indexes")
    return shards, next(iter(index_hashes))


def ingest_remote_payload(
    tensor_manifest: Path,
    shard_manifest: Path,
    state_db: Path,
    output_dir: Path,
    *,
    model_id: str = DEFAULT_MODEL_ID,
    revision: str = DEFAULT_REVISION,
    chunk_bytes: int = 1024 * 1024,
    worker_count: int = 1,
    worker_index: int = 0,
    max_new_chunks: int | None = 1,
    token: str | None = None,
    range_get: Callable[[str, int, int, str | None, int], bytes] | None = None,
) -> dict[str, Any]:
    if not REVISION_RE.fullmatch(revision):
        raise ValueError("revision must be an immutable 40-character commit SHA")
    if not 1 <= chunk_bytes <= MAX_CHUNK_BYTES:
        raise ValueError(f"chunk_bytes must be in [1, {MAX_CHUNK_BYTES}]")
    if worker_count < 1 or not 0 <= worker_index < worker_count:
        raise ValueError("worker_index must be in [0, worker_count)")
    if max_new_chunks is not None and max_new_chunks < 1:
        raise ValueError("max_new_chunks must be positive or None")
    shards, index_sha = _load_manifests(tensor_manifest, shard_manifest, model_id, revision)
    ordered_shards = sorted(shards)
    assigned = {name for i, name in enumerate(ordered_shards) if i % worker_count == worker_index}
    output = Path(output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    db = _connect(Path(state_db))
    fetch = range_get or _download_range
    stats = {"new_chunks": 0, "new_bytes": 0, "resumed_chunks": 0, "verified_bytes": 0}
    paused = False
    urls: dict[str, str] = {}
    try:
        _check_identity(db, model_id, revision, index_sha, chunk_bytes, worker_count, worker_index)
        with tensor_manifest.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                item = json.loads(line)
                shard_name = item["source_shard"]
                if shard_name not in assigned:
                    continue
                atom_id = item["atlas_atom_id"]
                tensor_key = item["tensor_key"]
                data_start = shards[shard_name]["header_bytes"]
                shard_size = shards[shard_name]["shard_size_bytes"]
                tensor_start, tensor_end = item["data_offsets"]
                tensor_bytes = item["stored_bytes"]
                if tensor_end == tensor_start:
                    continue
                if shard_name not in urls:
                    urls[shard_name] = hf_hub_url(model_id, shard_name, revision=revision)
                for chunk_index, relative_offset in enumerate(range(0, tensor_bytes, chunk_bytes)):
                    amount = min(chunk_bytes, tensor_bytes - relative_offset)
                    old = db.execute(
                        "SELECT * FROM chunks WHERE atom_id=? AND chunk_index=?",
                        (atom_id, chunk_index),
                    ).fetchone()
                    if old:
                        if (old["tensor_key"], old["source_shard"]) != (tensor_key, shard_name):
                            raise ValueError("resume DB atom provenance mismatch")
                        if _valid_existing_blob(output, old, relative_offset, amount):
                            stats["resumed_chunks"] += 1
                            stats["verified_bytes"] += amount
                            continue
                        with db:
                            db.execute("DELETE FROM chunks WHERE atom_id=? AND chunk_index=?",
                                       (atom_id, chunk_index))
                    absolute_start = data_start + tensor_start + relative_offset
                    absolute_end = absolute_start + amount - 1
                    payload = fetch(urls[shard_name], absolute_start, absolute_end, token, shard_size)
                    if not isinstance(payload, bytes) or len(payload) != amount:
                        raise RuntimeError("range reader returned the wrong payload length")
                    relative_path, digest = _persist_blob(output, atom_id, chunk_index, payload)
                    with db:
                        db.execute(
                            """INSERT INTO chunks(atom_id,tensor_key,source_shard,chunk_index,
                               relative_offset,source_start,nbytes,sha256,blob_relpath)
                               VALUES(?,?,?,?,?,?,?,?,?)""",
                            (atom_id, tensor_key, shard_name, chunk_index, relative_offset,
                             absolute_start, amount, digest, relative_path),
                        )
                    stats["new_chunks"] += 1
                    stats["new_bytes"] += amount
                    if max_new_chunks is not None and stats["new_chunks"] >= max_new_chunks:
                        paused = True
                        break
                if paused:
                    break
        rows = db.execute(
            "SELECT atom_id,tensor_key,source_shard,chunk_index,relative_offset,source_start,"
            "nbytes,sha256,blob_relpath FROM chunks ORDER BY source_shard,tensor_key,chunk_index"
        ).fetchall()
        manifest_path = output / f"worker-{worker_index:02d}.payload-chunks.jsonl"
        temporary = manifest_path.with_name(manifest_path.name + ".tmp")
        with temporary.open("w", encoding="utf-8") as out:
            for row in rows:
                out.write(_json(dict(row)) + "\n")
        os.replace(temporary, manifest_path)
        persisted_bytes = sum(row["nbytes"] for row in rows)
        summary = {
            "status": "PAUSED_RESUMABLE" if paused else "INGESTION_PASS_COMPLETE",
            "source_model": model_id,
            "source_revision": revision,
            "index_sha256": index_sha,
            "worker_index": worker_index,
            "worker_count": worker_count,
            "assigned_shards": sorted(assigned),
            "new_chunks_this_run": stats["new_chunks"],
            "payload_bytes_downloaded_this_run": stats["new_bytes"],
            "previous_chunks_verified": stats["resumed_chunks"],
            "previous_payload_bytes_verified": stats["verified_bytes"],
            "persisted_chunk_count": len(rows),
            "persisted_payload_bytes": persisted_bytes,
            "chunk_bytes": chunk_bytes,
            "chunk_manifest": manifest_path.name,
            "safety": {
                "full_shard_downloaded": False,
                "whole_tensor_loaded_in_ram": False,
                "source_dtype_decoded": False,
                "mxfp4_decoded": False,
                "neurocore_parameters_modified": False,
                "weight_transfer_performed": False,
                "training_started": False,
            },
        }
        report_path = output / f"worker-{worker_index:02d}.payload-summary.json"
        report_temp = report_path.with_name(report_path.name + ".tmp")
        report_temp.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(report_temp, report_path)
        return summary
    finally:
        db.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tensor-manifest", type=Path, required=True)
    parser.add_argument("--shard-manifest", type=Path, required=True)
    parser.add_argument("--state-db", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--revision", default=DEFAULT_REVISION)
    parser.add_argument("--chunk-mib", type=int, default=1)
    parser.add_argument("--worker-count", type=int, default=1)
    parser.add_argument("--worker-index", type=int, default=0)
    parser.add_argument("--max-new-chunks", type=int, default=1,
                        help="hard download budget for this run (default: exactly one chunk)")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.chunk_mib < 1 or args.chunk_mib * 1024 * 1024 > MAX_CHUNK_BYTES:
        raise ValueError("chunk-mib must be within the bounded chunk-size limit")
    report = ingest_remote_payload(
        args.tensor_manifest, args.shard_manifest, args.state_db, args.output_dir,
        model_id=args.model_id, revision=args.revision,
        chunk_bytes=args.chunk_mib * 1024 * 1024,
        worker_count=args.worker_count, worker_index=args.worker_index,
        max_new_chunks=args.max_new_chunks,
        token=os.environ.get("HF_TOKEN"),
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
