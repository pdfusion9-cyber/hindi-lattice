#!/usr/bin/env python3
"""Resumable bounded-memory Safetensors ingestion into a source tensor Atlas.

This records provenance and byte-chunk hashes. It does not decode MXFP4 or
transfer external parameters into NeuroCore.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

try:
    from open_model_weight_reader import (
        DTYPE_BYTES, _load_weight_index, _parse_safetensors_header, _shape_numel
    )
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from open_model_weight_reader import (
        DTYPE_BYTES, _load_weight_index, _parse_safetensors_header, _shape_numel
    )

DEFAULT_MODEL_ID = "moonshotai/Kimi-K3.1-Pro"
DEFAULT_REVISION = "c51ef0766d2cef8b78c972f97710245f9866c939"
REVISION_RE = re.compile(r"^[0-9a-f]{40}$")
LAYER_RE = re.compile(r"(?:^|\.)(?:layers|h|blocks)\.(\d+)(?:\.|$)", re.I)
EXPERT_RE = re.compile(r"(?:experts|local_experts)\.(\d+)(?:\.|$)|expert_(\d+)", re.I)


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temp, path)


def _atlas_group(name: str) -> tuple[str, int | None, int | None]:
    low = name.casefold()
    lm = LAYER_RE.search(name)
    em = EXPERT_RE.search(name)
    layer = int(lm.group(1)) if lm else None
    expert = int(next(v for v in em.groups() if v is not None)) if em else None
    if any(x in low for x in ("vision", "visual", "moonvit", "patch_embed")):
        kind = "vision"
    elif any(x in low for x in ("embed_tokens", "word_embeddings", "tok_embeddings", "wte")):
        kind = "token_embedding"
    elif "lm_head" in low or "output_layer" in low:
        kind = "output_head"
    elif any(x in low for x in ("router", "gate.weight")):
        kind = "router"
    elif expert is not None or "experts" in low:
        kind = "expert"
    elif any(x in low for x in ("attn", "attention", "q_proj", "k_proj", "v_proj", "o_proj", "kda", "dsa")):
        kind = "attention"
    elif any(x in low for x in ("norm", "layernorm", "rmsnorm")):
        kind = "normalization"
    elif any(x in low for x in ("mlp", "ffn", "down_proj", "up_proj")):
        kind = "feed_forward"
    else:
        kind = "other"
    group = f"layer-{layer:03d}/{kind}" if layer is not None else f"shared/{kind}"
    if expert is not None:
        group += f"/expert-{expert:04d}"
    return group, layer, expert


def _connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=60)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA synchronous=FULL")
    db.execute("PRAGMA foreign_keys=ON")
    db.executescript("""
      CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY,value TEXT NOT NULL);
      CREATE TABLE IF NOT EXISTS shards(
        name TEXT PRIMARY KEY,size INTEGER NOT NULL,mtime_ns INTEGER NOT NULL,inode INTEGER NOT NULL,
        header_sha TEXT NOT NULL,tensor_count INTEGER NOT NULL,status TEXT NOT NULL);
      CREATE TABLE IF NOT EXISTS tensors(
        name TEXT PRIMARY KEY,shard TEXT NOT NULL REFERENCES shards(name),shape_json TEXT NOT NULL,
        dtype TEXT NOT NULL,start INTEGER NOT NULL,end INTEGER NOT NULL,nbytes INTEGER NOT NULL,
        atom_id TEXT NOT NULL,atlas_group TEXT NOT NULL,layer INTEGER,expert INTEGER,
        total_chunks INTEGER NOT NULL,status TEXT NOT NULL,chunk_manifest_sha TEXT);
      CREATE TABLE IF NOT EXISTS chunks(
        tensor_name TEXT NOT NULL REFERENCES tensors(name),chunk_index INTEGER NOT NULL,
        relative_offset INTEGER NOT NULL,nbytes INTEGER NOT NULL,sha256 TEXT NOT NULL,
        PRIMARY KEY(tensor_name,chunk_index));
      CREATE INDEX IF NOT EXISTS tensors_by_shard ON tensors(shard);
    """)
    return db


def _check_identity(db: sqlite3.Connection, model_id: str, revision: str,
                    index_sha: str, chunk_bytes: int, worker_count: int) -> None:
    want = {
        "schema": "1", "model_id": model_id, "revision": revision,
        "index_sha": index_sha, "chunk_bytes": str(chunk_bytes),
        "worker_count": str(worker_count),
    }
    got = {r["key"]: r["value"] for r in db.execute("SELECT key,value FROM meta")}
    if got and any(got.get(k) != v for k, v in want.items()):
        raise ValueError("resume DB identity mismatch: model/revision/index/chunk/worker plan changed")
    with db:
        db.executemany("INSERT OR REPLACE INTO meta(key,value) VALUES(?,?)", list(want.items()))


def _safe_path(root: Path, filename: str) -> Path:
    if Path(filename).name != filename or not filename.endswith(".safetensors"):
        raise ValueError(f"unsafe shard path: {filename!r}")
    root = root.resolve()
    path = (root / filename).resolve()
    if path.parent != root or not path.is_file():
        raise ValueError(f"missing or unsafe shard: {filename}")
    return path


def _parse_shard(path: Path, model_id: str, revision: str, expected: set[str],
                 chunk_bytes: int, db: sqlite3.Connection) -> tuple[dict[str, Any], int, list[dict[str, Any]]]:
    with path.open("rb") as stream:
        header, data_start, data_size = _parse_safetensors_header(stream, path)
        stream.seek(0)
        header_sha = _sha(stream.read(data_start))
    rows = [(name, value) for name, value in header.items() if name != "__metadata__"]
    observed = {name for name, _ in rows}
    if observed != expected:
        raise ValueError(f"{path.name}: index/header mismatch; missing={sorted(expected-observed)[:8]}, extra={sorted(observed-expected)[:8]}")
    stat = path.stat()
    descriptors = []
    ranges = []
    for name, meta in rows:
        if not isinstance(meta, dict):
            raise ValueError(f"{name}: invalid tensor metadata")
        dtype, shape, offsets = meta.get("dtype"), meta.get("shape"), meta.get("data_offsets")
        if dtype not in DTYPE_BYTES:
            raise ValueError(f"{name}: unsupported Safetensors dtype {dtype!r}")
        numel = _shape_numel(shape, name)
        if not isinstance(offsets, list) or len(offsets) != 2:
            raise ValueError(f"{name}: invalid data_offsets")
        start, end = offsets
        if any(isinstance(v, bool) or not isinstance(v, int) for v in offsets):
            raise ValueError(f"{name}: invalid non-integer offsets")
        nbytes = end - start
        if start < 0 or end < start or end > data_size or nbytes != numel * DTYPE_BYTES[dtype]:
            raise ValueError(f"{name}: shape/dtype/offset length mismatch")
        if nbytes:
            ranges.append((start, end, name))
        group, layer, expert = _atlas_group(name)
        atom = "atom:" + _sha(f"{model_id}@{revision}:{name}".encode())[:24]
        descriptors.append({
            "name": name, "shape": shape, "dtype": dtype, "start": start, "end": end,
            "nbytes": nbytes, "chunks": math.ceil(nbytes/chunk_bytes) if nbytes else 0,
            "atom_id": atom, "atlas_group": group, "layer": layer, "expert": expert,
        })
    ranges.sort()
    for a, b in zip(ranges, ranges[1:]):
        if b[0] < a[1]:
            raise ValueError(f"{path.name}: overlapping tensors {a[2]} and {b[2]}")
    identity = (stat.st_size, stat.st_mtime_ns, getattr(stat, "st_ino", 0), header_sha, len(descriptors))
    old = db.execute("SELECT * FROM shards WHERE name=?", (path.name,)).fetchone()
    if old:
        prior = (old["size"], old["mtime_ns"], old["inode"], old["header_sha"], old["tensor_count"])
        if prior != identity:
            raise ValueError(f"{path.name}: file identity changed since pause; refusing resume")
    else:
        with db:
            db.execute("INSERT INTO shards VALUES(?,?,?,?,?,?,?)",
                       (path.name, *identity, "IN_PROGRESS"))
    with db:
        for item in descriptors:
            prior = db.execute("SELECT * FROM tensors WHERE name=?", (item["name"],)).fetchone()
            expected_row = (
                path.name, _json(item["shape"]), item["dtype"], item["start"], item["end"],
                item["nbytes"], item["atom_id"], item["atlas_group"], item["layer"],
                item["expert"], item["chunks"],
            )
            if prior:
                actual = (
                    prior["shard"], prior["shape_json"], prior["dtype"], prior["start"],
                    prior["end"], prior["nbytes"], prior["atom_id"], prior["atlas_group"],
                    prior["layer"], prior["expert"], prior["total_chunks"],
                )
                if actual != expected_row:
                    raise ValueError(f"{item['name']}: tensor metadata changed since pause")
            else:
                db.execute("""INSERT INTO tensors(name,shard,shape_json,dtype,start,end,nbytes,
                  atom_id,atlas_group,layer,expert,total_chunks,status)
                  VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                  (item["name"], path.name, expected_row[1], item["dtype"], item["start"],
                   item["end"], item["nbytes"], item["atom_id"], item["atlas_group"],
                   item["layer"], item["expert"], item["chunks"],
                   "COMPLETE" if item["chunks"] == 0 else "IN_PROGRESS"))
    return header, data_start, descriptors


def _scan_tensor(db: sqlite3.Connection, path: Path, data_start: int, item: dict[str, Any],
                 chunk_bytes: int, max_new_chunks: int | None, stats: dict[str, int]) -> bool:
    if item["chunks"] == 0:
        return True
    with path.open("rb") as stream:
        for idx in range(item["chunks"]):
            offset = idx * chunk_bytes
            amount = min(chunk_bytes, item["nbytes"] - offset)
            old = db.execute("SELECT relative_offset,nbytes FROM chunks WHERE tensor_name=? AND chunk_index=?",
                             (item["name"], idx)).fetchone()
            if old:
                if old["relative_offset"] != offset or old["nbytes"] != amount:
                    raise ValueError(f"{item['name']}: saved chunk geometry mismatch")
                stats["resumed_chunks"] += 1
                continue
            stream.seek(data_start + item["start"] + offset)
            block = stream.read(amount)
            if len(block) != amount:
                raise ValueError(f"{path.name}:{item['name']}: truncated payload")
            with db:
                db.execute("INSERT INTO chunks VALUES(?,?,?,?,?)",
                           (item["name"], idx, offset, amount, _sha(block)))
                count = db.execute("SELECT COUNT(*) FROM chunks WHERE tensor_name=?",
                                   (item["name"],)).fetchone()[0]
                db.execute("UPDATE tensors SET status=? WHERE name=?",
                           ("COMPLETE" if count == item["chunks"] else "IN_PROGRESS", item["name"]))
            stats["new_chunks"] += 1
            stats["new_bytes"] += amount
            if max_new_chunks is not None and stats["new_chunks"] >= max_new_chunks:
                return False
    chunk_rows = db.execute(
        "SELECT chunk_index,relative_offset,nbytes,sha256 FROM chunks WHERE tensor_name=? ORDER BY chunk_index",
        (item["name"],)).fetchall()
    manifest = [[r["chunk_index"], r["relative_offset"], r["nbytes"], r["sha256"]] for r in chunk_rows]
    if len(manifest) != item["chunks"]:
        return False
    with db:
        db.execute("UPDATE tensors SET status='COMPLETE',chunk_manifest_sha=? WHERE name=?",
                   (_sha(_json(manifest).encode()), item["name"]))
    return True


def _export(db: sqlite3.Connection, output: Path, model_id: str, revision: str,
            worker_index: int, worker_count: int, assigned: list[str],
            expected_shards: int, chunk_bytes: int, stats: dict[str, int],
            paused: bool) -> dict[str, Any]:
    output.mkdir(parents=True, exist_ok=True)
    atlas = output / f"worker-{worker_index:02d}.atlas.jsonl"
    temp = atlas.with_name(atlas.name + ".tmp")
    count = complete = chunks = total_bytes = 0
    with temp.open("w", encoding="utf-8") as stream:
        for row in db.execute("SELECT * FROM tensors ORDER BY shard,start,name"):
            chunk_rows = db.execute(
                "SELECT chunk_index,relative_offset,nbytes,sha256 FROM chunks WHERE tensor_name=? ORDER BY chunk_index",
                (row["name"],)).fetchall()
            chunk_list = [{"index": x["chunk_index"], "offset": x["relative_offset"],
                           "bytes": x["nbytes"], "sha256": x["sha256"]} for x in chunk_rows]
            count += 1
            complete += int(row["status"] == "COMPLETE")
            chunks += len(chunk_list)
            total_bytes += row["nbytes"]
            stream.write(_json({
                "source_model_id": model_id, "source_revision": revision,
                "tensor": row["name"], "shape": json.loads(row["shape_json"]),
                "stored_dtype": row["dtype"], "stored_bytes": row["nbytes"],
                "source_shard": row["shard"], "data_offsets": [row["start"], row["end"]],
                "layer_index": row["layer"], "expert_index": row["expert"],
                "atlas_atom_id": row["atom_id"], "atlas_group": row["atlas_group"],
                "status": row["status"], "chunk_manifest_sha256": row["chunk_manifest_sha"],
                "chunks": chunk_list,
                "encoding_note": ("U8 bytes retained opaquely; MXFP4 decoding is not attempted."
                                  if row["dtype"] == "U8" else "source dtype retained; no numeric conversion"),
            }) + "\n")
    os.replace(temp, atlas)
    shard_rows = db.execute("SELECT * FROM shards").fetchall()
    complete_shards = 0
    for shard in shard_rows:
        done = db.execute("SELECT COUNT(*) FROM tensors WHERE shard=? AND status='COMPLETE'",
                          (shard["name"],)).fetchone()[0]
        is_done = done == shard["tensor_count"]
        complete_shards += int(is_done)
        with db:
            db.execute("UPDATE shards SET status=? WHERE name=?",
                       ("COMPLETE" if is_done else "IN_PROGRESS", shard["name"]))
    summary = {
        "source_model_id": model_id, "source_revision": revision,
        "worker_index": worker_index, "worker_count": worker_count,
        "assigned_shards": assigned, "expected_model_shards": expected_shards,
        "indexed_shards": len(shard_rows), "complete_shards": complete_shards,
        "tensor_count": count, "complete_tensors": complete, "chunk_count": chunks,
        "indexed_payload_bytes": total_bytes, "chunk_bytes": chunk_bytes,
        "chunks_new_this_run": stats["new_chunks"], "chunks_resumed_from_db": stats["resumed_chunks"],
        "bytes_new_this_run": stats["new_bytes"], "atlas_jsonl": atlas.name,
        "status": "PAUSED_RESUMABLE" if paused else (
            "ALL_ASSIGNED_SHARDS_COMPLETE" if complete_shards == len(assigned) else "PARTIAL_RESUMABLE_INGEST"),
        "safety": {
            "source_files_modified": False, "whole_tensors_loaded_in_ram": False,
            "cross_model_weights_copied": False, "neurocore_parameters_modified": False,
            "training_started": False, "U8_payload_decoded": False,
        },
    }
    _atomic_json(output / f"worker-{worker_index:02d}.summary.json", summary)
    return summary


def ingest_checkpoint(model_dir: Path, state_db: Path, output_dir: Path, *,
                      model_id: str = DEFAULT_MODEL_ID, revision: str = DEFAULT_REVISION,
                      chunk_bytes: int = 16*1024*1024, worker_count: int = 1,
                      worker_index: int = 0, max_new_chunks: int | None = None) -> dict[str, Any]:
    if not REVISION_RE.fullmatch(revision):
        raise ValueError("--revision must be an immutable 40-character commit SHA")
    if chunk_bytes < 1 or chunk_bytes > 1024*1024*1024:
        raise ValueError("chunk_bytes must be in [1, 1 GiB]")
    if worker_count < 1 or not 0 <= worker_index < worker_count:
        raise ValueError("worker_index must be in [0, worker_count)")
    if max_new_chunks is not None and max_new_chunks < 1:
        raise ValueError("max_new_chunks must be positive")
    root = Path(model_dir).expanduser().resolve()
    index_files = sorted(root.glob("*.safetensors.index.json"))
    if len(index_files) != 1:
        raise ValueError("model directory must contain exactly one *.safetensors.index.json")
    index_path = index_files[0]
    index = json.loads(index_path.read_text(encoding="utf-8"))
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError("index has no non-empty weight_map")
    available = [p.name for p in root.glob("*.safetensors")]
    shard_map, shard_names = _load_weight_index(root, available)
    index_sha = _sha(index_path.read_bytes())
    db = _connect(Path(state_db))
    try:
        _check_identity(db, model_id, revision, index_sha, chunk_bytes, worker_count)
        assigned = [name for i, name in enumerate(shard_names) if i % worker_count == worker_index]
        stats = {"new_chunks": 0, "resumed_chunks": 0, "new_bytes": 0}
        paused = False
        for shard_name in assigned:
            path = _safe_path(root, shard_name)
            header, data_start, descriptors = _parse_shard(
                path, model_id, revision, set(shard_map[shard_name]), chunk_bytes, db)
            for item in descriptors:
                if not _scan_tensor(db, path, data_start, item, chunk_bytes, max_new_chunks, stats):
                    paused = True
                    break
            if paused:
                break
            with db:
                db.execute("UPDATE shards SET status='COMPLETE' WHERE name=?", (shard_name,))
        return _export(db, Path(output_dir), model_id, revision, worker_index,
                       worker_count, assigned, len(shard_names), chunk_bytes, stats, paused)
    finally:
        db.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--state-db", type=Path, default=Path("artifacts/kimi-atlas/worker.sqlite3"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/kimi-atlas"))
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--revision", default=DEFAULT_REVISION)
    parser.add_argument("--chunk-mib", type=int, default=16)
    parser.add_argument("--worker-count", type=int, default=1)
    parser.add_argument("--worker-index", type=int, default=0)
    parser.add_argument("--max-new-chunks", type=int, default=None)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.chunk_mib < 1 or args.chunk_mib > 1024:
        raise ValueError("--chunk-mib must be between 1 and 1024")
    report = ingest_checkpoint(
        args.model_dir, args.state_db, args.output_dir, model_id=args.model_id,
        revision=args.revision, chunk_bytes=args.chunk_mib*1024*1024,
        worker_count=args.worker_count, worker_index=args.worker_index,
        max_new_chunks=args.max_new_chunks,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
