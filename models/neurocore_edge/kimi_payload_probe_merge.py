#!/usr/bin/env python3
"""Verify and merge per-worker bounded Kimi payload probe artifacts.

This merges already-downloaded, SHA-256 verified chunks. It does not fetch,
decode, transfer, or train model weights.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sqlite3
from collections import defaultdict
from pathlib import Path
from typing import Any

DEFAULT_MODEL_ID = "moonshotai/Kimi-K3.1-Pro"
DEFAULT_REVISION = "c51ef0766d2cef8b78c972f97710245f9866c939"


def _sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _safe_child(root: Path, relative: str) -> Path:
    candidate = Path(relative)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise ValueError("unsafe relative path in worker artifact")
    base = root.resolve()
    resolved = (base / candidate).resolve()
    if resolved == base or base not in resolved.parents:
        raise ValueError("worker artifact path escaped its directory")
    return resolved


def _load_shards(path: Path) -> dict[str, dict[str, int]]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        raise ValueError("shard manifest must be a non-empty JSON array")
    result: dict[str, dict[str, int]] = {}
    for item in rows:
        name = item.get("source_shard")
        if not isinstance(name, str) or Path(name).name != name:
            raise ValueError("invalid source shard name")
        size, header = item.get("shard_size_bytes"), item.get("header_bytes")
        if any(isinstance(v, bool) or not isinstance(v, int) for v in (size, header)):
            raise ValueError(f"{name}: invalid shard geometry")
        if size <= 0 or header < 8 or header >= size or name in result:
            raise ValueError(f"{name}: invalid or duplicate shard geometry")
        result[name] = {"shard_size_bytes": size, "header_bytes": header}
    return result


def _read_worker(worker_dir: Path, worker_count: int, shards: dict[str, dict[str, int]],
                 model_id: str, revision: str, index_sha256: str) -> tuple[dict[str, Any], bytes]:
    summaries = list(worker_dir.glob("worker-*.payload-summary.json"))
    manifests = list(worker_dir.glob("worker-*.payload-chunks.jsonl"))
    if len(summaries) != 1 or len(manifests) != 1:
        raise ValueError(f"{worker_dir.name}: expected exactly one summary and one chunk manifest")
    summary = json.loads(summaries[0].read_text(encoding="utf-8"))
    try:
        worker_index = int(summary["worker_index"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{worker_dir.name}: invalid worker index") from exc

    expected = {
        "source_model": model_id,
        "source_revision": revision,
        "index_sha256": index_sha256,
        "worker_count": worker_count,
        "status": "PAUSED_RESUMABLE",
        "new_chunks_this_run": 1,
        "persisted_chunk_count": 1,
    }
    for key, value in expected.items():
        if summary.get(key) != value:
            raise ValueError(f"worker {worker_index}: {key} mismatch ({summary.get(key)!r})")
    if not 0 <= worker_index < worker_count:
        raise ValueError(f"worker {worker_index}: index outside configured worker range")
    if summary.get("safety", {}).get("full_shard_downloaded") is not False:
        raise ValueError(f"worker {worker_index}: full-shard safety flag is not false")
    if summary.get("safety", {}).get("neurocore_parameters_modified") is not False:
        raise ValueError(f"worker {worker_index}: NeuroCore parameters must remain unchanged")
    if summary.get("safety", {}).get("weight_transfer_performed") is not False:
        raise ValueError(f"worker {worker_index}: weight transfer flag must remain false")
    if summary.get("safety", {}).get("training_started") is not False:
        raise ValueError(f"worker {worker_index}: training flag must remain false")

    rows = [json.loads(line) for line in manifests[0].read_text(encoding="utf-8").splitlines()
            if line.strip()]
    if len(rows) != 1:
        raise ValueError(f"worker {worker_index}: expected exactly one persisted chunk row")
    row = rows[0]
    if row.get("chunk_index") != 0 or row.get("relative_offset") != 0:
        raise ValueError(f"worker {worker_index}: probe must be the first chunk of its tensor")
    if row.get("source_shard") not in shards:
        raise ValueError(f"worker {worker_index}: source shard is absent from pinned manifest")
    shard = shards[row["source_shard"]]
    start, size = row.get("source_start"), row.get("nbytes")
    if any(isinstance(v, bool) or not isinstance(v, int) for v in (start, size)):
        raise ValueError(f"worker {worker_index}: invalid source byte range")
    if size <= 0 or size > summary.get("chunk_bytes", 0):
        raise ValueError(f"worker {worker_index}: chunk exceeds configured byte budget")
    if start < shard["header_bytes"] or start + size > shard["shard_size_bytes"]:
        raise ValueError(f"worker {worker_index}: chunk lies outside source shard")

    blob_path = _safe_child(worker_dir, row["blob_relpath"])
    if not blob_path.is_file() or blob_path.stat().st_size != size:
        raise ValueError(f"worker {worker_index}: payload blob missing or wrong size")
    digest = _sha_file(blob_path)
    if digest != row.get("sha256"):
        raise ValueError(f"worker {worker_index}: payload SHA-256 mismatch")
    if summary.get("payload_bytes_downloaded_this_run") != size:
        raise ValueError(f"worker {worker_index}: downloaded byte count mismatch")
    if summary.get("persisted_payload_bytes") != size:
        raise ValueError(f"worker {worker_index}: persisted byte count mismatch")

    db_path = worker_dir / "state.sqlite3"
    if not db_path.is_file():
        raise ValueError(f"worker {worker_index}: SQLite resume state is missing")
    with sqlite3.connect(db_path) as db:
        db.row_factory = sqlite3.Row
        meta = {r["key"]: r["value"] for r in db.execute("SELECT key,value FROM meta")}
        for key, value in {
            "schema": "1",
            "model_id": model_id,
            "revision": revision,
            "index_sha256": index_sha256,
            "worker_count": str(worker_count),
            "worker_index": str(worker_index),
            "chunk_bytes": str(summary["chunk_bytes"]),
        }.items():
            if meta.get(key) != value:
                raise ValueError(f"worker {worker_index}: SQLite {key} mismatch")
        db_rows = db.execute(
            "SELECT atom_id,tensor_key,source_shard,chunk_index,relative_offset,source_start,"
            "nbytes,sha256,blob_relpath FROM chunks"
        ).fetchall()
        if len(db_rows) != 1:
            raise ValueError(f"worker {worker_index}: SQLite must contain exactly one chunk")
        db_row = dict(db_rows[0])
        for key in ("atom_id", "tensor_key", "source_shard", "chunk_index", "relative_offset",
                    "source_start", "nbytes", "sha256", "blob_relpath"):
            if db_row.get(key) != row.get(key):
                raise ValueError(f"worker {worker_index}: SQLite chunk {key} mismatch")

    row = dict(row)
    row["worker_index"] = worker_index
    row["blob_relpath"] = f"blobs/{row['atom_id']}/{row['chunk_index']:08d}.bin"
    return {"worker_index": worker_index, "summary": summary, "row": row,
            "db_meta": meta, "summary_path": summaries[0], "manifest_path": manifests[0],
            "blob_path": blob_path, "worker_dir": worker_dir}, blob_path.read_bytes()


def merge_worker_payloads(workers_dir: Path, shard_manifest: Path, output_dir: Path,
                          *, worker_count: int = 20, model_id: str = DEFAULT_MODEL_ID,
                          revision: str = DEFAULT_REVISION) -> dict[str, Any]:
    if worker_count < 1:
        raise ValueError("worker_count must be positive")
    shards = _load_shards(shard_manifest)
    index_hashes: set[str] = set()
    worker_dirs = sorted(p for p in workers_dir.iterdir() if p.is_dir())
    entries = []
    for worker_dir in worker_dirs:
        summaries = list(worker_dir.glob("worker-*.payload-summary.json"))
        if len(summaries) != 1:
            continue
        item = json.loads(summaries[0].read_text(encoding="utf-8"))
        if item.get("source_model") != model_id or item.get("source_revision") != revision:
            raise ValueError(f"{worker_dir.name}: source model/revision mismatch")
        index_hashes.add(item.get("index_sha256"))
    if len(index_hashes) != 1:
        raise ValueError("worker artifacts are empty or mix source index hashes")
    index_sha = next(iter(index_hashes))
    if not isinstance(index_sha, str) or len(index_sha) != 64:
        raise ValueError("invalid source index SHA-256")

    for worker_dir in worker_dirs:
        summaries = list(worker_dir.glob("worker-*.payload-summary.json"))
        if not summaries:
            continue
        entries.append(_read_worker(worker_dir, worker_count, shards, model_id, revision, index_sha))
    by_index = {item[0]["worker_index"]: item for item in entries}
    if len(by_index) != len(entries) or set(by_index) != set(range(worker_count)):
        raise ValueError("worker set is incomplete or contains duplicate worker indexes")

    atom_ids: set[str] = set()
    tensor_keys: set[str] = set()
    source_shards: set[str] = set()
    ranges: dict[str, list[tuple[int, int]]] = defaultdict(list)
    total_bytes = 0
    output = output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    merged_rows = []
    merged_state_path = output / "merged-payload-state.sqlite3"
    merged_db = sqlite3.connect(merged_state_path)
    merged_db.execute("PRAGMA journal_mode=DELETE")
    merged_db.execute("PRAGMA synchronous=FULL")
    merged_db.executescript("""
        CREATE TABLE IF NOT EXISTS workers(
            worker_index INTEGER PRIMARY KEY,
            model_id TEXT NOT NULL,
            revision TEXT NOT NULL,
            index_sha256 TEXT NOT NULL,
            worker_count INTEGER NOT NULL,
            chunk_bytes INTEGER NOT NULL,
            verified_chunk_count INTEGER NOT NULL,
            verified_payload_bytes INTEGER NOT NULL
        );
        CREATE TABLE IF NOT EXISTS chunks(
            worker_index INTEGER NOT NULL,
            atom_id TEXT NOT NULL,
            tensor_key TEXT NOT NULL,
            source_shard TEXT NOT NULL,
            chunk_index INTEGER NOT NULL,
            relative_offset INTEGER NOT NULL,
            source_start INTEGER NOT NULL,
            nbytes INTEGER NOT NULL,
            sha256 TEXT NOT NULL,
            blob_relpath TEXT NOT NULL,
            PRIMARY KEY(worker_index, atom_id, chunk_index),
            FOREIGN KEY(worker_index) REFERENCES workers(worker_index)
        );
    """)
    try:
        for worker_index in range(worker_count):
            info, payload = by_index[worker_index]
            row = info["row"]
            atom = row["atom_id"]
            if atom in atom_ids:
                raise ValueError(f"duplicate Atlas atom ID: {atom}")
            if row["tensor_key"] in tensor_keys:
                raise ValueError(f"duplicate tensor key in bounded probe: {row['tensor_key']}")
            if row["source_shard"] in source_shards:
                raise ValueError(f"multiple workers unexpectedly probed the same source shard: {row['source_shard']}")
            atom_ids.add(atom)
            tensor_keys.add(row["tensor_key"])
            source_shards.add(row["source_shard"])
            ranges[row["source_shard"]].append((row["source_start"], row["source_start"] + row["nbytes"]))
            blob_destination = _safe_child(output, row["blob_relpath"])
            blob_destination.parent.mkdir(parents=True, exist_ok=True)
            blob_destination.write_bytes(payload)
            if _sha_file(blob_destination) != row["sha256"]:
                raise ValueError(f"merged blob SHA-256 mismatch for worker {worker_index}")
            worker_copy = output / "workers" / f"worker-{worker_index:02d}"
            worker_copy.mkdir(parents=True, exist_ok=True)
            # Copy only stable JSON metadata. SQLite WAL/SHM sidecars are transient:
            # the verified state is consolidated below instead of copying live files.
            for source in (info["summary_path"], info["manifest_path"]):
                shutil.copy2(source, worker_copy / source.name)

            meta = info["db_meta"]
            merged_db.execute(
                """INSERT INTO workers(worker_index,model_id,revision,index_sha256,
                   worker_count,chunk_bytes,verified_chunk_count,verified_payload_bytes)
                   VALUES(?,?,?,?,?,?,?,?)""",
                (worker_index, meta["model_id"], meta["revision"], meta["index_sha256"],
                 int(meta["worker_count"]), int(meta["chunk_bytes"]), 1, row["nbytes"]),
            )
            merged_db.execute(
                """INSERT INTO chunks(worker_index,atom_id,tensor_key,source_shard,
                   chunk_index,relative_offset,source_start,nbytes,sha256,blob_relpath)
                   VALUES(?,?,?,?,?,?,?,?,?,?)""",
                (worker_index, row["atom_id"], row["tensor_key"], row["source_shard"],
                 row["chunk_index"], row["relative_offset"], row["source_start"],
                 row["nbytes"], row["sha256"], row["blob_relpath"]),
            )
            merged_rows.append(row)
            total_bytes += row["nbytes"]
        merged_db.commit()
    except Exception:
        merged_db.rollback()
        raise
    finally:
        merged_db.close()

    for shard_name, intervals in ranges.items():
        intervals.sort()
        for previous, current in zip(intervals, intervals[1:]):
            if current[0] < previous[1]:
                raise ValueError(f"overlapping payload chunks in {shard_name}")

    manifest_path = output / "neurocore-kimi-payload-chunks.jsonl"
    with manifest_path.open("w", encoding="utf-8") as stream:
        for row in merged_rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    summary = {
        "status": "VERIFIED_BOUNDED_PAYLOAD_PROBE",
        "source_model": model_id,
        "source_revision": revision,
        "index_sha256": index_sha,
        "worker_count": worker_count,
        "workers_verified": worker_count,
        "distinct_tensor_count": len(tensor_keys),
        "distinct_source_shard_count": len(source_shards),
        "distinct_atom_id_count": len(atom_ids),
        "verified_chunk_count": len(merged_rows),
        "verified_payload_bytes": total_bytes,
        "verified_payload_mib": total_bytes / (1024 * 1024),
        "all_chunk_sha256_verified": True,
        "all_sqlite_states_verified": True,
        "merged_sqlite_state": "merged-payload-state.sqlite3",
        "merged_sqlite_worker_rows": worker_count,
        "merged_sqlite_chunk_rows": len(merged_rows),
        "all_worker_indexes_unique": True,
        "all_source_shards_unique": True,
        "safety": {
            "full_checkpoint_downloaded": False,
            "full_shard_downloaded": False,
            "source_dtype_decoded": False,
            "mxfp4_decoded": False,
            "neurocore_parameters_modified": False,
            "weight_transfer_performed": False,
            "training_started": False,
        },
    }
    (output / "neurocore-kimi-payload-probe-summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers-dir", type=Path, required=True)
    parser.add_argument("--shard-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--worker-count", type=int, default=20)
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--revision", default=DEFAULT_REVISION)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    summary = merge_worker_payloads(
        args.workers_dir, args.shard_manifest, args.output_dir,
        worker_count=args.worker_count, model_id=args.model_id, revision=args.revision,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
