"""Tests for the verified merge of bounded Kimi worker payload artifacts."""
from __future__ import annotations

import hashlib
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from kimi_payload_probe_merge import merge_worker_payloads
from kimi_remote_tensor_payload_ingest import DEFAULT_REVISION


class KimiPayloadProbeMergeTests(unittest.TestCase):
    def make_worker(self, root: Path, worker: int, shard: str, *, payload=b"abcd"):
        folder = root / f"neurocore-kimi-payload-worker-{worker}"
        folder.mkdir(parents=True)
        atom = f"{worker + 1:032x}"
        rel = f"blobs/{atom}/00000000.bin"
        blob = folder / rel
        blob.parent.mkdir(parents=True)
        blob.write_bytes(payload)
        digest = hashlib.sha256(payload).hexdigest()
        row = {
            "atom_id": atom, "tensor_key": f"layer.{worker}.weight", "source_shard": shard,
            "chunk_index": 0, "relative_offset": 0, "source_start": 108,
            "nbytes": len(payload), "sha256": digest, "blob_relpath": rel,
        }
        summary = {
            "status": "PAUSED_RESUMABLE", "source_model": "moonshotai/Kimi-K3.1-Pro",
            "source_revision": DEFAULT_REVISION, "index_sha256": "b" * 64,
            "worker_index": worker, "worker_count": 2, "chunk_bytes": 16,
            "new_chunks_this_run": 1, "payload_bytes_downloaded_this_run": len(payload),
            "persisted_chunk_count": 1, "persisted_payload_bytes": len(payload),
            "safety": {"full_shard_downloaded": False, "neurocore_parameters_modified": False,
                       "weight_transfer_performed": False, "training_started": False},
        }
        (folder / f"worker-{worker:02d}.payload-summary.json").write_text(
            json.dumps(summary), encoding="utf-8"
        )
        (folder / f"worker-{worker:02d}.payload-chunks.jsonl").write_text(
            json.dumps(row) + "\n", encoding="utf-8"
        )
        db = sqlite3.connect(folder / "state.sqlite3")
        db.executescript("""
            CREATE TABLE meta(key TEXT PRIMARY KEY,value TEXT NOT NULL);
            CREATE TABLE chunks(
                atom_id TEXT NOT NULL,tensor_key TEXT NOT NULL,source_shard TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,relative_offset INTEGER NOT NULL,
                source_start INTEGER NOT NULL,nbytes INTEGER NOT NULL,sha256 TEXT NOT NULL,
                blob_relpath TEXT NOT NULL,PRIMARY KEY(atom_id,chunk_index));
        """)
        meta = {
            "schema": "1", "model_id": "moonshotai/Kimi-K3.1-Pro",
            "revision": DEFAULT_REVISION, "index_sha256": "b" * 64,
            "worker_count": "2", "worker_index": str(worker), "chunk_bytes": "16",
        }
        db.executemany("INSERT INTO meta VALUES(?,?)", list(meta.items()))
        db.execute("INSERT INTO chunks VALUES(?,?,?,?,?,?,?,?,?)", (
            atom, row["tensor_key"], shard, 0, 0, 108, len(payload), digest, rel,
        ))
        db.commit()
        db.close()
        return folder

    def make_shards(self, path):
        path.write_text(json.dumps([
            {"source_shard": "shard-a.safetensors", "shard_size_bytes": 512, "header_bytes": 100},
            {"source_shard": "shard-b.safetensors", "shard_size_bytes": 512, "header_bytes": 100},
        ]), encoding="utf-8")

    def test_merges_two_worker_payloads_and_rechecks_hashes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            workers = root / "workers"
            workers.mkdir()
            self.make_worker(workers, 0, "shard-a.safetensors", payload=b"abcd")
            self.make_worker(workers, 1, "shard-b.safetensors", payload=b"efgh")
            shards = root / "shards.json"
            self.make_shards(shards)
            summary = merge_worker_payloads(
                workers, shards, root / "merged", worker_count=2
            )
            self.assertEqual(summary["status"], "VERIFIED_BOUNDED_PAYLOAD_PROBE")
            self.assertEqual(summary["verified_chunk_count"], 2)
            self.assertEqual(summary["verified_payload_bytes"], 8)
            self.assertTrue(summary["all_sqlite_states_verified"])
            self.assertEqual(summary["merged_sqlite_worker_rows"], 2)
            self.assertEqual(summary["merged_sqlite_chunk_rows"], 2)
            merged_db = sqlite3.connect(root / "merged" / "merged-payload-state.sqlite3")
            self.assertEqual(merged_db.execute("SELECT COUNT(*) FROM workers").fetchone()[0], 2)
            self.assertEqual(merged_db.execute("SELECT COUNT(*) FROM chunks").fetchone()[0], 2)
            merged_db.close()
            self.assertFalse((root / "merged" / "workers" / "worker-00" / "state.sqlite3-wal").exists())
            merged_rows = [
                json.loads(line) for line in
                (root / "merged" / "neurocore-kimi-payload-chunks.jsonl").read_text().splitlines()
            ]
            self.assertEqual([row["worker_index"] for row in merged_rows], [0, 1])
            for row in merged_rows:
                blob = root / "merged" / row["blob_relpath"]
                self.assertEqual(hashlib.sha256(blob.read_bytes()).hexdigest(), row["sha256"])

    def test_rejects_missing_worker(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            workers = root / "workers"
            workers.mkdir()
            self.make_worker(workers, 0, "shard-a.safetensors")
            shards = root / "shards.json"
            self.make_shards(shards)
            with self.assertRaisesRegex(ValueError, "worker set is incomplete"):
                merge_worker_payloads(workers, shards, root / "merged", worker_count=2)

    def test_rejects_tampered_blob(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            workers = root / "workers"
            workers.mkdir()
            folder = self.make_worker(workers, 0, "shard-a.safetensors")
            self.make_worker(workers, 1, "shard-b.safetensors")
            (folder / "blobs" / f"{1:032x}" / "00000000.bin").write_bytes(b"bad!")
            shards = root / "shards.json"
            self.make_shards(shards)
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                merge_worker_payloads(workers, shards, root / "merged", worker_count=2)


if __name__ == "__main__":
    unittest.main()
