"""Tests for resumable Kimi chunk ingestion and tensor Atlas export."""
from __future__ import annotations
import json, struct, tempfile, unittest
from pathlib import Path
from kimi_shard_atlas_ingest import DEFAULT_REVISION, ingest_checkpoint

def write_safetensors(path, tensors):
    header, payload, cursor = {}, bytearray(), 0
    for name, (dtype, shape, raw) in tensors.items():
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [cursor, cursor + len(raw)]}
        payload.extend(raw); cursor += len(raw)
    encoded = json.dumps(header, separators=(",", ":")).encode()
    encoded += b" " * ((8 - len(encoded) % 8) % 8)
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + payload)

class KimiShardAtlasIngestTests(unittest.TestCase):
    def make_checkpoint(self, root):
        write_safetensors(root / "model-00001-of-00002.safetensors", {
            "model.layers.0.self_attn.q_proj.weight": ("BF16", [2, 2], b"abcdefgh"),
            "model.layers.0.mlp.experts.3.up_proj.weight": ("U8", [4], b"WXYZ")})
        write_safetensors(root / "model-00002-of-00002.safetensors", {
            "model.embed_tokens.weight": ("BF16", [2, 2], b"12345678")})
        (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {
            "model.layers.0.self_attn.q_proj.weight": "model-00001-of-00002.safetensors",
            "model.layers.0.mlp.experts.3.up_proj.weight": "model-00001-of-00002.safetensors",
            "model.embed_tokens.weight": "model-00002-of-00002.safetensors"}}), encoding="utf-8")

    def test_pause_resume_and_atlas(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, out, db = Path(tmp)/"model", Path(tmp)/"out", Path(tmp)/"state.sqlite"
            root.mkdir(); self.make_checkpoint(root)
            first = ingest_checkpoint(root, db, out, revision=DEFAULT_REVISION, chunk_bytes=4, max_new_chunks=1)
            self.assertEqual(first["status"], "PAUSED_RESUMABLE")
            resumed = ingest_checkpoint(root, db, out, revision=DEFAULT_REVISION, chunk_bytes=4)
            self.assertEqual(resumed["status"], "ALL_ASSIGNED_SHARDS_COMPLETE")
            self.assertGreater(resumed["chunks_resumed_from_db"], 0)
            self.assertEqual(resumed["complete_shards"], 2)
            self.assertEqual(resumed["complete_tensors"], 3)
            rows = [json.loads(x) for x in (out/"worker-00.atlas.jsonl").read_text().splitlines()]
            expert = next(x for x in rows if "experts.3" in x["tensor"])
            self.assertEqual(expert["atlas_group"], "layer-000/expert/expert-0003")
            self.assertEqual(expert["stored_dtype"], "U8")
            self.assertIn("opaque", expert["encoding_note"])

    def test_resume_rejects_changed_revision(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, out, db = Path(tmp)/"model", Path(tmp)/"out", Path(tmp)/"state.sqlite"
            root.mkdir(); self.make_checkpoint(root)
            ingest_checkpoint(root, db, out, revision=DEFAULT_REVISION, chunk_bytes=4, max_new_chunks=1)
            with self.assertRaisesRegex(ValueError, "identity mismatch"):
                ingest_checkpoint(root, db, out, revision="a"*40, chunk_bytes=4)

    def test_worker_only_assigned_shard(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/"model"; root.mkdir(); self.make_checkpoint(root)
            report=ingest_checkpoint(root,Path(tmp)/"db.sqlite",Path(tmp)/"out",
                revision=DEFAULT_REVISION,chunk_bytes=8,worker_count=2,worker_index=1)
            self.assertEqual(report["assigned_shards"],["model-00002-of-00002.safetensors"])
            self.assertEqual(report["indexed_shards"],1)
            self.assertEqual(report["complete_shards"],1)
            self.assertEqual(report["complete_tensors"],1)

    def test_unsafe_shard_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/"model"; root.mkdir()
            (Path(tmp)/"outside.safetensors").write_bytes(b"bad")
            (root/"model.safetensors.index.json").write_text(json.dumps({"weight_map":{"x":"../outside.safetensors"}}))
            with self.assertRaises(ValueError):
                ingest_checkpoint(root,Path(tmp)/"db.sqlite",Path(tmp)/"out")

    def test_changed_shard_rejected_on_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root,out,db=Path(tmp)/"model",Path(tmp)/"out",Path(tmp)/"state.sqlite"
            root.mkdir(); self.make_checkpoint(root)
            ingest_checkpoint(root,db,out,revision=DEFAULT_REVISION,chunk_bytes=4,max_new_chunks=1)
            shard=root/"model-00001-of-00002.safetensors"; data=bytearray(shard.read_bytes()); data[-1]^=1; shard.write_bytes(data)
            with self.assertRaisesRegex(ValueError,"file identity changed"):
                ingest_checkpoint(root,db,out,revision=DEFAULT_REVISION,chunk_bytes=4)

if __name__ == "__main__":
    unittest.main()
