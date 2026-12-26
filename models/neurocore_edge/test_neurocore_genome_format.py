from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from neurocore_genome_format import (
    GenomeFormatError,
    build_genome_directory,
    gene_id,
    reconstruct_gene,
    reconstruct_shard,
    validate_genome_directory,
)


class NeuroCoreGenomeFormatTests(unittest.TestCase):
    def _fixture(self, root: Path):
        shard_name = "fixture-00001.safetensors"
        source = b"HEADER!!" + bytes(range(256)) * 600
        (root / "source").mkdir()
        (root / "source" / shard_name).write_bytes(source)
        base = 8
        ranges = [("layer.0.attn.q", 0, 300), ("layer.0.mlp.w1", 300, 700)]
        tensors = {}
        for name, offset, length in ranges:
            start = base + offset
            tensors[name] = {
                "name": name,
                "shard": shard_name,
                "payload_start": start,
                "payload_end": start + length,
                "payload_bytes": length,
                "dtype": "U8",
                "shape": [length],
                "role": "attention" if ".attn." in name else "routed_expert",
                "layer": 0,
                "expert": None,
                "shared_expert": None,
            }
        inventory = {
            "schema": "neurocore.kimi.global_atom_fabric.tensor_map.v1",
            "model_id": "test/neurocore-genome",
            "revision": "abc123",
            "tensor_count": len(tensors),
            "shard_count": 1,
            "indexed_payload_bytes": sum(x["payload_bytes"] for x in tensors.values()),
            "config_sha256": "a" * 64,
            "index_sha256": "b" * 64,
            "shards": {shard_name: {"shard_size": len(source)}},
            "tensors": tensors,
        }
        return inventory, shard_name, source

    def test_build_validate_reconstruct_gene_and_exact_shard(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            inventory, shard_name, source = self._fixture(root)
            genome_dir = root / "genome"
            build = build_genome_directory(
                inventory, root / "source", genome_dir,
                chunk_bytes=64 * 1024, compression_level=6,
            )
            self.assertEqual(build["status"], "PASS_NCGF_SELF_CONTAINED_WEIGHT_PAYLOAD_CREATED")
            self.assertTrue(build["weight_payload_self_contained"])
            self.assertFalse(build["runtime_bundle_self_contained"])
            self.assertEqual(build["gene_count"], 2)
            report = validate_genome_directory(genome_dir)
            self.assertEqual(report["status"], "PASS_NCGF_FULL_PAYLOAD_INTEGRITY")
            name = "layer.0.attn.q"
            ident = gene_id(inventory["model_id"], inventory["revision"], name)
            start = inventory["tensors"][name]["payload_start"]
            length = inventory["tensors"][name]["payload_bytes"]
            self.assertEqual(reconstruct_gene(genome_dir, ident), source[start:start + length])
            restored = root / "restored.safetensors"
            restore_report = reconstruct_shard(genome_dir, shard_name, restored)
            self.assertEqual(restore_report["status"], "PASS_BYTE_EXACT_SHARD_RECONSTRUCTION")
            self.assertEqual(restored.read_bytes(), source)

    def test_rejects_incomplete_tensor_payload_coverage(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            inventory, _, _ = self._fixture(root)
            inventory["indexed_payload_bytes"] += 1
            with self.assertRaises(GenomeFormatError):
                build_genome_directory(inventory, root / "source", root / "genome",
                                       chunk_bytes=64 * 1024)

    def test_rejects_modified_chunk(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            inventory, _, _ = self._fixture(root)
            genome_dir = root / "genome"
            build_genome_directory(inventory, root / "source", genome_dir,
                                   chunk_bytes=64 * 1024)
            chunk_file = next((genome_dir / "chunks").iterdir())
            raw = bytearray(chunk_file.read_bytes())
            raw[-1] ^= 1
            chunk_file.write_bytes(raw)
            with self.assertRaises(GenomeFormatError):
                validate_genome_directory(genome_dir)

    def test_semantic_gene_ids_are_unique_by_tensor_name(self):
        self.assertEqual(gene_id("m", "r", "layer.0.w1"),
                         gene_id("m", "r", "layer.0.w1"))
        self.assertNotEqual(gene_id("m", "r", "layer.0.w1"),
                            gene_id("m", "r", "layer.0.w2"))


if __name__ == "__main__":
    unittest.main()
