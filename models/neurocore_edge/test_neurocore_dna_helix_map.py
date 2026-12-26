from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from neurocore_dna_helix_map import (
    HelixMapError,
    aligned_complement,
    decode_helix_map,
    encode_bases,
    encode_helix_map,
    reverse_complement,
    validate_helix_archive,
)


def sample_bundle():
    return {
        "schema": "neurocore.model_map_bundle.v1",
        "model": {"model_id": "neurocore/test", "revision": "test-r1", "architecture": "pyramid"},
        "internal_map": {
            "entities": [
                {"entity_id": "NC:root", "kind": "model_root", "domain": "architecture"},
                {"entity_id": "NC:layer0", "kind": "layer", "domain": "transformer", "index": 0},
                {"entity_id": "NC:tensor0", "kind": "tensor", "domain": "weights", "shape": [4, 8],
                 "weight_reference": "external://checkpoint/shard-0/tensor-0"},
            ],
            "memory": {"banks": ["episodic", "semantic", "procedural", "working"]},
        },
        "external_map": {
            "entities": [
                {"entity_id": "EXT:teacher", "kind": "source_model", "domain": "teacher",
                 "revision": "immutable-r7"},
                {"entity_id": "EXT:shard0", "kind": "weight_shard", "domain": "storage",
                 "uri": "external://checkpoint/shard-0", "sha256": "a" * 64},
                {"entity_id": "EXT:tokenizer", "kind": "tokenizer", "domain": "language"},
            ]
        },
        "cross_links": [
            {"link_id": "L:1", "from_id": "NC:tensor0", "to_id": "EXT:shard0", "relation": "stored_in"},
            {"link_id": "L:2", "from_id": "NC:root", "to_id": "EXT:teacher", "relation": "derived_from"},
            {"link_id": "L:3", "from_id": "NC:root", "to_id": "EXT:tokenizer", "relation": "uses_tokenizer"},
        ],
        "runtime_contract": {"lazy_load": True, "on_demand_reconstruction": True},
        "epigenetic_marks": {"activation_profiles": [{"entity_id": "MARK:active", "kind": "activation"}]},
        "provenance": {"source": "fixture", "map_revision": "r1"},
        "memory_map": {"consolidation_links": []},
        "tokenizer_map": {"vocabulary_reference": "external://tokenizer"},
        "operator_map": {"operators": ["matmul", "rmsnorm"]},
        "modality_map": {"modalities": ["text"]},
        "safety_map": {"policy_reference": "external://policy"},
    }


class NeuroCoreDNAHelixMapTests(unittest.TestCase):
    def test_map_bundle_round_trip_keeps_internal_external_and_links(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "neurocore.ndhm"
            original = sample_bundle()
            report = encode_helix_map(original, path)
            decoded = decode_helix_map(path)
            self.assertEqual(decoded, original)
            self.assertFalse(report["weight_payload_embedded"])
            self.assertTrue(report["weight_references_preserved"])
            self.assertEqual(report["internal_entities"], 3)
            self.assertEqual(report["external_entities"], 3)
            self.assertEqual(report["cross_links"], 3)

    def test_antiparallel_complement_and_reverse_complement(self):
        sequence = "AACGTTGC"
        self.assertEqual(aligned_complement(sequence), "TTGCAACG")
        self.assertEqual(reverse_complement(sequence), "GCAACGTT")
        self.assertEqual(encode_bases(bytes([0x1B])), "ACGT")

    def test_full_duplex_pairing_and_hydrogen_bond_accounting(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "neurocore.ndhm"
            encode_helix_map(sample_bundle(), path)
            result = validate_helix_archive(path)
            self.assertEqual(result["status"], "PASS_DNA_HELIX_MAP_ROUNDTRIP_AND_PAIRING")
            self.assertGreater(result["base_pairs"], 0)
            self.assertGreater(result["hydrogen_bonds"], 0)
            self.assertTrue(result["map_only"])

    def test_corrupted_payload_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "neurocore.ndhm"
            encode_helix_map(sample_bundle(), path)
            raw = bytearray(path.read_bytes())
            raw[-1] ^= 0x01
            path.write_bytes(raw)
            with self.assertRaises(HelixMapError):
                validate_helix_archive(path)

    def test_duplicate_entity_ids_are_rejected_across_compartments(self):
        bundle = sample_bundle()
        bundle["external_map"]["entities"][0]["entity_id"] = "NC:root"
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(HelixMapError):
                encode_helix_map(bundle, Path(temp) / "bad.ndhm")

    def test_broken_cross_link_is_rejected(self):
        bundle = sample_bundle()
        bundle["cross_links"][0]["to_id"] = "DOES_NOT_EXIST"
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(HelixMapError):
                encode_helix_map(bundle, Path(temp) / "bad.ndhm")

    def test_nhdm_magic_and_root_tamper_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "neurocore.ndhm"
            encode_helix_map(sample_bundle(), path)
            raw = bytearray(path.read_bytes())
            raw[0] ^= 0x10
            path.write_bytes(raw)
            with self.assertRaises(HelixMapError):
                validate_helix_archive(path)


if __name__ == "__main__":
    unittest.main()
