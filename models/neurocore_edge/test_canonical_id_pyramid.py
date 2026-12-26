"""Tests for NeuroCore's globally shared canonical ID pyramid DAG."""
from __future__ import annotations

import json
import math
import unittest

from canonical_id_pyramid import CanonicalIdPyramid, CanonicalPyramidError


class CanonicalIdPyramidTests(unittest.TestCase):
    def _small_pyramid(self):
        graph = CanonicalIdPyramid()
        atom_a = graph.add_node("atom", {"values": [1.0, 0.0, 0.0]})
        atom_b = graph.add_node("atom", {"values": [0.0, 1.0, 0.0]})
        coeff_a = graph.add_node("coefficient_vector", {"values": [0.5, 0.25]})
        coeff_b = graph.add_node("coefficient_vector", {"values": [0.125]})
        residual = graph.add_node("residual_vector", {"values": [0.0, 0.0, 0.01]})
        tile_a = graph.add_node(
            "tile", {"shape": [3]},
            [("atom", 0, atom_a), ("atom", 1, atom_b),
             ("coefficient", 0, coeff_a), ("residual", 0, residual)],
        )
        tile_b = graph.add_node(
            "tile", {"shape": [3]},
            [("atom", 0, atom_a), ("coefficient", 0, coeff_b)],
        )
        tensor_a = graph.add_node(
            "tensor", {"dtype": "packed_int4", "shape": [6]},
            [("tile", 0, tile_a), ("tile", 1, tile_b)],
        )
        tensor_b = graph.add_node(
            "tensor", {"dtype": "packed_int4", "shape": [3]},
            [("tile", 0, tile_b)],
        )
        layer_a = graph.add_node("layer", {"role": "attention"}, [("tensor", 0, tensor_a)])
        layer_b = graph.add_node("layer", {"role": "mlp"}, [("tensor", 0, tensor_b)])
        section = graph.add_node(
            "section", {"name": "decoder"},
            [("layer", 0, layer_a), ("layer", 1, layer_b)],
        )
        root = graph.add_node(
            "model_root", {"model_family": "neurocore"},
            [("section", 0, section)],
        )
        return graph, root, atom_a, tile_a

    def test_global_atom_id_shared_between_two_layers(self):
        graph, root, atom_id, tile_id = self._small_pyramid()
        report = graph.validate(root)
        self.assertEqual(report["status"], "VALID_CANONICAL_PYRAMID_DAG")
        self.assertEqual(report["duplicate_node_records"], 0)
        self.assertEqual(report["duplicate_edges"], 0)
        self.assertGreaterEqual(report["shared_node_count"], 2)
        incoming = [edge for edge in graph._edges.values() if edge.child_id == atom_id]
        self.assertEqual(len(incoming), 2)
        self.assertEqual(graph.get_node(tile_id)["kind"], "tile")

    def test_duplicate_content_returns_one_global_id(self):
        graph = CanonicalIdPyramid()
        first = graph.add_node("atom", {"shape": [4], "values": [1.0, 2.0]})
        second = graph.add_node("atom", {"values": [1.0, 2.0], "shape": [4]})
        self.assertEqual(first, second)
        self.assertEqual(graph.node_count, 1)

    def test_same_atom_can_be_referenced_in_distinct_slots(self):
        graph = CanonicalIdPyramid()
        atom = graph.add_node("atom", {"values": [0.5, 0.25]})
        coeff = graph.add_node("coefficient_vector", {"values": [0.5, 0.5]})
        tile = graph.add_node(
            "tile", {"shape": [2]},
            [("atom", 0, atom), ("atom", 1, atom), ("coefficient", 0, coeff)],
        )
        self.assertEqual(graph.get_node(tile)["kind"], "tile")

    def test_duplicate_edge_slot_is_rejected(self):
        graph = CanonicalIdPyramid()
        atom = graph.add_node("atom", {"values": [1.0]})
        with self.assertRaises(CanonicalPyramidError):
            graph.add_node("tile", {}, [("atom", 0, atom), ("atom", 0, atom)])

    def test_upward_edge_is_rejected(self):
        graph = CanonicalIdPyramid()
        atom = graph.add_node("atom", {"values": [1.0]})
        tile = graph.add_node("tile", {}, [("atom", 0, atom)])
        with self.assertRaises(CanonicalPyramidError):
            graph.add_node("atom", {"values": [2.0]}, [("child", 0, tile)])

    def test_deterministic_id_independent_of_insertion_order(self):
        a = CanonicalIdPyramid()
        aa = a.add_node("atom", {"values": [1.0]})
        ac = a.add_node("coefficient_vector", {"values": [0.5]})
        at = a.add_node("tile", {}, [("atom", 0, aa), ("coefficient", 0, ac)])
        b = CanonicalIdPyramid()
        bc = b.add_node("coefficient_vector", {"values": [0.5]})
        ba = b.add_node("atom", {"values": [1.0]})
        bt = b.add_node("tile", {}, [("coefficient", 0, bc), ("atom", 0, ba)])
        self.assertEqual(aa, ba)
        self.assertEqual(ac, bc)
        self.assertEqual(at, bt)

    def test_random_access_tile_reconstruction(self):
        graph, _, _, tile_id = self._small_pyramid()
        restored = graph.reconstruct_tile(tile_id)
        self.assertEqual(len(restored), 3)
        self.assertAlmostEqual(restored[0], 0.5)
        self.assertAlmostEqual(restored[1], 0.25)
        self.assertAlmostEqual(restored[2], 0.01)

    def test_identity_tile_preserves_negative_zero_bit_pattern(self):
        graph = CanonicalIdPyramid()
        atom = graph.add_node("atom", {"values": [-0.0, 1.25]})
        coeff = graph.add_node("coefficient_vector", {"values": [1.0]})
        tile = graph.add_node(
            "tile", {}, [("atom", 0, atom), ("coefficient_vector", 0, coeff)]
        )
        restored = graph.reconstruct_tile(tile)
        self.assertEqual(math.copysign(1.0, restored[0]), -1.0)
        self.assertEqual(restored[1], 1.25)

    def test_custom_decoder_supports_packed_atom_payloads(self):
        graph = CanonicalIdPyramid()
        atom = graph.add_node("atom", {"packed": b"one"})
        coeff = graph.add_node("coefficient_vector", {"packed": b"coef"})
        tile = graph.add_node(
            "tile", {}, [("atom", 0, atom), ("coefficient", 0, coeff)]
        )
        decoded = graph.reconstruct_tile(
            tile,
            {
                "atom": lambda payload: [1.0, 2.0],
                "coefficient_vector": lambda payload: [0.25],
            },
        )
        self.assertEqual(decoded, [0.25, 0.5])

    def test_json_archive_round_trip_and_random_access(self):
        graph, root, _, tile_id = self._small_pyramid()
        archive = graph.to_json_bytes(root)
        restored = CanonicalIdPyramid.from_json_bytes(archive)
        self.assertEqual(restored.validate(root), graph.validate(root))
        self.assertEqual(restored.reconstruct_tile(tile_id), graph.reconstruct_tile(tile_id))
        self.assertEqual(len(archive), len(restored.to_json_bytes(root)))

    def test_archive_duplicate_record_is_rejected(self):
        graph, root, _, _ = self._small_pyramid()
        manifest = graph.to_dict(root)
        manifest["nodes"].append(dict(manifest["nodes"][0]))
        with self.assertRaises(CanonicalPyramidError):
            CanonicalIdPyramid.from_json_bytes(
                json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
            )

    def test_orphan_node_is_rejected(self):
        graph, root, _, _ = self._small_pyramid()
        graph.add_node("atom", {"values": [9.0]})
        with self.assertRaises(CanonicalPyramidError):
            graph.validate(root)

    def test_corrupt_manifest_is_rejected(self):
        with self.assertRaises(CanonicalPyramidError):
            CanonicalIdPyramid.from_json_bytes(b"{not json")


if __name__ == "__main__":
    unittest.main()
