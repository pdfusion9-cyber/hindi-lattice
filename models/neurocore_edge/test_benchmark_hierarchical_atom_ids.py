import unittest

from benchmark_hierarchical_atom_ids import encode_atom_id_archive, AtomIdArchiveError


class HierarchicalAtomIdArchiveTests(unittest.TestCase):
    def test_repeated_global_patterns_roundtrip_and_save_bytes(self):
        pattern = (1, 5, 3, 7, 1, 5, 3, 7)
        sequences = {
            "layer0.expert0.w1": pattern * 4096,
            "layer0.expert1.w1": pattern * 4096,
            "layer1.expert2.w2": pattern * 4096,
        }
        report = encode_atom_id_archive(sequences, 16, group_width=4, max_levels=6)
        self.assertEqual(report["status"], "EXACT_ROUNDTRIP_MEASURED")
        self.assertTrue(report["hierarchical_selected"])
        self.assertGreater(report["savings"]["serialized_bytes"], 0)
        self.assertGreater(report["savings"]["zlib_bytes"], 0)

    def test_random_ids_fallback_if_hierarchy_not_smaller(self):
        sequences = {
            "tensor0": tuple((i * 13 + 7) % 64 for i in range(257)),
            "tensor1": tuple((i * 29 + 11) % 64 for i in range(263)),
        }
        report = encode_atom_id_archive(sequences, 64, group_width=4, max_levels=4)
        self.assertEqual(report["status"], "EXACT_ROUNDTRIP_MEASURED")
        self.assertLessEqual(
            report["hierarchical_candidate"]["serialized_section_bytes"],
            report["baseline"]["serialized_section_bytes"],
        )
        self.assertEqual(
            report["codec_selected"],
            "hierarchical" if report["hierarchical_selected"] else "direct-bitpacked-fallback",
        )

    def test_rejects_out_of_range_ids(self):
        with self.assertRaises(AtomIdArchiveError):
            encode_atom_id_archive({"tensor": (0, 8, 2)}, 8)

    def test_empty_sequences_are_preserved(self):
        sequences = {"tensor0": (), "tensor1": (1, 2, 3, 4) * 8}
        report = encode_atom_id_archive(sequences, 4, group_width=2, max_levels=4)
        self.assertEqual(report["status"], "EXACT_ROUNDTRIP_MEASURED")
        self.assertEqual(report["sequence_count"], 2)


if __name__ == "__main__":
    unittest.main()
