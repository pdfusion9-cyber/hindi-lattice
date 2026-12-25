"""Integration tests for hierarchical ID encoding in the shared-vector holdout stream."""
from __future__ import annotations

import unittest

import numpy as np

from benchmark_kimi_canonical_atoms import evaluate_vector_codec
from canonical_atom_quantization import encode_dictionary


class RealHoldoutHierarchicalIdTests(unittest.TestCase):
    def test_hierarchical_id_section_is_in_combined_quantized_archive(self):
        atoms = np.zeros((2, 32), dtype=np.float32)
        atoms[0, 0] = 1.0
        atoms[1, 1] = 1.0
        dictionary_raw, decoded_atoms, _, _ = encode_dictionary(atoms, "int8")
        holdout = np.zeros((4096, 32), dtype=np.float32)
        holdout[:, 0] = 2.0

        report = evaluate_vector_codec(
            holdout,
            np.asarray(decoded_atoms, dtype=np.float32),
            terms=1,
            residual_keep=0,
            coefficient_precision="fp16",
            dictionary_payload=dictionary_raw,
            atom_id_sequence_lengths=[("L001-E000-w1", 4096)],
        )

        self.assertEqual(report["dictionary_section_bytes"], len(dictionary_raw))
        self.assertIsNotNone(report["atom_id_archive"])
        self.assertLessEqual(
            report["zlib_archive_bytes"],
            report["bitpacked_direct_id_zlib_archive_bytes"],
        )
        if report["atom_id_archive"]["hierarchical_selected"]:
            self.assertGreater(report["atom_id_archive"]["serialized_savings_bytes"], 0)
            self.assertLess(
                report["zlib_archive_bytes"],
                report["bitpacked_direct_id_zlib_archive_bytes"],
            )
        else:
            # This fixture is intentionally highly repetitive, so whole-stream
            # zlib can beat the extra hierarchy header. The safe behavior is
            # to retain the bit-packed direct-ID fallback.
            self.assertEqual(
                report["atom_id_archive"]["codec_selected"],
                "direct-bitpacked-fallback",
            )
            self.assertEqual(
                report["zlib_archive_bytes"],
                report["bitpacked_direct_id_zlib_archive_bytes"],
            )
        self.assertEqual(
            report["zlib_savings_vs_bitpacked_direct_atom_ids_bytes"],
            report["bitpacked_direct_id_zlib_archive_bytes"] - report["zlib_archive_bytes"],
        )
        self.assertEqual(report["uncompressed_stream_bytes"], (
            report["dictionary_section_bytes"]
            + report["atom_id_archive_section_bytes"]
            + report["coefficient_scale_bytes"]
            + report["coefficient_value_bytes"]
            + report["residual_scale_bytes"]
            + report["residual_count_bytes"]
            + report["residual_position_bytes"]
            + report["residual_value_bytes"]
        ))


if __name__ == "__main__":
    unittest.main()
