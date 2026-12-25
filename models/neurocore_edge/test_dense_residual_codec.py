"""Tests for fixed-width dense 2/3/4-bit residual blocks."""
import unittest

import numpy as np

from benchmark_kimi_canonical_atoms import evaluate_vector_codec
from canonical_atom_quantization import packed_size


class DenseResidualCodecTests(unittest.TestCase):
    def test_dense_residual_storage_is_exactly_accounted(self):
        rng = np.random.default_rng(20261225)
        tiles = rng.normal(0.0, 0.025, size=(9, 32)).astype(np.float32)
        atoms = rng.normal(size=(8, 32)).astype(np.float32)
        for bits in (2, 3, 4):
            result = evaluate_vector_codec(
                tiles, atoms, terms=2, residual_keep=0,
                residual_encoding="dense_block_quantized", residual_bits=bits,
            )
            self.assertEqual(result["residual_encoding"], "dense_block_quantized")
            self.assertEqual(result["residual_bits"], bits)
            self.assertEqual(result["residual_scale_bytes"], len(tiles) * 2)
            self.assertEqual(result["residual_count_bytes"], 0)
            self.assertEqual(result["residual_position_bytes"], 0)
            self.assertEqual(result["residual_value_bytes"], packed_size(tiles.size, bits))
            self.assertTrue(np.isfinite(result["relative_rmse"]))
            self.assertGreaterEqual(result["relative_rmse"], 0.0)

    def test_dense_residual_rejects_sparse_keep_and_invalid_bits(self):
        tiles = np.ones((2, 32), dtype=np.float32)
        atoms = np.ones((2, 32), dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "residual_keep=0"):
            evaluate_vector_codec(
                tiles, atoms, terms=1, residual_keep=1,
                residual_encoding="dense_block_quantized", residual_bits=3,
            )
        with self.assertRaisesRegex(ValueError, "residual_bits"):
            evaluate_vector_codec(
                tiles, atoms, terms=1, residual_keep=0,
                residual_encoding="dense_block_quantized", residual_bits=5,
            )


if __name__ == "__main__":
    unittest.main()
