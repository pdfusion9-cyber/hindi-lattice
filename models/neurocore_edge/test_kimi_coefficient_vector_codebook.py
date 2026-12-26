"""Tests for shared vector coefficient codebooks and codec integration."""
from __future__ import annotations

import unittest
import numpy as np

from benchmark_kimi_canonical_atoms import evaluate_vector_codec, extract_atom_coefficients
from canonical_coefficient_vector_codebook import (
    CoefficientVectorCodebookError, decode_coefficient_vectors,
    encode_coefficient_vectors, fit_coefficient_vector_codebook,
)


class CoefficientVectorCodebookTests(unittest.TestCase):
    def test_fit_is_deterministic_and_stores_unique_fp16_rows(self):
        rng = np.random.default_rng(20261226)
        values = rng.normal(0.0, 0.2, size=(1200, 8)).astype(np.float32)
        first = fit_coefficient_vector_codebook(values, 32, seed=7)
        second = fit_coefficient_vector_codebook(values, 32, seed=7)
        np.testing.assert_array_equal(first, second)
        self.assertEqual(first.shape[1], 8)
        self.assertLessEqual(len(first), 32)
        self.assertTrue(np.isfinite(first).all())

    def test_round_trip_and_exact_payload_accounting(self):
        rng = np.random.default_rng(20261225)
        train = rng.normal(0.0, 0.2, size=(1600, 4)).astype(np.float32)
        cb = fit_coefficient_vector_codebook(train, 16)
        values = rng.normal(0.0, 0.2, size=(513, 4)).astype(np.float32)
        payload, decoded, meta = encode_coefficient_vectors(values, cb)
        restored = decode_coefficient_vectors(payload, expected_count=len(values))
        np.testing.assert_array_equal(restored, decoded)
        self.assertEqual(len(payload), meta["codebook_bytes"] + meta["id_bytes"])
        self.assertLess(meta["id_bits"], 8)

    def test_rejects_corrupt_or_incompatible_payloads(self):
        cb = np.asarray([[0.0, 0.0], [1.0, 1.0]], dtype=np.float32)
        payload, _, _ = encode_coefficient_vectors(np.asarray([[0.2, 0.3]], dtype=np.float32), cb)
        with self.assertRaises(CoefficientVectorCodebookError):
            decode_coefficient_vectors(payload[:-1])
        with self.assertRaises(CoefficientVectorCodebookError):
            decode_coefficient_vectors(payload, expected_count=2)

    def test_codec_replaces_per_tile_coefficient_values_with_shared_vector_ids(self):
        rng = np.random.default_rng(20261226)
        train = rng.normal(0.0, 0.025, size=(512, 32)).astype(np.float32)
        holdout = rng.normal(0.0, 0.025, size=(256, 32)).astype(np.float32)
        atoms = rng.normal(size=(16, 32)).astype(np.float32)
        atoms /= np.maximum(np.linalg.norm(atoms, axis=1, keepdims=True), 1e-12)
        coefficients = extract_atom_coefficients(train, atoms, terms=4)
        codebook = fit_coefficient_vector_codebook(coefficients, 32)
        baseline = evaluate_vector_codec(
            holdout, atoms, terms=4, residual_keep=16, coefficient_precision="fp16"
        )
        shared = evaluate_vector_codec(
            holdout, atoms, terms=4, residual_keep=16, coefficient_precision="vector_cb32",
            coefficient_vector_codebook=codebook,
        )
        self.assertEqual(shared["coefficient_encoding"], "shared_vector_codebook")
        self.assertGreater(shared["coefficient_codebook_bytes"], 0)
        self.assertGreater(shared["coefficient_codebook_id_bytes"], 0)
        self.assertLess(shared["coefficient_value_bytes"], baseline["coefficient_value_bytes"])
        self.assertTrue(np.isfinite(shared["relative_rmse"]))
        self.assertGreaterEqual(shared["relative_rmse"], 0.0)


if __name__ == "__main__":
    unittest.main()
