"""Tests for shared global sub-atom basis factorization codec."""
import unittest

import numpy as np

from canonical_subatom_factorization import (
    SubAtomCodecError,
    _pack_unsigned,
    _unpack_unsigned,
    canonical_subatom_ids,
    decode_subatom_tiles,
    encode_subatom_tiles,
    fit_subatom_dictionary,
    fit_subatom_model,
)


class SubAtomFactorizationTests(unittest.TestCase):
    def test_unsigned_subatom_id_pack_roundtrip_for_non_byte_widths(self):
        for bits in (1, 2, 3, 4, 5, 6, 7, 8):
            ids = np.arange(37, dtype=np.uint16) % (1 << bits)
            packed = _pack_unsigned(ids, bits)
            decoded = _unpack_unsigned(packed, len(ids), bits)
            np.testing.assert_array_equal(decoded, ids)

    def test_global_subatom_dictionary_has_unique_stable_ids(self):
        rng = np.random.default_rng(20261226)
        tiles = rng.normal(0.0, 0.03, size=(256, 32)).astype(np.float32)
        dictionary = fit_subatom_dictionary(tiles, 8, 32, iterations=4, seed=17)
        ids = canonical_subatom_ids(dictionary)
        self.assertEqual(len(ids), len(dictionary))
        self.assertEqual(len(set(ids)), len(ids))
        self.assertEqual(ids, canonical_subatom_ids(dictionary))

    def test_fit_encode_decode_and_error_metrics(self):
        rng = np.random.default_rng(20261226)
        tiles = rng.normal(0.0, 0.025, size=(256, 32)).astype(np.float32)
        dictionary, coeff_cb, model_meta = fit_subatom_model(
            tiles[:192], 8, 32, 32, iterations=4, seed=99
        )
        self.assertEqual(model_meta["subatoms_per_tile"], 4)
        stream, report = encode_subatom_tiles(tiles[192:], dictionary, coeff_cb, residual_bits=4)
        decoded = decode_subatom_tiles(stream)
        self.assertEqual(decoded.shape, tiles[192:].shape)
        self.assertEqual(report["tile_count"], len(decoded))
        expected_rmse = float(
            np.sqrt(np.mean((tiles[192:] - decoded) ** 2, dtype=np.float64))
            / np.sqrt(np.mean(tiles[192:] ** 2, dtype=np.float64))
        )
        self.assertAlmostEqual(report["relative_rmse"], expected_rmse, places=7)
        self.assertTrue(np.isfinite(decoded).all())
        self.assertGreater(report["total_payload_bytes"], 0)

    def test_decoder_rejects_corrupted_header_and_truncated_stream(self):
        rng = np.random.default_rng(123)
        tiles = rng.normal(size=(32, 32)).astype(np.float32)
        dictionary, coeff_cb, _ = fit_subatom_model(tiles, 8, 16, 16, iterations=3, seed=3)
        stream, _ = encode_subatom_tiles(tiles, dictionary, coeff_cb, residual_bits=3)
        with self.assertRaises(SubAtomCodecError):
            decode_subatom_tiles(stream[:-1])
        bad = bytearray(stream)
        bad[0] ^= 0xFF
        with self.assertRaises(SubAtomCodecError):
            decode_subatom_tiles(bytes(bad))

    def test_nonfinite_tiles_and_invalid_residual_width_rejected(self):
        tiles = np.ones((8, 32), dtype=np.float32)
        dictionary = np.ones((8, 8), dtype=np.float32)
        coeff_cb = np.ones((8, 4), dtype=np.float32)
        with self.assertRaises(SubAtomCodecError):
            encode_subatom_tiles(tiles, dictionary, coeff_cb, residual_bits=5)
        bad = tiles.copy()
        bad[0, 0] = np.nan
        with self.assertRaises(SubAtomCodecError):
            encode_subatom_tiles(bad, dictionary, coeff_cb, residual_bits=4)


if __name__ == "__main__":
    unittest.main()
