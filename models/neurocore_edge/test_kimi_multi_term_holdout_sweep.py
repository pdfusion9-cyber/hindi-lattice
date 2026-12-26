"""Regression tests for deterministic multi-term holdout tuning and finalists."""
from __future__ import annotations

import unittest

from aggregate_kimi_weight_samples import (
    SampleAggregateError,
    build_tuning_holdout_indices,
    select_full_validation_finalists,
)


class MultiTermHoldoutSweepTests(unittest.TestCase):
    def test_tuning_subset_preserves_sequence_boundaries(self):
        indices, lengths = build_tuning_holdout_indices([
            ("L0-E0-w1", 10),
            ("L1-E3-w2", 3),
            ("L2-E8-w3", 1),
        ], max_tiles_per_sequence=4)
        self.assertEqual(indices.tolist(), [0, 3, 6, 9, 10, 11, 12, 13])
        self.assertEqual(lengths, [
            ("L0-E0-w1", 4),
            ("L1-E3-w2", 3),
            ("L2-E8-w3", 1),
        ])

    def test_tuning_subset_rejects_duplicate_names_and_invalid_lengths(self):
        with self.assertRaises(SampleAggregateError):
            build_tuning_holdout_indices([("same", 2), ("same", 3)])
        with self.assertRaises(SampleAggregateError):
            build_tuning_holdout_indices([("empty", 0)])

    def test_finalists_include_smallest_and_best_quality_and_threshold_fronts(self):
        base = {
            "atom_count": 128,
            "dictionary_precision": "int8",
            "terms_per_tile": 2,
            "coefficient_precision": "fp16",
            "residual_keep": 4,
        }
        results = [
            {**base, "zlib_archive_bytes": 100, "relative_rmse": 0.30},
            {**base, "terms_per_tile": 4, "zlib_archive_bytes": 150, "relative_rmse": 0.02},
            {**base, "dictionary_precision": "int4", "zlib_archive_bytes": 120, "relative_rmse": 0.08},
            {**base, "coefficient_precision": "int8", "zlib_archive_bytes": 110, "relative_rmse": 0.50},
        ]
        finalists = select_full_validation_finalists(results)
        self.assertEqual(finalists[0], (128, "int8", 2, "fp16", 4, "sparse_topk_int8", 8, "single_stage"))
        self.assertIn((128, "int8", 4, "fp16", 4, "sparse_topk_int8", 8, "single_stage"), finalists)
        self.assertIn((128, "int4", 2, "fp16", 4, "sparse_topk_int8", 8, "single_stage"), finalists)
        self.assertIn((128, "int8", 2, "int8", 4, "sparse_topk_int8", 8, "single_stage"), finalists)
        self.assertLessEqual(len(finalists), 7)

    def test_finalists_preserve_dense_residual_encoding(self):
        base = {
            "atom_count": 128,
            "dictionary_precision": "int4",
            "terms_per_tile": 2,
            "coefficient_precision": "int8",
            "residual_keep": 0,
            "residual_encoding": "dense_block_quantized",
            "residual_bits": 3,
        }
        results = [
            {**base, "zlib_archive_bytes": 200, "relative_rmse": 0.03},
            {**base, "residual_bits": 4, "zlib_archive_bytes": 230, "relative_rmse": 0.01},
        ]
        finalists = select_full_validation_finalists(results)
        self.assertIn((128, "int4", 2, "int8", 0, "dense_block_quantized", 3, "single_stage"), finalists)

    def test_finalists_pair_identical_codec_settings_across_strategies(self):
        base = {
            "atom_count": 128,
            "dictionary_precision": "int4",
            "terms_per_tile": 2,
            "coefficient_precision": "int8",
            "residual_keep": 0,
            "residual_encoding": "dense_block_quantized",
            "residual_bits": 4,
        }
        results = [
            {**base, "dictionary_strategy": "single_stage", "zlib_archive_bytes": 100, "relative_rmse": 0.04},
            {**base, "terms_per_tile": 4, "dictionary_strategy": "single_stage", "zlib_archive_bytes": 120, "relative_rmse": 0.03},
            {**base, "dictionary_strategy": "residual_augmented", "zlib_archive_bytes": 140, "relative_rmse": 0.07},
            {**base, "terms_per_tile": 4, "dictionary_strategy": "residual_augmented", "zlib_archive_bytes": 90, "relative_rmse": 0.08},
            {**base, "dictionary_strategy": "residual_augmented_multistep", "zlib_archive_bytes": 130, "relative_rmse": 0.06},
            {**base, "terms_per_tile": 4, "dictionary_strategy": "residual_augmented_multistep", "zlib_archive_bytes": 85, "relative_rmse": 0.09},
        ]
        finalists = select_full_validation_finalists(results)
        for terms in (2, 4):
            single = (128, "int4", terms, "int8", 0, "dense_block_quantized", 4, "single_stage")
            augmented = (128, "int4", terms, "int8", 0, "dense_block_quantized", 4, "residual_augmented")
            self.assertIn(single, finalists)
            self.assertIn(augmented, finalists)
            multistep = (128, "int4", terms, "int8", 0, "dense_block_quantized", 4, "residual_augmented_multistep")
            self.assertIn(multistep, finalists)

    def test_finalists_preserve_both_global_dictionary_strategies(self):
        base = {
            "atom_count": 128,
            "dictionary_precision": "int4",
            "terms_per_tile": 4,
            "coefficient_precision": "int8",
            "residual_keep": 0,
            "residual_encoding": "dense_block_quantized",
            "residual_bits": 4,
        }
        results = [
            {**base, "dictionary_strategy": "single_stage", "zlib_archive_bytes": 120, "relative_rmse": 0.04},
            {**base, "dictionary_strategy": "residual_augmented", "zlib_archive_bytes": 130, "relative_rmse": 0.02},
        ]
        finalists = select_full_validation_finalists(results)
        self.assertIn((128, "int4", 4, "int8", 0, "dense_block_quantized", 4, "single_stage"), finalists)
        self.assertIn((128, "int4", 4, "int8", 0, "dense_block_quantized", 4, "residual_augmented"), finalists)

    def test_empty_tuning_results_return_no_finalists(self):
        self.assertEqual(select_full_validation_finalists([]), [])


if __name__ == "__main__":
    unittest.main()
