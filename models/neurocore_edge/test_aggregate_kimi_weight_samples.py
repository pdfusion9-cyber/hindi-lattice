"""Tests for global canonical atom aggregation over real MXFP4 sample shards."""
from __future__ import annotations

import hashlib
import json
import struct
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np

from aggregate_kimi_weight_samples import (
    SampleAggregateError, _read_worker_archive,
    audit_canonical_atom_diversity, build_paired_strategy_comparisons, dictionary_bank_counts,
    dictionary_residual_training_terms, fit_residual_augmented_dictionary,
)


class SampleArchiveValidationTests(unittest.TestCase):
    def test_rejects_wrong_model_revision(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"worker.zip"
            manifest={
                "schema":"neurocore.kimi.decoded_weight_sample_shard.v1",
                "status":"REAL_MXFP4_WEIGHT_SAMPLES_DECODED",
                "model_id":"wrong-model",
                "revision":"wrong-revision",
                "plan_sha256":"abc",
                "worker_id":0,
                "worker_count":1,
                "task_count":0,
                "source_bytes_fetched":0,
                "decoded_fp32_bytes":0,
                "records":[],
            }
            with zipfile.ZipFile(path,"w") as z:
                z.writestr("manifest.json",json.dumps(manifest))
                z.writestr("decoded_samples.f32",b"")
            with self.assertRaisesRegex(SampleAggregateError,"source model/revision mismatch"):
                _read_worker_archive(path,"abc")

    def test_rejects_tampered_plan_digest(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"worker.zip"
            manifest={
                "schema":"neurocore.kimi.decoded_weight_sample_shard.v1",
                "status":"REAL_MXFP4_WEIGHT_SAMPLES_DECODED",
                "model_id":"moonshotai/Kimi-K3.1-Pro",
                "revision":"c51ef0766d2cef8b78c972f97710245f9866c939",
                "plan_sha256":"bad",
                "worker_id":0,
                "worker_count":1,
                "task_count":0,
                "source_bytes_fetched":0,
                "decoded_fp32_bytes":0,
                "records":[],
            }
            with zipfile.ZipFile(path,"w") as z:
                z.writestr("manifest.json",json.dumps(manifest))
                z.writestr("decoded_samples.f32",b"")
            with self.assertRaisesRegex(SampleAggregateError,"sampling plan digest mismatch"):
                _read_worker_archive(path,"good")


class CanonicalAtomDiversityAuditTests(unittest.TestCase):
    def test_counts_sign_invariant_near_duplicate_pairs(self):
        atoms = np.asarray([
            [1.0, 0.0],
            [0.0, 1.0],
            [-1.0, 0.0],
            [0.8, 0.6],
        ], dtype=np.float32)
        report = audit_canonical_atom_diversity(atoms, exact_deduplicated_atoms=2)
        self.assertEqual(report["stored_atom_count"], 4)
        self.assertEqual(report["exact_deduplicated_atoms"], 2)
        self.assertEqual(report["near_duplicate_pair_counts"]["abs_cosine_ge_0_99"], 1)
        self.assertEqual(report["near_duplicate_pair_counts"]["abs_cosine_ge_0_999"], 1)
        self.assertAlmostEqual(report["max_abs_cosine_similarity"], 1.0)
        self.assertAlmostEqual(report["minimum_sign_invariant_angle_degrees"], 0.0)

    def test_single_atom_has_no_pairwise_similarity(self):
        report = audit_canonical_atom_diversity(np.asarray([[1.0, 0.0]], dtype=np.float32))
        self.assertIsNone(report["max_abs_cosine_similarity"])
        self.assertEqual(report["near_duplicate_pair_counts"]["abs_cosine_ge_0_99"], 0)

    def test_rejects_zero_and_nonfinite_atoms(self):
        with self.assertRaisesRegex(SampleAggregateError, "zero or near-zero"):
            audit_canonical_atom_diversity(np.asarray([[0.0, 0.0]], dtype=np.float32))
        with self.assertRaisesRegex(SampleAggregateError, "finite"):
            audit_canonical_atom_diversity(np.asarray([[float("nan"), 1.0]], dtype=np.float32))


class ResidualAugmentedDictionaryTests(unittest.TestCase):
    def test_bank_counts_report_base_and_residual_sizes(self):
        self.assertEqual(dictionary_bank_counts(128, "single_stage"), (128, 0))
        self.assertEqual(dictionary_bank_counts(128, "residual_augmented"), (64, 64))
        self.assertEqual(dictionary_bank_counts(128, "residual_augmented_multistep"), (64, 64))
        self.assertEqual(dictionary_bank_counts(127, "residual_augmented"), (63, 64))
        self.assertEqual(dictionary_residual_training_terms("single_stage", 4), 0)
        self.assertEqual(dictionary_residual_training_terms("residual_augmented", 4), 1)
        self.assertEqual(dictionary_residual_training_terms("residual_augmented_multistep", 4), 4)

    def test_paired_strategy_report_calculates_size_and_error_deltas(self):
        base = {
            "atom_count": 128,
            "dictionary_precision": "int4",
            "terms_per_tile": 4,
            "coefficient_precision": "int8",
            "residual_keep": 0,
            "residual_encoding": "dense_block_quantized",
            "residual_bits": 4,
        }
        paired = build_paired_strategy_comparisons([
            {**base, "dictionary_strategy": "single_stage",
             "zlib_archive_bytes": 1000, "relative_rmse": 0.05},
            {**base, "dictionary_strategy": "residual_augmented",
             "zlib_archive_bytes": 1032, "relative_rmse": 0.04},
            {**base, "dictionary_strategy": "residual_augmented_multistep",
             "zlib_archive_bytes": 950, "relative_rmse": 0.03},
        ])
        self.assertEqual(len(paired), 2)
        by_strategy = {item["candidate_dictionary_strategy"]: item for item in paired}
        self.assertEqual(by_strategy["residual_augmented"]["candidate_minus_single_stage_archive_bytes"], 32)
        self.assertAlmostEqual(
            by_strategy["residual_augmented"]["candidate_minus_single_stage_relative_rmse"], -0.01
        )
        self.assertEqual(by_strategy["residual_augmented_multistep"]["candidate_minus_single_stage_archive_bytes"], -50)
        self.assertAlmostEqual(
            by_strategy["residual_augmented_multistep"]["candidate_minus_single_stage_relative_rmse"], -0.02
        )

    def test_dictionary_is_reproducible_and_has_requested_global_size(self):
        rng = np.random.default_rng(20261226)
        samples = rng.normal(0.0, 0.1, size=(600, 32)).astype(np.float32)
        first = fit_residual_augmented_dictionary(samples, atom_count=32, iterations=3, seed=91)
        second = fit_residual_augmented_dictionary(samples, atom_count=32, iterations=3, seed=91)
        multistep_first = fit_residual_augmented_dictionary(
            samples, atom_count=32, iterations=3, seed=91, residual_terms=4
        )
        multistep_second = fit_residual_augmented_dictionary(
            samples, atom_count=32, iterations=3, seed=91, residual_terms=4
        )
        self.assertEqual(first.shape, (32, 32))
        self.assertTrue(np.isfinite(first).all())
        np.testing.assert_allclose(first, second, rtol=0.0, atol=0.0)
        np.testing.assert_allclose(multistep_first, multistep_second, rtol=0.0, atol=0.0)
        self.assertEqual(multistep_first.shape, (32, 32))
        self.assertFalse(np.array_equal(first, multistep_first))

    def test_rejects_invalid_training_inventory(self):
        with self.assertRaisesRegex(SampleAggregateError, "samples must be non-empty"):
            fit_residual_augmented_dictionary(np.empty((0, 32), dtype=np.float32), atom_count=4)
        with self.assertRaisesRegex(SampleAggregateError, "atom_count"):
            fit_residual_augmented_dictionary(np.ones((8, 32), dtype=np.float32), atom_count=1)
        with self.assertRaisesRegex(SampleAggregateError, "residual_terms"):
            fit_residual_augmented_dictionary(np.ones((8, 32), dtype=np.float32), atom_count=4, residual_terms=0)
        with self.assertRaisesRegex(SampleAggregateError, "multistep_terms"):
            dictionary_residual_training_terms("residual_augmented_multistep", 1)


class CodecEconomicsSummaryTests(unittest.TestCase):
    def test_reports_best_quality_and_source_size_tradeoff(self):
        from aggregate_kimi_weight_samples import summarize_codec_economics
        candidates = [
            {
                "atom_count": 128, "dictionary_strategy": "single_stage",
                "terms_per_tile": 1, "coefficient_precision": "int8",
                "residual_encoding": "sparse_topk_int8", "residual_bits": 8,
                "residual_keep": 0, "relative_rmse": 0.87, "zlib_archive_bytes": 400,
            },
            {
                "atom_count": 256, "dictionary_strategy": "single_stage",
                "terms_per_tile": 8, "coefficient_precision": "int8",
                "residual_encoding": "sparse_topk_int8", "residual_bits": 8,
                "residual_keep": 32, "relative_rmse": 0.0017, "zlib_archive_bytes": 1500,
            },
        ]
        report = summarize_codec_economics(
            candidates, holdout_source_mxfp4_bytes=1600, relative_rmse_threshold=0.002
        )
        self.assertEqual(report["smallest_candidate"]["relative_rmse"], 0.87)
        self.assertEqual(report["best_quality_candidate"]["relative_rmse"], 0.0017)
        self.assertTrue(report["best_candidate_at_quality_threshold"]["smaller_than_original_mxfp4"])
        self.assertTrue(report["any_candidate_beats_original_mxfp4_at_quality_threshold"])
        self.assertFalse(report["full_model_compression_proven"])

    def test_flags_quality_candidate_that_expands_source(self):
        from aggregate_kimi_weight_samples import summarize_codec_economics
        candidate = {
            "atom_count": 256, "dictionary_strategy": "single_stage",
            "terms_per_tile": 8, "coefficient_precision": "int8",
            "residual_encoding": "sparse_topk_int8", "residual_bits": 8,
            "residual_keep": 32, "relative_rmse": 0.001, "zlib_archive_bytes": 2000,
        }
        report = summarize_codec_economics([candidate], holdout_source_mxfp4_bytes=1000)
        self.assertFalse(report["best_candidate_at_quality_threshold"]["smaller_than_original_mxfp4"])
        self.assertFalse(report["any_candidate_beats_original_mxfp4_at_quality_threshold"])
        self.assertEqual(report["best_quality_candidate"]["encoded_bytes_vs_source"], 1000)

    def test_rejects_empty_candidates_and_invalid_source_bytes(self):
        from aggregate_kimi_weight_samples import summarize_codec_economics
        with self.assertRaisesRegex(SampleAggregateError, "at least one"):
            summarize_codec_economics([], holdout_source_mxfp4_bytes=100)
        with self.assertRaisesRegex(SampleAggregateError, "positive"):
            summarize_codec_economics([{}], holdout_source_mxfp4_bytes=0)


class CodecSweepArgumentTests(unittest.TestCase):
    def test_rejects_empty_dictionary_precision_sweep(self):
        from aggregate_kimi_weight_samples import aggregate_samples
        with self.assertRaisesRegex(SampleAggregateError, "dictionary_precisions"):
            aggregate_samples(Path("missing-plan.json"), [], output_path=Path("out.json"), dictionary_precisions=())

    def test_rejects_residual_keep_above_atom_dimension(self):
        from aggregate_kimi_weight_samples import aggregate_samples
        with self.assertRaisesRegex(SampleAggregateError, "residual_keeps"):
            aggregate_samples(Path("missing-plan.json"), [], output_path=Path("out.json"), residual_keeps=(33,))

    def test_rejects_term_count_outside_supported_range(self):
        from aggregate_kimi_weight_samples import aggregate_samples
        with self.assertRaisesRegex(SampleAggregateError, "term_counts"):
            aggregate_samples(Path("missing-plan.json"), [], output_path=Path("out.json"), term_counts=(65,))

    def test_rejects_unsupported_dense_residual_bits(self):
        from aggregate_kimi_weight_samples import aggregate_samples
        with self.assertRaisesRegex(SampleAggregateError, "dense_residual_bits"):
            aggregate_samples(Path("missing-plan.json"), [], output_path=Path("out.json"), dense_residual_bits=(5,))

    def test_rejects_invalid_residual_training_term_count(self):
        from aggregate_kimi_weight_samples import aggregate_samples
        with self.assertRaisesRegex(SampleAggregateError, "residual_training_terms"):
            aggregate_samples(Path("missing-plan.json"), [], output_path=Path("out.json"), residual_training_terms=1)


if __name__=="__main__":
    unittest.main()
