"""Tests for NeuroCore sparse outlier residual codec and merge validation."""
from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np

from canonical_subatom_factorization import (
    _codebook_digest,
    fit_subatom_model,
    save_model,
)
from canonical_sparse_outlier_codec import (
    SparseOutlierCodecError,
    SCALE_PERCENTILES,
    SCALE_GROUP_SIZES,
    RESIDUAL_WIDTHS,
    _decode_delta_indices,
    _encode_delta_indices,
    aggregate_sparse_outlier_reports,
    decode_sparse_outlier_stream,
    encode_sparse_outlier_stream,
    encode_sparse_outlier_worker,
    merge_sparse_outlier_artifacts,
)


class SparseOutlierCodecTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(20261226)
        cls.training = rng.normal(0.0, 0.025, size=(128, 32)).astype(np.float32)
        cls.dictionary, cls.coefficient_codebook, cls.model_meta = fit_subatom_model(
            cls.training, subatom_dim=8, dictionary_size=16,
            coefficient_codebook_size=16, iterations=3, seed=20261226,
        )

    def test_delta_varint_roundtrip_sorted_indices(self):
        indices = np.array([0, 1, 127, 128, 8192, 100000], dtype=np.int64)
        payload = _encode_delta_indices(indices)
        np.testing.assert_array_equal(
            _decode_delta_indices(payload, len(indices), 100001), indices
        )

    def test_delta_varint_rejects_unsorted_and_out_of_range(self):
        with self.assertRaises(SparseOutlierCodecError):
            _encode_delta_indices(np.array([3, 2], dtype=np.int64))
        payload = _encode_delta_indices(np.array([10], dtype=np.int64))
        with self.assertRaises(SparseOutlierCodecError):
            _decode_delta_indices(payload, 1, 10)

    def test_sparse_correction_reduces_rmse_and_roundtrips(self):
        rng = np.random.default_rng(14)
        tiles = rng.normal(0.0, 0.025, size=(64, 32)).astype(np.float32)
        tiles[0, 0] = 1.2
        tiles[1, 17] = -0.9
        from canonical_subatom_factorization import encode_subatom_tiles
        base, base_meta = encode_subatom_tiles(
            tiles, self.dictionary, self.coefficient_codebook,
            residual_bits=2, residual_scale_group_size=8,
            residual_scale_percentile=70.0,
        )
        stream, metrics = encode_sparse_outlier_stream(tiles, base, 0.30)
        restored = decode_sparse_outlier_stream(stream)
        self.assertEqual(restored.shape, tiles.shape)
        self.assertTrue(np.isfinite(restored).all())
        self.assertLessEqual(metrics["relative_rmse"], base_meta["relative_rmse"] + 1e-6)
        self.assertEqual(metrics["outlier_count"], int(np.ceil(tiles.size * 0.30)))
        self.assertGreater(metrics["encoded_stream_bytes"], 0)

    def test_sparse_decoder_rejects_truncated_header(self):
        with self.assertRaises(SparseOutlierCodecError):
            decode_sparse_outlier_stream(b"NCSO")

    def test_worker_and_global_merge_with_two_synthetic_workers(self):
        rng = np.random.default_rng(91)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model_path = root / "global-model.npz"
            metadata = dict(self.model_meta)
            metadata.update({
                "model_id": "synthetic-model",
                "revision": "synthetic-revision",
                "plan_sha256": "d" * 64,
            })
            metadata["global_codebook_sha256"] = _codebook_digest(
                self.dictionary, self.coefficient_codebook
            )
            save_model(model_path, self.dictionary, self.coefficient_codebook, metadata)
            for worker_id in range(2):
                tiles = rng.normal(0.0, 0.025, size=(24, 32)).astype(np.float32)
                raw = tiles.astype("<f4").tobytes(order="C")
                manifest = {
                    "schema": "neurocore.kimi.decoded_weight_sample_shard.v1",
                    "status": "REAL_MXFP4_WEIGHT_SAMPLES_DECODED",
                    "model_id": "synthetic-model",
                    "revision": "synthetic-revision",
                    "plan_sha256": "d" * 64,
                    "worker_id": worker_id,
                    "worker_count": 2,
                    "task_count": 1,
                    "source_bytes_fetched": max(1, len(raw) // 2),
                    "decoded_fp32_bytes": len(raw),
                    "records": [{
                        "decoded_offset": 0,
                        "decoded_bytes": len(raw),
                        "decoded_sha256": hashlib.sha256(raw).hexdigest(),
                    }],
                }
                sample = root / f"sample-{worker_id}.zip"
                with zipfile.ZipFile(sample, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                    archive.writestr("manifest.json", json.dumps(manifest))
                    archive.writestr("decoded_samples.f32", raw)
                output = root / f"sparse-outlier-worker-{worker_id}.zip"
                result = encode_sparse_outlier_worker(
                    sample, model_path, output, expected_worker_id=worker_id
                )
                self.assertEqual(result["configuration_count"], len(SCALE_GROUP_SIZES) * len(RESIDUAL_WIDTHS) * len(SCALE_PERCENTILES))
            report_path = root / "global.json"
            archive_path = root / "smallest-sample-bundle.zip"
            merged = merge_sparse_outlier_artifacts(
                root, report_path, model_path, archive_path, expected_workers=2
            )
            self.assertEqual(merged["status"], "VALID_GLOBAL_SPARSE_OUTLIER_SWEEP")
            self.assertEqual(merged["worker_ids"], [0, 1])
            self.assertEqual(merged["configuration_count"], 42)
            self.assertGreaterEqual(len(merged["pareto_frontier"]), 1)
            self.assertLessEqual(len(merged["pareto_frontier"]), 42)
            self.assertFalse(merged["ten_thousand_x_goal_proven"])
            self.assertTrue(merged["sample_bundle_built"])
            smallest = merged["smallest_archive_configuration"]
            self.assertTrue(merged["results"][smallest]["archive_size_is_exact_serialized_zip"])
            self.assertEqual(
                archive_path.stat().st_size,
                merged["results"][smallest]["encoded_plus_shared_model_bytes"],
            )
            with zipfile.ZipFile(archive_path) as bundle:
                names = bundle.namelist()
                self.assertIn("shared/neurocore-global-subatom-model.npz", names)
                self.assertIn("manifest.json", names)
                self.assertEqual(len([name for name in names if name.endswith(".ncso")]), 2)

    def test_global_aggregate_rejects_missing_workers(self):
        with self.assertRaises(SparseOutlierCodecError):
            aggregate_sparse_outlier_reports([], expected_workers=2)


if __name__ == "__main__":
    unittest.main()
