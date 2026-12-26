"""Tests for grouped residual scale codec and 15-configuration sweep."""
from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np

from canonical_subatom_factorization import (
    SubAtomCodecError,
    _codebook_digest,
    decode_subatom_tiles,
    encode_subatom_tiles,
    fit_subatom_model,
    save_model,
)
from canonical_subatom_group_sweep import (
    RESIDUAL_WIDTHS,
    SCALE_GROUP_SIZES,
    SubAtomGroupSweepError,
    aggregate_group_sweep_reports,
    encode_group_sweep_worker,
    merge_group_sweep_artifacts,
)


class CanonicalSubAtomGroupSweepTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(20261226)
        cls.training = rng.normal(0.0, 0.025, size=(128, 32)).astype(np.float32)
        cls.dictionary, cls.coefficient_codebook, cls.model_meta = fit_subatom_model(
            cls.training,
            subatom_dim=8,
            dictionary_size=16,
            coefficient_codebook_size=16,
            iterations=3,
            seed=20261226,
        )

    def test_versioned_groupwise_streams_roundtrip_for_32_16_and_8(self):
        rng = np.random.default_rng(51)
        tiles = rng.normal(0.0, 0.025, size=(48, 32)).astype(np.float32)
        tiles[0, 0] *= 20.0
        for group_size in SCALE_GROUP_SIZES:
            stream, metrics = encode_subatom_tiles(
                tiles,
                self.dictionary,
                self.coefficient_codebook,
                residual_bits=4,
                residual_scale_group_size=group_size,
            )
            decoded = decode_subatom_tiles(stream)
            self.assertEqual(decoded.shape, tiles.shape)
            self.assertTrue(np.isfinite(decoded).all())
            self.assertEqual(metrics["residual_scale_group_size"], group_size)
            self.assertEqual(
                metrics["residual_scale_groups_per_tile"], tiles.shape[1] // group_size
            )
            self.assertEqual(stream[4], 1 if group_size == 32 else 2)

    def test_more_local_scales_do_not_increase_error_for_fixed_width(self):
        rng = np.random.default_rng(72)
        tiles = rng.normal(0.0, 0.02, size=(96, 32)).astype(np.float32)
        tiles[0, 0] = 1.25
        errors = {}
        for group_size in SCALE_GROUP_SIZES:
            _, report = encode_subatom_tiles(
                tiles,
                self.dictionary,
                self.coefficient_codebook,
                residual_bits=3,
                residual_scale_group_size=group_size,
            )
            errors[group_size] = report["relative_rmse"]
        self.assertLessEqual(errors[16], errors[32] + 1e-6)
        self.assertLessEqual(errors[8], errors[32] + 1e-6)

    def test_decoder_rejects_invalid_group_count(self):
        rng = np.random.default_rng(5)
        tiles = rng.normal(0.0, 0.02, size=(16, 32)).astype(np.float32)
        stream, _ = encode_subatom_tiles(
            tiles, self.dictionary, self.coefficient_codebook,
            residual_bits=3, residual_scale_group_size=8,
        )
        corrupted = bytearray(stream)
        # Header byte 19 is the v2 scale-group count.
        corrupted[19] = 3  # 32 is not divisible by 3.
        with self.assertRaises(SubAtomCodecError):
            decode_subatom_tiles(bytes(corrupted))

    def test_group_sweep_worker_artifacts_and_global_merge(self):
        rng = np.random.default_rng(91)
        sample_tiles = [
            rng.normal(0.0, 0.025, size=(24, 32)).astype(np.float32),
            rng.normal(0.0, 0.025, size=(24, 32)).astype(np.float32),
        ]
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

            for worker_id, tiles in enumerate(sample_tiles):
                raw = tiles.astype("<f4").tobytes(order="C")
                record = {
                    "decoded_offset": 0,
                    "decoded_bytes": len(raw),
                    "decoded_sha256": hashlib.sha256(raw).hexdigest(),
                }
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
                    "records": [record],
                }
                sample_path = root / f"sample-worker-{worker_id}.zip"
                with zipfile.ZipFile(sample_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                    archive.writestr("manifest.json", json.dumps(manifest))
                    archive.writestr("decoded_samples.f32", raw)

                output_path = root / f"subatom-group-sweep-worker-{worker_id}.zip"
                result = encode_group_sweep_worker(
                    sample_path, model_path, output_path, expected_worker_id=worker_id
                )
                self.assertEqual(result["configuration_count"], 15)
                self.assertEqual(
                    set(result["variants"]),
                    {
                        f"rb{bits}_g{group}"
                        for group in SCALE_GROUP_SIZES
                        for bits in RESIDUAL_WIDTHS
                    },
                )

            report_path = root / "global-group-sweep-report.json"
            merged = merge_group_sweep_artifacts(root, report_path, expected_workers=2)
            self.assertEqual(
                merged["status"], "VALID_GLOBAL_15_CONFIGURATION_GROUPED_SCALE_SWEEP"
            )
            self.assertEqual(merged["worker_ids"], [0, 1])
            self.assertEqual(merged["configuration_count"], 15)
            self.assertGreaterEqual(len(merged["pareto_frontier"]), 1)
            self.assertLessEqual(len(merged["pareto_frontier"]), 15)
            self.assertTrue(merged["shared_global_model_charged_once"])
            self.assertFalse(merged["ten_thousand_x_goal_proven"])
            saved = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(saved["global_codebook_sha256"], metadata["global_codebook_sha256"])

    def test_global_aggregate_rejects_missing_workers(self):
        report = {
            "schema": "neurocore.subatom_group_sweep_worker.v1",
            "status": "ALL_GROUPED_SCALE_CONFIGURATIONS_ENCODED_AND_DECODED",
            "worker_id": 0,
            "worker_count": 2,
            "model_id": "m",
            "revision": "r",
            "plan_sha256": "e" * 64,
            "global_codebook_sha256": "f" * 64,
            "global_model_bytes": 100,
            "source_mxfp4_bytes": 10,
            "decoded_fp32_bytes": 20,
            "sample_task_count": 1,
            "variants": {
                f"rb{bits}_g{group}": {"raw_stream_bytes": 4, "compressed_stream_bytes": 3,
                    "squared_error_sum": 1.0, "signal_energy_sum": 5.0,
                    "tile_count": 1, "residual_scale_groups_per_tile": 32 // group,
                    "residual_scale_bytes": 2}
                for group in SCALE_GROUP_SIZES for bits in RESIDUAL_WIDTHS
            },
        }
        with self.assertRaises(SubAtomGroupSweepError):
            aggregate_group_sweep_reports([report], expected_workers=2)


if __name__ == "__main__":
    unittest.main()
