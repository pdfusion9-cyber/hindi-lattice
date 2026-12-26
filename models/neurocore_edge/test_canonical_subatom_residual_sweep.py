"""Tests for the five-width shared sub-atom residual sweep."""
from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from canonical_subatom_factorization import (
    _codebook_digest,
    fit_subatom_model,
    save_model,
)
from canonical_subatom_residual_sweep import (
    RESIDUAL_WIDTHS,
    SubAtomSweepError,
    aggregate_sweep_reports,
    encode_sweep,
    merge_command,
    worker_command,
)
from canonical_subatom_factorization import decode_subatom_tiles


class CanonicalSubAtomResidualSweepTests(unittest.TestCase):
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

    def test_all_five_widths_encode_and_decode_same_tiles(self):
        rng = np.random.default_rng(7)
        tiles = rng.normal(0.0, 0.03, size=(48, 32)).astype(np.float32)
        variants, streams = encode_sweep(
            tiles, self.dictionary, self.coefficient_codebook
        )
        self.assertEqual(tuple(sorted(variants, key=int)), tuple(str(x) for x in RESIDUAL_WIDTHS))
        self.assertEqual(set(streams), set(variants))
        for bits in RESIDUAL_WIDTHS:
            decoded = decode_subatom_tiles(__import__("zlib").decompress(streams[str(bits)]))
            self.assertEqual(decoded.shape, tiles.shape)
            self.assertTrue(np.isfinite(decoded).all())
            self.assertEqual(variants[str(bits)]["tile_count"], len(tiles))
            self.assertGreater(variants[str(bits)]["compressed_stream_bytes"], 0)

    def test_aggregate_requires_all_unique_workers_and_all_widths(self):
        rng = np.random.default_rng(13)
        tiles = rng.normal(0.0, 0.02, size=(24, 32)).astype(np.float32)
        variants, streams = encode_sweep(
            tiles, self.dictionary, self.coefficient_codebook
        )
        report = {
            "worker_id": 0,
            "worker_count": 2,
            "model_id": "synthetic-model",
            "revision": "synthetic-revision",
            "plan_sha256": "a" * 64,
            "global_codebook_sha256": "b" * 64,
            "global_model_bytes": 2048,
            "sample_task_count": 1,
            "source_mxfp4_bytes": 4096,
            "decoded_fp32_bytes": int(tiles.nbytes),
            "variants": variants,
        }
        second = dict(report)
        second["worker_id"] = 1
        merged = aggregate_sweep_reports([report, second], expected_workers=2)
        self.assertEqual(merged["worker_count"], 2)
        self.assertEqual(set(merged["variants"]), {str(x) for x in RESIDUAL_WIDTHS})
        self.assertTrue(all(x["all_roundtrips_validated"] for x in merged["variants"].values()))
        self.assertFalse(merged["ten_thousand_x_goal_proven"])

        with self.assertRaises(SubAtomSweepError):
            aggregate_sweep_reports([report], expected_workers=2)
        duplicate = dict(second)
        duplicate["worker_id"] = 0
        with self.assertRaises(SubAtomSweepError):
            aggregate_sweep_reports([report, duplicate], expected_workers=2)

    def test_worker_artifacts_and_global_merge_end_to_end(self):
        rng = np.random.default_rng(91)
        sample_tiles = [
            rng.normal(0.0, 0.025, size=(32, 32)).astype(np.float32),
            rng.normal(0.0, 0.025, size=(32, 32)).astype(np.float32),
        ]
        model_path = None
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model_path = root / "global-model.npz"
            metadata = dict(self.model_meta)
            metadata.update({
                "model_id": "synthetic-model",
                "revision": "synthetic-revision",
                "plan_sha256": "c" * 64,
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
                    "plan_sha256": "c" * 64,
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

                output_path = root / f"subatom-sweep-worker-{worker_id}.zip"
                worker_result = worker_command(SimpleNamespace(
                    input_zip=sample_path,
                    model=model_path,
                    output=output_path,
                ))
                self.assertEqual(worker_result["status"], "SUBATOM_RESIDUAL_SWEEP_ENCODED")
                self.assertEqual(tuple(worker_result["variants"].keys()), tuple(str(x) for x in RESIDUAL_WIDTHS))
                self.assertTrue(output_path.is_file())

            report_path = root / "global-sweep-report.json"
            merged = merge_command(SimpleNamespace(
                shards_dir=root,
                output=report_path,
                expected_workers=2,
            ))
            self.assertEqual(merged["status"], "VALID_GLOBAL_SUBATOM_RESIDUAL_SWEEP")
            self.assertEqual(merged["worker_ids"], [0, 1])
            self.assertEqual(len(merged["variants"]), 5)
            self.assertTrue(report_path.is_file())
            saved = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(saved["global_codebook_sha256"], metadata["global_codebook_sha256"])


if __name__ == "__main__":
    unittest.main()
