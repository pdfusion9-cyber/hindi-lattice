import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file

from audit_weight_drift import audit_weight_drift, compare_tensor


class WeightDriftAuditTests(unittest.TestCase):
    def test_identical_tensor_has_zero_drift(self):
        x = torch.tensor([[1.0, -2.0], [0.5, 4.0]])
        result = compare_tensor(x, x.clone())
        self.assertEqual(result["changed_elements"], 0)
        self.assertEqual(result["delta_rms"], 0.0)
        self.assertAlmostEqual(result["cosine_similarity"], 1.0)

    def test_changed_tensor_reports_fraction_and_rms(self):
        a = torch.tensor([1.0, 2.0, 3.0])
        b = torch.tensor([1.0, 2.5, 2.0])
        result = compare_tensor(a, b, chunk_elements=2)
        self.assertEqual(result["changed_elements"], 2)
        self.assertAlmostEqual(result["changed_fraction"], 2 / 3)
        self.assertGreater(result["delta_rms"], 0.0)
        self.assertGreater(result["max_absolute_delta"], 0.9)

    def test_directory_audit_reports_per_layer_and_global_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base, pilot = root / "base", root / "pilot"
            base.mkdir(); pilot.mkdir()
            save_file({
                "model.layers.0.weight": torch.ones(2, 2),
                "model.embed_tokens.weight": torch.ones(2, 2),
            }, str(base / "model.safetensors"))
            save_file({
                "model.layers.0.weight": torch.tensor([[1., 1.], [1., 2.]]),
                "model.embed_tokens.weight": torch.ones(2, 2),
            }, str(pilot / "model.safetensors"))
            report = audit_weight_drift(base, pilot)
            self.assertTrue(report["tensor_key_sets_identical"])
            self.assertEqual(report["tensor_count"], 2)
            self.assertEqual(report["changed_parameters"], 1)
            self.assertIn("layer_00", report["per_layer"])
            self.assertGreater(report["global_relative_rms_delta"], 0.0)

    def test_key_mismatch_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base, pilot = root / "base", root / "pilot"
            base.mkdir(); pilot.mkdir()
            save_file({"left.weight": torch.ones(2)}, str(base / "model.safetensors"))
            save_file({"right.weight": torch.ones(2)}, str(pilot / "model.safetensors"))
            with self.assertRaises(ValueError):
                audit_weight_drift(base, pilot)


if __name__ == "__main__":
    unittest.main()
