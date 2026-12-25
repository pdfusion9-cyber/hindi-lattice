import unittest

from estimate_full_model_map_budget import estimate_budget


class FullModelMapBudgetTests(unittest.TestCase):
    def test_kimi_inventory_10k_and_1gb_budget(self):
        report = estimate_budget(
            2_780_110_363_392,
            1_561_217_377_280,
            497_340,
            atom_dim=32,
            atom_count=256,
            terms=1,
        )
        self.assertEqual(report["tile_reference_pressure"]["tile_count"], 86_878_448_856)
        self.assertEqual(
            report["targets"]["target_archive_bytes"], 156_121_738
        )
        self.assertEqual(
            report["tile_reference_pressure"]["atom_id_stream_bytes_before_secondary_compression"],
            46_994_549_976,
        )
        self.assertGreater(
            report["tile_reference_pressure"]["id_stream_to_10k_target_factor"], 300
        )
        self.assertEqual(report["status"], "BUDGET_ESTIMATE_NOT_COMPRESSION_RESULT")

    def test_manifest_cannot_exceed_target_budget(self):
        report = estimate_budget(
            1000, 2000, 4, atom_dim=32, manifest_bytes=2
        )
        self.assertEqual(report["targets"]["target_archive_bytes"], 1)
        self.assertTrue(report["targets"]["target_infeasible_for_manifest_alone"])
        self.assertEqual(report["targets"]["bytes_left_after_manifest_for_10k_target"], -1)

    def test_rejects_invalid_inventory(self):
        with self.assertRaises(ValueError):
            estimate_budget(0, 100, 1)


if __name__ == "__main__":
    unittest.main()
