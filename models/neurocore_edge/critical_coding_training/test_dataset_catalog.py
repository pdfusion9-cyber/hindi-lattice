import json
import unittest
from pathlib import Path
from validate_dataset_catalog import validate_catalog

ROOT=Path(__file__).resolve().parent

class DatasetCatalogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog=json.loads((ROOT/"dataset_catalog_15.json").read_text(encoding="utf-8"))

    def test_exactly_fifteen_unique_sources(self):
        result=validate_catalog(self.catalog)
        self.assertEqual(result["dataset_count"],15)
        ids=[row["id"] for row in self.catalog["datasets"]]
        self.assertEqual(len(ids),len(set(ids)))

    def test_eval_and_quarantine_never_train(self):
        for row in self.catalog["datasets"]:
            if row["role"]=="evaluation":
                self.assertEqual(row["max_rows"],0)
                self.assertEqual(row["training_status"],"held_out_evaluation_only")
            elif row["role"]=="quarantine":
                self.assertEqual(row["max_rows"],0)
                self.assertTrue(row["training_status"].startswith("blocked_"))

    def test_no_commercial_or_production_approval(self):
        result=validate_catalog(self.catalog)
        self.assertFalse(result["commercial_training_allowed"])
        self.assertFalse(result["production_merge_allowed"])
        self.assertFalse(result["public_redistribution_allowed"])

    def test_unknown_license_fails_closed(self):
        bad=json.loads(json.dumps(self.catalog))
        bad["license_policy"]["unknown_license_action"]="allow"
        with self.assertRaises(PermissionError):
            validate_catalog(bad)

    def test_benchmark_split_cannot_be_training(self):
        bad=json.loads(json.dumps(self.catalog))
        bad["datasets"][0]["split"]="test"
        with self.assertRaises(PermissionError):
            validate_catalog(bad)

if __name__=="__main__":
    unittest.main()
