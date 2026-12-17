import unittest
from pathlib import Path
from validate_reasoning_dataset import validate_dataset

class CandidateDryrunPrerequisiteTests(unittest.TestCase):
    def test_candidate_static_quality_is_ready_but_not_authorized(self):
        root=Path(__file__).parent/"reasoning_sft_candidate_v2"
        report=validate_dataset(root)
        self.assertEqual(report["train_rows"],40)
        self.assertEqual(report["validation_rows"],20)
        self.assertTrue(report["human_review_required"])
        self.assertFalse(report["training_authorized"])

if __name__=="__main__":
    unittest.main()
