import tempfile, unittest, json
from pathlib import Path
from validate_reasoning_dataset import validate_dataset, read_jsonl, _validate_rows

DATA=Path(__file__).parent/"reasoning_sft_candidate_v2"

class ReasoningDatasetValidationTests(unittest.TestCase):
 def test_candidate_passes_all_deterministic_gates(self):
  report=validate_dataset(DATA)
  self.assertEqual(report["train_rows"],40)
  self.assertEqual(report["validation_rows"],20)
  self.assertEqual(report["train_scenarios"],20)
  self.assertEqual(report["validation_scenarios"],10)
  self.assertFalse(report["training_authorized"])
  self.assertTrue(report["human_review_required"])

 def test_train_and_validation_scenarios_are_disjoint(self):
  train=read_jsonl(DATA/"train.jsonl")
  val=read_jsonl(DATA/"validation.jsonl")
  self.assertFalse({r["scenario_id"] for r in train}&{r["scenario_id"] for r in val})

 def test_bad_expected_point_is_rejected(self):
  rows=read_jsonl(DATA/"train.jsonl")[:2]
  rows[0]["expected_points"]=["THIS-ANCHOR-IS-NOT-IN-RESPONSE"]
  with self.assertRaisesRegex(ValueError,"misses expected points"):
   _validate_rows(rows,"test")

 def test_one_language_pair_missing_is_rejected(self):
  rows=read_jsonl(DATA/"train.jsonl")[:1]
  with self.assertRaisesRegex(ValueError,"exactly one Hindi and one English"):
   _validate_rows(rows,"test")

 def test_pii_like_phone_is_rejected(self):
  rows=read_jsonl(DATA/"train.jsonl")[:2]
  rows[0]["response"] += " Contact 9876543210."
  with self.assertRaisesRegex(ValueError,"PII-like pattern"):
   _validate_rows(rows,"test")


 def test_audited_training_examples_show_required_reasoning_steps(self):
  rows={r["id"]:r for r in read_jsonl(DATA/"train.jsonl")}
  quadratic=rows["tr_tr07_quadratic_hi"]["response"]
  self.assertIn("2² − 5×2 + 6 = 4 − 10 + 6 = 0",quadratic)
  self.assertIn("3² − 5×3 + 6 = 9 − 15 + 6 = 0",quadratic)
  audit=rows["tr_tr20_water_audit_en"]["response"]
  self.assertIn("seven-day baseline",audit)
  self.assertIn("days 8–30",audit)
  self.assertIn("per person per day",audit)
  audit_hi=rows["tr_tr20_water_audit_hi"]["response"]
  self.assertIn("दिन 1–7",audit_hi)
  self.assertIn("दिन 8–30",audit_hi)

if __name__=="__main__": unittest.main()
