import json
import tempfile
import unittest
from pathlib import Path
from validate_candidate import validate

class CandidateValidationTests(unittest.TestCase):
    def make_root(self, root):
        train_rows=[
          {"prompt":"प्रश्न एक","response":"उत्तर एक"},
          {"prompt":"Question one","response":"Answer one"}
        ]
        validation_rows=[
          {"prompt":"प्रश्न दो","response":"उत्तर दो"},
          {"prompt":"Question two","response":"Answer two"}
        ]
        (root/"train.jsonl").write_text("".join(json.dumps(x,ensure_ascii=False)+"\\n" for x in train_rows),encoding="utf-8")
        (root/"validation.jsonl").write_text("".join(json.dumps(x,ensure_ascii=False)+"\\n" for x in validation_rows),encoding="utf-8")
        manifest={"status":"PENDING_INDEPENDENT_HUMAN_REVIEW","training_performed":False,"optimizer_steps":0,
          "permissions":{"training_approved":False,"internal_training_allowed":False,"commercial_training_allowed":False,"public_redistribution_allowed":False},
          "expected_counts":{"train":2,"validation":2},
          "expected_language_counts":{"train":{"hi":1,"en":1},"validation":{"hi":1,"en":1}}}
        (root/"manifest.json").write_text(json.dumps(manifest),encoding="utf-8")
        families={"status":"PENDING_INDEPENDENT_HUMAN_REVIEW","human_verified":False,
          "splits":{"train":[{"pair_id":"TRAIN-001","family_id":"FAMILY-A","label":"Train scenario","rows":[1,2]}],
                    "validation":[{"pair_id":"VAL-001","family_id":"FAMILY-B","label":"Validation scenario","rows":[1,2]}]}}
        (root/"scenario_families.json").write_text(json.dumps(families),encoding="utf-8")

    def test_candidate_passes_without_authorizing_training(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); self.make_root(root); result=validate(root)
            self.assertEqual(result["status"],"STRUCTURE_AND_PATTERN_CHECKS_PASSED_PENDING_HUMAN_REVIEW")
            self.assertFalse(result["training_performed"])
            self.assertEqual(result["training_approval"],"DENIED_PENDING_REVIEW")

    def test_prompt_leakage_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); self.make_root(root)
            (root/"validation.jsonl").write_text((root/"train.jsonl").read_text(),encoding="utf-8")
            with self.assertRaisesRegex(ValueError,"leakage"): validate(root)

    def test_possible_phone_pattern_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); self.make_root(root)
            (root/"train.jsonl").write_text(json.dumps({"prompt":"Call 9876543210","response":"No"})+"\n",encoding="utf-8")
            with self.assertRaisesRegex(ValueError,"personal-data"): validate(root)

    def test_training_permission_must_remain_false(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); self.make_root(root)
            m=json.loads((root/"manifest.json").read_text()); m["permissions"]["internal_training_allowed"]=True
            (root/"manifest.json").write_text(json.dumps(m),encoding="utf-8")
            with self.assertRaisesRegex(ValueError,"permissions"): validate(root)

    def test_language_counts_must_match_manifest(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); self.make_root(root)
            m=json.loads((root/"manifest.json").read_text())
            m["expected_language_counts"]["train"]={"hi":0,"en":1}
            (root/"manifest.json").write_text(json.dumps(m),encoding="utf-8")
            with self.assertRaisesRegex(ValueError,"language counts"): validate(root)

    def test_prompt_and_response_language_scripts_must_match(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); self.make_root(root)
            (root/"train.jsonl").write_text(json.dumps({"prompt":"प्रश्न एक","response":"An English answer"})+"\n",encoding="utf-8")
            with self.assertRaisesRegex(ValueError,"language-script mismatch"): validate(root)

    def test_scenario_family_overlap_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); self.make_root(root)
            p=root/"scenario_families.json"; families=json.loads(p.read_text())
            families["splits"]["validation"][0]["family_id"]="FAMILY-A"
            p.write_text(json.dumps(families),encoding="utf-8")
            with self.assertRaisesRegex(ValueError,"scenario-family overlap"): validate(root)

    def test_scenario_family_coverage_required(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); self.make_root(root)
            p=root/"scenario_families.json"; families=json.loads(p.read_text())
            families["splits"]["validation"]=[]
            p.write_text(json.dumps(families),encoding="utf-8")
            with self.assertRaisesRegex(ValueError,"entry count"): validate(root)

    def test_scenario_family_review_must_remain_pending(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); self.make_root(root)
            p=root/"scenario_families.json"; families=json.loads(p.read_text())
            families["human_verified"]=True
            p.write_text(json.dumps(families),encoding="utf-8")
            with self.assertRaisesRegex(ValueError,"pending independent human review"): validate(root)

if __name__=="__main__":
    unittest.main(verbosity=2)
