import unittest
from prepare_15runner_shard import SOURCES, WORKER_COUNT, normalize_record, normalize_license, stable_bucket

class ShardTests(unittest.TestCase):
    def test_assignment_covers_five_sources_three_partitions(self):
        assignments={(i%len(SOURCES),i//len(SOURCES)) for i in range(WORKER_COUNT)}
        self.assertEqual(len(assignments),15)
        self.assertEqual({x[0] for x in assignments},set(range(5)))
        self.assertEqual({x[1] for x in assignments},{0,1,2})

    def test_swe_hero_requires_allowlisted_row_license(self):
        row={"license":"GPL-3.0","trajectory":[{"role":"user","content":"Fix parser failure safely."}],"model_patch":"diff --git a/x.py b/x.py\n+pass","trajectory_id":"x"}
        self.assertIsNone(normalize_record("nvidia/SWE-Hero-openhands-trajectories",row))

    def test_swe_rebench_license_filter(self):
        row={"instance_id":"i1","problem_statement":"Fix the parser crash on an empty config file.","patch":"diff --git a/x.py b/x.py\n+return None","language":"Python","license":"MIT"}
        self.assertIsNotNone(normalize_record("nebius/SWE-rebench-V2",row))
        self.assertIsNone(normalize_record("nebius/SWE-rebench-V2",{**row,"license":"NOASSERTION"}))

    def test_opencode_quality_gate(self):
        row={"id":"ok","input":"Implement a safe bounded queue with clear semantics.","output":"class Queue:\n    pass\n","average_test_score":1.0,"tests_execution_status":"[\"pass\",\"pass\"]"}
        self.assertIsNotNone(normalize_record("nvidia/OpenCodeInstruct",row))
        self.assertIsNone(normalize_record("nvidia/OpenCodeInstruct",{**row,"tests_execution_status":"[\"pass\",\"fail\"]"}))
        self.assertIsNone(normalize_record("nvidia/OpenCodeInstruct",{**row,"average_test_score":0.2}))

    def test_secret_filter(self):
        row={"id":"secret","query":"Explain a configuration bug and safe fix.","response":"Do not expose AKIAABCDEFGHIJKLMNOP in examples."}
        self.assertIsNone(normalize_record("fxmeng/CodeFeedback-Python105K",row))

    def test_bucket_is_stable_and_license_normalization(self):
        self.assertEqual(stable_bucket("x",3),stable_bucket("x",3))
        self.assertEqual(normalize_license("Apache-2.0"),"apache-2.0")

if __name__=="__main__": unittest.main(verbosity=2)
