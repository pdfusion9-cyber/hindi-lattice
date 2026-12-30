#!/usr/bin/env python3
import json, os, tempfile, unittest
from pathlib import Path
from neurocore_kimi_moe_aligned_sample_plan import build_plan, align_w1_w3

class AlignmentTests(unittest.TestCase):
    def test_w1_w3_same_rows_and_scale_rows(self):
        base={"packed_shape":[3072,1792],"scale_shape":[3072,112],"rows":4,"layer_index":1,"expert_index":511,"packed_row_bytes":1792,"scale_row_bytes":112,"packed_shard_size_bytes":10000000,"scale_shard_size_bytes":10000000}
        w1={**base,"projection":"w1","row_start":525,"packed_range_start":500000+525*1792,"packed_range_end":500000+529*1792-1,"scale_range_start":200000+525*112,"scale_range_end":200000+529*112-1}
        w3={**base,"projection":"w3","row_start":533,"packed_range_start":700000+533*1792,"packed_range_end":700000+537*1792-1,"scale_range_start":400000+533*112,"scale_range_end":400000+537*112-1}
        a,b=align_w1_w3(w1,w3)
        self.assertEqual(a["row_start"],b["row_start"])
        self.assertEqual(a["packed_range_start"],500000+a["row_start"]*1792)
        self.assertEqual(b["packed_range_start"],700000+b["row_start"]*1792)
        self.assertEqual(a["scale_range_start"],200000+a["row_start"]*112)
        self.assertEqual(b["scale_range_start"],400000+b["row_start"]*112)

    def test_plan_has_router_rows_and_aligned_experts(self):
        source=Path(os.environ.get("NEUROCORE_SOURCE_PLAN", "/mnt/data/kimi-family-plan.json"))
        if not source.exists(): self.skipTest("local source plan unavailable")
        with tempfile.TemporaryDirectory() as tmp:
            plan=build_plan(source,Path(tmp)/"plan.json",layer=1)
            self.assertEqual(plan["task_count"],36)
            self.assertEqual(plan["candidate_expert_ids"],[0,128,256,384,511,639,767,895])
            byid={t["task_id"]:t for t in plan["tasks"]}
            for e in plan["candidate_expert_ids"]:
                w1=byid[f"M:L001-E{e:03d}-w1"];w3=byid[f"M:L001-E{e:03d}-w3"]
                self.assertEqual(w1["row_start"],w3["row_start"])
                self.assertEqual(w1["rows"],w3["rows"])
            self.assertEqual(plan["scope"]["all_896_experts_sampled"],False)
            self.assertEqual(plan["scope"]["runtime_requires_source_checkpoint"],False)

if __name__=="__main__": unittest.main()
