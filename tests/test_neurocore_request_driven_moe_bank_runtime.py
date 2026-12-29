import unittest

from neurocore_request_driven_moe_bank_runtime import select_expert_projection_records


def tensor(expert, projection, storage="mxfp4_packed"):
    key = f"layers.1.experts.{expert}.{projection}.weight_packed"
    scale_key = f"layers.1.experts.{expert}.{projection}.weight_scale"
    return {
        "tensor_key": key,
        "paired_tensor_key": scale_key,
        "expert_index": expert,
        "role": "routed_expert",
        "storage_kind": storage,
    }


def scale(expert, projection):
    key = f"layers.1.experts.{expert}.{projection}.weight_packed"
    scale_key = f"layers.1.experts.{expert}.{projection}.weight_scale"
    return {
        "tensor_key": scale_key,
        "paired_tensor_key": key,
        "expert_index": expert,
        "role": "routed_expert",
        "storage_kind": "mxfp4_e8m0_scale",
    }


def complete_plan(experts=(1, 17), projections=("w1", "w2", "w3")):
    rows = []
    for expert in experts:
        for projection in projections:
            rows.extend((tensor(expert, projection), scale(expert, projection)))
    return {"active_expert_ids": list(experts), "records": rows}


class RequestDrivenMoeBankTests(unittest.TestCase):
    def test_selects_all_three_projections_for_requested_experts(self):
        selected = select_expert_projection_records(complete_plan())
        self.assertEqual(len(selected), 6)
        self.assertEqual(
            {(r["expert_index"], r["tensor_key"].split(".")[-2]) for r in selected},
            {(e, p) for e in (1, 17) for p in ("w1", "w2", "w3")},
        )

    def test_rejects_non_requested_expert_records(self):
        plan = complete_plan(experts=(1,))
        plan["records"].extend((tensor(2, "w1"), scale(2, "w1")))
        with self.assertRaisesRegex(ValueError, "non-requested"):
            select_expert_projection_records(plan)

    def test_rejects_missing_projection(self):
        plan = complete_plan(experts=(1,), projections=("w1", "w2"))
        with self.assertRaisesRegex(ValueError, "W3"):
            select_expert_projection_records(plan, ("w1", "w2", "w3"))

    def test_rejects_missing_scale_pair(self):
        plan = complete_plan(experts=(1,), projections=("w1",))
        plan["records"] = [r for r in plan["records"] if not r["tensor_key"].endswith("weight_scale")]
        with self.assertRaisesRegex(ValueError, "scale is absent"):
            select_expert_projection_records(plan, ("w1",))

    def test_rejects_non_reciprocal_scale_pair(self):
        plan = complete_plan(experts=(1,), projections=("w1",))
        plan["records"][1]["paired_tensor_key"] = "wrong.key"
        with self.assertRaisesRegex(ValueError, "not reciprocal"):
            select_expert_projection_records(plan, ("w1",))

    def test_rejects_duplicate_or_unknown_projection_requests(self):
        plan = complete_plan(experts=(1,))
        with self.assertRaisesRegex(ValueError, "unique"):
            select_expert_projection_records(plan, ("w1", "w1"))
        with self.assertRaisesRegex(ValueError, "W1/W2/W3"):
            select_expert_projection_records(plan, ("w4",))


if __name__ == "__main__":
    unittest.main(verbosity=2)
