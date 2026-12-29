import unittest

from neurocore_request_driven_layer_runtime import select_w1_expert_records


def row(key, expert, storage, paired=None):
    return {
        "tensor_key": key,
        "expert_index": expert,
        "role": "routed_expert",
        "storage_kind": storage,
        "paired_tensor_key": paired,
    }


class RequestDrivenSelectionTests(unittest.TestCase):
    def test_selects_only_requested_experts_and_verifies_scale_pairs(self):
        e1 = "layers.1.experts.1.w1.weight_packed"
        s1 = "layers.1.experts.1.w1.weight_scale"
        e17 = "layers.1.experts.17.w1.weight_packed"
        s17 = "layers.1.experts.17.w1.weight_scale"
        plan = {
            "active_expert_ids": [1, 17],
            "records": [
                row(e1, 1, "mxfp4_packed", s1),
                row(s1, 1, "mxfp4_e8m0_scale", e1),
                row(e17, 17, "mxfp4_packed", s17),
                row(s17, 17, "mxfp4_e8m0_scale", e17),
            ],
        }
        selected = select_w1_expert_records(plan)
        self.assertEqual([x["expert_index"] for x in selected], [1, 17])
        self.assertEqual({x["tensor_key"] for x in selected}, {e1, e17})

    def test_rejects_non_requested_expert_records(self):
        e1 = "layers.1.experts.1.w1.weight_packed"
        s1 = "layers.1.experts.1.w1.weight_scale"
        e2 = "layers.1.experts.2.w1.weight_packed"
        s2 = "layers.1.experts.2.w1.weight_scale"
        plan = {
            "active_expert_ids": [1],
            "records": [
                row(e1, 1, "mxfp4_packed", s1),
                row(s1, 1, "mxfp4_e8m0_scale", e1),
                row(e2, 2, "mxfp4_packed", s2),
                row(s2, 2, "mxfp4_e8m0_scale", e2),
            ],
        }
        with self.assertRaisesRegex(ValueError, "non-requested"):
            select_w1_expert_records(plan)

    def test_rejects_missing_or_non_reciprocal_scale_pair(self):
        e1 = "layers.1.experts.1.w1.weight_packed"
        s1 = "layers.1.experts.1.w1.weight_scale"
        plan = {
            "active_expert_ids": [1],
            "records": [row(e1, 1, "mxfp4_packed", s1)],
        }
        with self.assertRaisesRegex(ValueError, "scale is absent"):
            select_w1_expert_records(plan)

    def test_requires_exactly_one_w1_per_active_expert(self):
        e1 = "layers.1.experts.1.w1.weight_packed"
        s1 = "layers.1.experts.1.w1.weight_scale"
        plan = {
            "active_expert_ids": [1, 17],
            "records": [
                row(e1, 1, "mxfp4_packed", s1),
                row(s1, 1, "mxfp4_e8m0_scale", e1),
            ],
        }
        with self.assertRaisesRegex(ValueError, "expert 17"):
            select_w1_expert_records(plan)


if __name__ == "__main__":
    unittest.main(verbosity=2)
