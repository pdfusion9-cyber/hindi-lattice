import unittest

from neurocore_multi_layer_request_runtime import (
    normalize_layer_requests,
    parse_layer_experts,
    select_multi_layer_projection_records,
)


def packed(layer, expert, projection):
    key = f"layers.{layer}.experts.{expert}.{projection}.weight_packed"
    scale_key = f"layers.{layer}.experts.{expert}.{projection}.weight_scale"
    return {
        "tensor_key": key, "paired_tensor_key": scale_key,
        "expert_index": expert, "role": "routed_expert",
        "storage_kind": "mxfp4_packed",
    }


def scale(layer, expert, projection):
    key = f"layers.{layer}.experts.{expert}.{projection}.weight_packed"
    scale_key = f"layers.{layer}.experts.{expert}.{projection}.weight_scale"
    return {
        "tensor_key": scale_key, "paired_tensor_key": key,
        "expert_index": expert, "role": "routed_expert",
        "storage_kind": "mxfp4_e8m0_scale",
    }


def plan(layer, experts=(1, 17), projections=("w1", "w2", "w3")):
    records = []
    for expert in experts:
        for projection in projections:
            records.extend((packed(layer, expert, projection), scale(layer, expert, projection)))
    return {"layer_index": layer, "active_expert_ids": list(experts), "records": records}


class MultiLayerRequestRuntimeTests(unittest.TestCase):
    def test_two_layers_select_exactly_requested_expert_projection_tuples(self):
        result = select_multi_layer_projection_records([plan(1), plan(2)])
        self.assertEqual(len(result), 12)
        observed = {
            (row["layer_index"], row["expert_index"], row["tensor_key"].split(".")[-2])
            for row in result
        }
        self.assertEqual(
            observed,
            {(layer, expert, projection)
             for layer in (1, 2) for expert in (1, 17)
             for projection in ("w1", "w2", "w3")},
        )

    def test_each_layer_keeps_its_own_expert_selection(self):
        result = select_multi_layer_projection_records([plan(1, (1,)), plan(2, (17,))])
        observed = {(row["layer_index"], row["expert_index"]) for row in result}
        self.assertEqual(observed, {(1, 1), (2, 17)})
        self.assertEqual(len(result), 6)

    def test_rejects_duplicate_layer_plans(self):
        with self.assertRaisesRegex(ValueError, "duplicate layer plan"):
            select_multi_layer_projection_records([plan(1), plan(1)])

    def test_rejects_missing_selected_projection_in_one_layer(self):
        with self.assertRaisesRegex(ValueError, "W3"):
            select_multi_layer_projection_records([
                plan(1), plan(2, projections=("w1", "w2"))
            ])

    def test_request_normalization_sorts_and_validates_layers_and_experts(self):
        self.assertEqual(
            normalize_layer_requests([(2, (17, 1)), (1, (5,))]),
            [(1, (5,)), (2, (1, 17))],
        )
        with self.assertRaisesRegex(ValueError, "duplicate layer"):
            normalize_layer_requests([(1, (1,)), (1, (2,))])
        with self.assertRaisesRegex(ValueError, "expert IDs"):
            normalize_layer_requests([(1, (896,))])
        with self.assertRaisesRegex(ValueError, "layer IDs"):
            normalize_layer_requests([(93, (1,))])

    def test_cli_parser_reads_layer_expert_pairs(self):
        self.assertEqual(parse_layer_experts("2:17,1"), (2, (1, 17)))
        with self.assertRaises(Exception):
            parse_layer_experts("bad-input")


if __name__ == "__main__":
    unittest.main(verbosity=2)
