"""Tests for complete-checkpoint sampling plan validation and stratified tasks."""
from __future__ import annotations

import copy
import unittest

from kimi_full_weight_sampling_plan import build_sampling_plan


def fake_catalog():
    tensors = {}
    shards = {}
    offset_by_shard = {"s0": 100, "s1": 100}
    shard_payload = {"s0": 0, "s1": 0}
    shard_count = {"s0": 0, "s1": 0}

    def add(name, shard, dtype, shape, kind, role, layer=None, expert=None):
        size = 1
        for dim in shape:
            size *= dim
        start = offset_by_shard[shard]
        end = start + size
        offset_by_shard[shard] = end
        shard_payload[shard] += size
        shard_count[shard] += 1
        tensors[name] = {
            "name": name, "shard": shard, "dtype": dtype, "shape": shape,
            "storage_kind": kind, "role": role, "layer": layer, "expert": expert,
            "payload_bytes": size, "payload_start": start, "payload_end": end,
        }

    for layer in range(2):
        for expert in range(8):
            for projection in ("w1", "w2", "w3"):
                packed = f"model.layers.{layer}.experts.{expert}.{projection}.weight_packed"
                scale = packed[:-len(".weight_packed")] + ".weight_scale"
                add(packed, "s0", "U8", [64, 16], "mxfp4_packed", "routed_expert", layer, expert)
                add(scale, "s1", "U8", [64, 1], "mxfp4_e8m0_scale", "routed_expert", layer, expert)
    add("model.embed_tokens.weight", "s0", "BF16", [8, 8], "native", "embedding")
    for shard in ("s0", "s1"):
        shards[shard] = {
            "payload_bytes": shard_payload[shard],
            "tensor_count": shard_count[shard],
            "shard_size": offset_by_shard[shard] + 10,
            "data_start": 100,
        }
    return {
        "schema": "neurocore.kimi.global_atom_fabric.tensor_map.v1",
        "model_id": "test-model", "revision": "abc",
        "headers_validated": True,
        "indexed_payload_bytes": sum(shard_payload.values()),
        "tensors": tensors, "shards": shards,
    }


class FullWeightSamplingPlanTests(unittest.TestCase):
    def test_complete_map_pairs_weights_and_stratifies_all_layers(self):
        plan = build_sampling_plan(fake_catalog(), workers=4, experts_per_layer=3, sample_rows=2)
        self.assertEqual(plan["status"], "SAMPLE_PLAN_ONLY_NO_WEIGHT_COMPRESSION")
        self.assertEqual(plan["inventory"]["mxfp4_packed_tensor_count"], 48)
        self.assertEqual(plan["sampling"]["task_count"], 18)
        self.assertEqual(plan["sampling"]["projection_counts"], {"w1": 6, "w2": 6, "w3": 6})
        self.assertEqual(plan["sampling"]["layers_covered"], [0, 1])
        self.assertEqual(sum(x["assigned_sample_bytes"] for x in plan["sampling"]["worker_assignments"]),
                         plan["sampling"]["total_source_sample_bytes"])
        self.assertEqual(sum(x["assigned_bytes"] for x in plan["full_shard_assignments"]),
                         plan["inventory"]["indexed_payload_bytes"])
        for task in plan["sampling"]["tasks"]:
            self.assertEqual(task["packed_range_end"] - task["packed_range_start"] + 1,
                             task["sample_rows"] * task["packed_row_bytes"])
            self.assertEqual(task["scale_range_end"] - task["scale_range_start"] + 1,
                             task["sample_rows"] * task["scale_row_bytes"])

    def test_rejects_missing_scale_tensor(self):
        catalog = fake_catalog()
        removed = catalog["tensors"].pop("model.layers.0.experts.0.w1.weight_scale")
        catalog["indexed_payload_bytes"] -= removed["payload_bytes"]
        catalog["shards"][removed["shard"]]["payload_bytes"] -= removed["payload_bytes"]
        catalog["shards"][removed["shard"]]["tensor_count"] -= 1
        with self.assertRaisesRegex(ValueError, "matching MXFP4 scale tensor is missing"):
            build_sampling_plan(catalog)

    def test_rejects_unvalidated_headers(self):
        catalog = fake_catalog()
        catalog["headers_validated"] = False
        with self.assertRaisesRegex(ValueError, "all Safetensors headers"):
            build_sampling_plan(catalog)

    def test_rejects_shard_byte_count_mismatch(self):
        catalog = fake_catalog()
        catalog["indexed_payload_bytes"] += 1
        with self.assertRaisesRegex(ValueError, "indexed payload byte total"):
            build_sampling_plan(catalog)

    def test_rejects_bad_packed_scale_shapes(self):
        catalog = fake_catalog()
        catalog["tensors"]["model.layers.0.experts.0.w1.weight_scale"]["shape"] = [64, 2]
        with self.assertRaisesRegex(ValueError, "packed/scale shape pairing"):
            build_sampling_plan(catalog)

    def test_rejects_duplicate_shard_ranges_by_metadata(self):
        catalog = fake_catalog()
        catalog["tensors"]["model.layers.0.experts.0.w1.weight_packed"]["payload_end"] += 1
        with self.assertRaisesRegex(ValueError, "payload byte range"):
            build_sampling_plan(catalog)


if __name__ == "__main__":
    unittest.main()
