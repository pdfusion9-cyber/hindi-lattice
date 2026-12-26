#!/usr/bin/env python3
"""Unit tests for formula-addressable Kimi wide-range tensor genome."""
from __future__ import annotations

import hashlib
import json
import math
import tempfile
import unittest
from pathlib import Path

from neurocore_kimi_wide_range_map import (
    WideRangeMapError,
    build_wide_range_bundle,
    plan_mxfp4_group_ranges,
    plan_native_byte_range,
    plan_router_selected_layer,
    validate_wide_range_bundle,
)

MODEL = "moonshotai/Kimi-K3.1-Pro"
REV = "c51ef0766d2cef8b78c972f97710245f9866c939"
INDEX = "6500b553254ae3955e19bbf93d8cf3eee17101df4430493b33ce44d8ea1e2925"


def make_catalog():
    shard = "model-00001-of-000096.safetensors"
    tensors = {}
    def rec(name, start, size, shape, storage, role="routed_expert", layer=0, expert=7, dtype="U8"):
        tensors[name] = {
            "name": name, "shard": shard, "data_offsets": [start, start+size],
            "payload_start": 100+start, "payload_end": 100+start+size,
            "payload_bytes": size, "dtype": dtype, "shape": shape,
            "role": role, "storage_kind": storage, "layer": layer,
            "expert": expert, "shared_expert": None,
        }
    packed = "model.layers.0.experts.7.w1.weight_packed"
    scale = "model.layers.0.experts.7.w1.weight_scale"
    rec(packed, 0, 16, [1, 16], "mxfp4_packed")
    rec(scale, 16, 1, [1, 1], "mxfp4_e8m0_scale")
    native = "model.layers.0.input_layernorm.weight"
    rec(native, 17, 8, [4], "native", role="normalization", expert=None, dtype="BF16")
    return {
        "schema": "neurocore.kimi.global_atom_fabric.tensor_map.v1",
        "model_id": MODEL, "revision": REV, "index_sha256": INDEX,
        "config_sha256": "b"*64, "headers_validated": True,
        "tensor_count": 3, "shard_count": 1, "indexed_payload_bytes": 25,
        "architecture": {"num_hidden_layers": 93, "num_experts": 896},
        "neurocore_internal_atlas": {"genome_root_id":"root"},
        "layers": {"0": {"tensor_count":3}},
        "shards": {shard: {"data_start":100,"shard_size":125,"tensor_count":3,
                            "payload_bytes":25,"header_sha256":"c"*64}},
        "tensors": tensors,
    }


class WideRangeMapTests(unittest.TestCase):
    def test_group_range_addresses_packed_and_scale(self):
        c=make_catalog()
        name="model.layers.0.experts.7.w1.weight_packed"
        r=plan_mxfp4_group_ranges(c,name,0,0,1)
        self.assertEqual(r["packed_range"]["start"],100)
        self.assertEqual(r["packed_range"]["bytes"],16)
        self.assertEqual(r["scale_range"]["start"],116)
        self.assertEqual(r["scale_range"]["bytes"],1)

    def test_group_bounds_rejected(self):
        with self.assertRaises(WideRangeMapError):
            plan_mxfp4_group_ranges(make_catalog(),"model.layers.0.experts.7.w1.weight_packed",0,1,1)

    def test_native_byte_range(self):
        c=make_catalog()
        r=plan_native_byte_range(c,"model.layers.0.input_layernorm.weight",2,4)
        self.assertEqual(r["start"],119)
        self.assertEqual(r["end_exclusive"],123)

    def test_router_requires_16_unique_experts(self):
        c=make_catalog()
        with self.assertRaises(WideRangeMapError):
            plan_router_selected_layer(c,0,[1,2], "a"*64)
        r=plan_router_selected_layer(c,0,list(range(16)),"a"*64)
        self.assertEqual(r["routing_source"],"actual_model_router_output_only")

    def test_build_and_exact_stream_validate(self):
        c=make_catalog()
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)/"test.ncwide"
            report=build_wide_range_bundle(c,p,tile_bytes=4096)
            self.assertEqual(report["status"],"PASS_WIDE_RANGE_KIMI_TENSOR_GENOME")
            self.assertEqual(report["tensor_count"],3)
            self.assertEqual(report["mxfp4_pair_count"],1)
            self.assertEqual(validate_wide_range_bundle(p)["records"],3)

    def test_scale_pair_mismatch_rejected(self):
        c=make_catalog()
        c["tensors"]["model.layers.0.experts.7.w1.weight_scale"]["shape"]=[1,2]
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(WideRangeMapError):
                build_wide_range_bundle(c,Path(temp)/"bad.ncwide")

    def test_pinned_revision_required(self):
        c=make_catalog(); c["revision"]="mutable-main"
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(WideRangeMapError):
                build_wide_range_bundle(c,Path(temp)/"bad.ncwide")


if __name__ == "__main__":
    unittest.main()
