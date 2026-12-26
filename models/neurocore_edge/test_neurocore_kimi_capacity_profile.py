#!/usr/bin/env python3
"""Unit tests for Kimi capacity profile and bounded tensor virtualizer."""
from __future__ import annotations

import unittest
from collections import OrderedDict

from neurocore_kimi_capacity_profile import (
    BoundedTensorVirtualizer,
    KimiCapacityProfile,
    KimiCapacityProfileError,
    deterministic_tensor_request_id,
)


class FakeLoader:
    def __init__(self, catalog, values):
        self.catalog = catalog
        self.values = values
        self.calls = []
    def fetch_tensor_bytes(self, name):
        self.calls.append(name)
        return self.values[name]


class FakeProvider:
    def __init__(self, catalog, values):
        self.catalog = catalog
        self.loader = FakeLoader(catalog, values)
    def global_tensor_names(self):
        return ["embed"]
    def layer_tensor_names(self, decision):
        if getattr(decision, "source", None) != "actual_model_router_outputs":
            raise ValueError("invalid routing source")
        return ["layer.router", "layer.expert0"]


class FakeDecision:
    source = "actual_model_router_outputs"


def catalog():
    return {
        "model_id": "moonshotai/Kimi-K3.1-Pro",
        "revision": "c51ef0766d2cef8b78c972f97710245f9866c939",
        "headers_validated": True,
        "index_sha256": "a" * 64,
        "tensor_count": 3,
        "shard_count": 1,
        "architecture": {
            "num_hidden_layers": 93,
            "num_experts": 896,
            "num_experts_per_tok": 16,
        },
        "tensors": {
            "embed": {"payload_bytes": 4},
            "layer.router": {"payload_bytes": 4},
            "layer.expert0": {"payload_bytes": 4},
        },
    }


class CapacityProfileTests(unittest.TestCase):
    def test_valid_source_architecture(self):
        report = KimiCapacityProfile().validate_source_catalog(catalog())
        self.assertEqual(report["status"], "PASS_SOURCE_ARCHITECTURE_MATCH")

    def test_wrong_layer_count_rejected(self):
        c = catalog()
        c["architecture"]["num_hidden_layers"] = 24
        with self.assertRaises(KimiCapacityProfileError):
            KimiCapacityProfile().validate_source_catalog(c)

    def test_unvalidated_headers_rejected(self):
        c = catalog()
        c["headers_validated"] = False
        with self.assertRaises(KimiCapacityProfileError):
            KimiCapacityProfile().validate_source_catalog(c)

    def test_global_scope_only(self):
        p = FakeProvider(catalog(), {"embed": b"1234", "layer.router": b"5678", "layer.expert0": b"abcd"})
        v = BoundedTensorVirtualizer(p, cache_bytes=8)
        self.assertEqual(v.get_global_tensor("embed"), b"1234")
        with self.assertRaises(KimiCapacityProfileError):
            v.get_global_tensor("layer.router")

    def test_router_gate_and_cache_cap(self):
        p = FakeProvider(catalog(), {"embed": b"1234", "layer.router": b"5678", "layer.expert0": b"abcd"})
        v = BoundedTensorVirtualizer(p, cache_bytes=4)
        loaded = v.get_layer_tensors(FakeDecision())
        self.assertEqual(set(loaded), {"layer.router", "layer.expert0"})
        self.assertLessEqual(v.stats()["cache_current_bytes"], 4)
        self.assertGreaterEqual(v.stats()["evictions"], 1)

    def test_single_tensor_limit(self):
        p = FakeProvider(catalog(), {"embed": b"1234", "layer.router": b"5678", "layer.expert0": b"abcd"})
        v = BoundedTensorVirtualizer(p, cache_bytes=4, max_single_tensor_bytes=3)
        with self.assertRaises(KimiCapacityProfileError):
            v.get_global_tensor("embed")

    def test_evict_all(self):
        p = FakeProvider(catalog(), {"embed": b"1234", "layer.router": b"5678", "layer.expert0": b"abcd"})
        v = BoundedTensorVirtualizer(p, cache_bytes=8)
        v.get_global_tensor("embed")
        v.evict_all()
        self.assertEqual(v.stats()["cache_current_bytes"], 0)
        self.assertEqual(v.stats()["cache_entries"], 0)

    def test_deterministic_request_id(self):
        a = deterministic_tensor_request_id("m", "r", "t")
        self.assertEqual(a, deterministic_tensor_request_id("m", "r", "t"))
        self.assertNotEqual(a, deterministic_tensor_request_id("m", "r", "u"))


if __name__ == "__main__":
    unittest.main()
