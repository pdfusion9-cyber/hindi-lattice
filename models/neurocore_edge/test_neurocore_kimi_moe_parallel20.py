from __future__ import annotations
import hashlib
import json
import math
import unittest

from neurocore_kimi_moe_parallel20 import (
    SCHEMA, seal_plan, validate_plan, MOE_EXPERT_COUNT, MOE_LATENT_SIZE,
    HIDDEN_SIZE, _vector_sha,
)

def vector(n):
    return [((i * 7) % 31 - 15) / 31 for i in range(n)]

def valid_plan():
    ids = list(range(16))
    weights = [1.0 / 16] * 16
    hidden = vector(HIDDEN_SIZE)
    latent = vector(MOE_LATENT_SIZE)
    norm = [1.0] * MOE_LATENT_SIZE
    p = {
        "schema": SCHEMA,
        "model_id": "moonshotai/Kimi-K3.1-Pro",
        "revision": "c51ef0766d2cef8b78c972f97710245f9866c939",
        "layer_index": 1,
        "input_kind": "unit-test",
        "hidden": hidden, "hidden_sha256": _vector_sha(hidden),
        "latent": latent, "latent_sha256": _vector_sha(latent),
        "latent_norm_weight": norm, "latent_norm_weight_sha256": _vector_sha(norm),
        "selected_expert_ids": ids, "mixing_weights": weights,
        "router": "unit-test",
        "worker_layout": {"expert_workers": 16, "shared_worker": 16,
                          "router_audit_worker": 17, "input_audit_worker": 18,
                          "catalog_audit_worker": 19},
    }
    return seal_plan(p)

class ParallelMoEPlanTests(unittest.TestCase):
    def test_valid_plan_passes(self):
        validate_plan(valid_plan())

    def test_plan_hash_tamper_fails(self):
        p = valid_plan()
        p["hidden"][0] += 1
        with self.assertRaises(ValueError):
            validate_plan(p)

    def test_wrong_model_revision_fails(self):
        p = valid_plan()
        p["revision"] = "wrong"
        p = seal_plan(p)
        with self.assertRaises(ValueError):
            validate_plan(p)

    def test_duplicate_expert_ids_fail(self):
        p = valid_plan()
        p["selected_expert_ids"][0] = p["selected_expert_ids"][1]
        p = seal_plan(p)
        with self.assertRaises(ValueError):
            validate_plan(p)

    def test_bad_weight_sum_fails(self):
        p = valid_plan()
        p["mixing_weights"][0] += 0.5
        p = seal_plan(p)
        with self.assertRaises(ValueError):
            validate_plan(p)

    def test_nan_vector_fails(self):
        p = valid_plan()
        p["latent"][4] = float("nan")
        with self.assertRaises(ValueError):
            seal_plan(p)  # canonical JSON refuses NaN

    def test_expert_count_contract(self):
        self.assertEqual(MOE_EXPERT_COUNT, 896)
        self.assertEqual(len(valid_plan()["selected_expert_ids"]), 16)

    def test_vector_hash_stable(self):
        self.assertEqual(_vector_sha(vector(12)), _vector_sha(vector(12)))
        self.assertNotEqual(_vector_sha(vector(12)), _vector_sha(vector(13)))

if __name__ == "__main__":
    unittest.main()
