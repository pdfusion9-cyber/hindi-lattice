#!/usr/bin/env python3
"""Tests for NeuroCore sequential parameter generation."""
from __future__ import annotations
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np

from neurocore_sequential_parameter_generator import (
    fit_transition, generate_from_model, _canonical_json, _sha,
    SequentialParameterGeneratorError,
)

class SequentialParameterGeneratorTests(unittest.TestCase):
    def test_ar1_sequence_has_positive_prediction_gain(self):
        rng=np.random.default_rng(71)
        values=np.zeros(1024,dtype=np.float64)
        for i in range(1,len(values)):
            values[i]=0.88*values[i-1]+rng.normal(0,0.08)
        model,report=fit_transition(values,block_size=16,train_fraction=0.72,tensor_name="ar1")
        self.assertEqual(report["status"],"PASS_SEQUENTIAL_GENERATOR_FIT_AND_ROLLOUT")
        self.assertGreater(report["teacher_forced_predictive_gain_vs_mean_baseline"],0.20)
        self.assertLess(report["teacher_forced_validation_nrmse"],0.80)
        output=generate_from_model(model)
        self.assertEqual(output.shape,(1024,))
        self.assertTrue(np.isfinite(output).all())

    def test_generation_model_only_and_sha_validation(self):
        values=np.tile(np.linspace(-1,1,16),16)
        model,report=fit_transition(values,block_size=16,train_fraction=0.7,tensor_name="periodic")
        output=generate_from_model(model)
        self.assertEqual(output.size,values.size)
        self.assertEqual(model["requires_source_map_at_inference"],False)
        self.assertEqual(model["requires_original_checkpoint_at_inference"],False)
        broken=dict(model)
        broken["seed_block"][0]+=0.1
        with self.assertRaises(SequentialParameterGeneratorError):
            generate_from_model(broken)

    def test_shape_mismatch_rejected(self):
        with self.assertRaises(SequentialParameterGeneratorError):
            fit_transition([0.0]*128,block_size=16,tensor_shape=[8,8])

    def test_nonfinite_input_rejected(self):
        values=[0.0]*128
        values[8]=float("nan")
        with self.assertRaises(SequentialParameterGeneratorError):
            fit_transition(values,block_size=16)

    def test_insufficient_sequence_rejected(self):
        with self.assertRaises(SequentialParameterGeneratorError):
            fit_transition([0.0]*64,block_size=16)

if __name__=="__main__":
    unittest.main()
