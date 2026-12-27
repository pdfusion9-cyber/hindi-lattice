from __future__ import annotations

import math
import unittest

from neurocore_kimi_kda_cpu import (
    KDAError, KDAState, causal_depthwise_conv1d,
    kda_delta_rule_step, kda_delta_rule_sequence,
)


class KDAReferenceTests(unittest.TestCase):
    def test_one_head_one_dim_delta_update_exact(self):
        state = KDAState.zeros(1, 1, 1)
        out, state = kda_delta_rule_step(
            query=[[1.0]], key=[[1.0]], value=[[2.0]], beta=[0.5],
            log_decay=[[0.0]], state=state, scale=1.0,
        )
        self.assertEqual(out, [[1.0]])
        self.assertEqual(state.values, [[[1.0]]])

    def test_decay_then_readout(self):
        state = KDAState([[[2.0]]])
        out, next_state = kda_delta_rule_step(
            query=[[1.0]], key=[[0.0]], value=[[0.0]], beta=[0.0],
            log_decay=[[math.log(0.5)]], state=state, scale=1.0,
        )
        self.assertEqual(out, [[1.0]])
        self.assertEqual(next_state.values, [[[1.0]]])

    def test_multihead_state_is_independent(self):
        state = KDAState.zeros(2, 1, 1)
        out, state = kda_delta_rule_step(
            query=[[1.0], [1.0]], key=[[1.0], [0.0]], value=[[3.0], [4.0]],
            beta=[1.0, 1.0], log_decay=[[0.0], [0.0]], state=state, scale=1.0,
        )
        self.assertEqual(out, [[3.0], [0.0]])
        self.assertEqual(state.values, [[[3.0]], [[0.0]]])

    def test_sequence_matches_repeated_step_and_returns_cache(self):
        q = [[[1.0]], [[1.0]]]
        k = [[[1.0]], [[1.0]]]
        v = [[[2.0]], [[4.0]]]
        beta = [[0.5], [0.5]]
        decay = [[[0.0]], [[0.0]]]
        batch_out, batch_state = kda_delta_rule_sequence(
            q, k, v, beta, decay, KDAState.zeros(1, 1, 1), scale=1.0,
        )
        state = KDAState.zeros(1, 1, 1)
        step_out = []
        for t in range(2):
            out, state = kda_delta_rule_step(q[t], k[t], v[t], beta[t], decay[t], state, scale=1.0)
            step_out.append(out)
        self.assertEqual(batch_out, step_out)
        self.assertEqual(batch_state.values, state.values)
        self.assertEqual(batch_state.values, [[[2.5]]])

    def test_causal_depthwise_conv_preserves_history(self):
        output, state = causal_depthwise_conv1d(
            [[1.0], [2.0], [3.0]], [[1.0, 2.0, 3.0]], activation="identity",
        )
        self.assertEqual(output, [[3.0], [8.0], [14.0]])
        self.assertEqual(state, [[2.0, 3.0]])
        next_out, next_state = causal_depthwise_conv1d(
            [[4.0]], [[1.0, 2.0, 3.0]], state=state, activation="identity",
        )
        self.assertEqual(next_out, [[20.0]])
        self.assertEqual(next_state, [[3.0, 4.0]])

    def test_invalid_geometry_gate_and_nonfinite_are_rejected(self):
        state = KDAState.zeros(1, 1, 1)
        with self.assertRaises(KDAError):
            kda_delta_rule_step([[1.0]], [[1.0, 2.0]], [[1.0]], [0.5], [[0.0]], state)
        with self.assertRaisesRegex(KDAError, "beta gate"):
            kda_delta_rule_step([[1.0]], [[1.0]], [[1.0]], [1.1], [[0.0]], state)
        with self.assertRaisesRegex(KDAError, "finite"):
            kda_delta_rule_step([[float("nan")]], [[1.0]], [[1.0]], [0.5], [[0.0]], state)

    def test_decay_is_applied_per_key_dimension_not_value_dimension(self):
        state = KDAState([[[2.0, 4.0], [6.0, 8.0]]])
        out, next_state = kda_delta_rule_step(
            query=[[1.0, 0.0]], key=[[0.0, 0.0]], value=[[0.0, 0.0]],
            beta=[0.0], log_decay=[[math.log(0.5), math.log(0.25)]],
            state=state, scale=1.0,
        )
        self.assertEqual(next_state.values, [[[1.0, 2.0], [1.5, 2.0]]])
        self.assertEqual(out, [[1.0, 2.0]])


if __name__ == "__main__":
    unittest.main()
