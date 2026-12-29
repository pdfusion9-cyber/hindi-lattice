from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

import neurocore_kimi_incremental_state as state_mod
import neurocore_kimi_inflight_checkpoint as inflight_mod
from neurocore_kimi_decoder_block_residual import KimiDecoderResidualState
from neurocore_kimi_dsa_cpu import KimiDSAState
from neurocore_kimi_kda_cpu import KDAState
from neurocore_kimi_kda_runtime import KimiKDAState
from neurocore_kimi_inflight_checkpoint import (
    KimiInflightCheckpointError,
    load_inflight_checkpoint,
    save_inflight_checkpoint,
)


class InflightCheckpointTests(unittest.TestCase):
    def setUp(self):
        self.old_state = (
            state_mod.KDA_HEADS, state_mod.KDA_HEAD_DIM,
            state_mod.KDA_PROJECTION_SIZE, state_mod.KDA_CONV_HISTORY,
            state_mod.DSA_INDEX_DIM, state_mod.DSA_NUM_HEADS,
            state_mod.DSA_HEAD_DIM, state_mod.DSA_ROPE_DIM,
        )
        self.old_helper = (
            inflight_mod.KDA_HEADS, inflight_mod.KDA_HEAD_DIM,
            inflight_mod.KDA_PROJECTION_SIZE, inflight_mod.KDA_CONV_HISTORY,
            inflight_mod.DSA_INDEX_DIM, inflight_mod.DSA_NUM_HEADS,
            inflight_mod.DSA_HEAD_DIM, inflight_mod.DSA_ROPE_DIM,
            inflight_mod.CHECKPOINT_HIDDEN_SIZE,
        )
        state_mod.KDA_HEADS = inflight_mod.KDA_HEADS = 2
        state_mod.KDA_HEAD_DIM = inflight_mod.KDA_HEAD_DIM = 3
        state_mod.KDA_PROJECTION_SIZE = inflight_mod.KDA_PROJECTION_SIZE = 6
        state_mod.KDA_CONV_HISTORY = inflight_mod.KDA_CONV_HISTORY = 2
        state_mod.DSA_INDEX_DIM = inflight_mod.DSA_INDEX_DIM = 4
        state_mod.DSA_NUM_HEADS = inflight_mod.DSA_NUM_HEADS = 2
        state_mod.DSA_HEAD_DIM = inflight_mod.DSA_HEAD_DIM = 3
        state_mod.DSA_ROPE_DIM = inflight_mod.DSA_ROPE_DIM = 2
        inflight_mod.CHECKPOINT_HIDDEN_SIZE = 4

    def tearDown(self):
        (
            state_mod.KDA_HEADS, state_mod.KDA_HEAD_DIM,
            state_mod.KDA_PROJECTION_SIZE, state_mod.KDA_CONV_HISTORY,
            state_mod.DSA_INDEX_DIM, state_mod.DSA_NUM_HEADS,
            state_mod.DSA_HEAD_DIM, state_mod.DSA_ROPE_DIM,
        ) = self.old_state
        (
            inflight_mod.KDA_HEADS, inflight_mod.KDA_HEAD_DIM,
            inflight_mod.KDA_PROJECTION_SIZE, inflight_mod.KDA_CONV_HISTORY,
            inflight_mod.DSA_INDEX_DIM, inflight_mod.DSA_NUM_HEADS,
            inflight_mod.DSA_HEAD_DIM, inflight_mod.DSA_ROPE_DIM,
            inflight_mod.CHECKPOINT_HIDDEN_SIZE,
        ) = self.old_helper

    def _bank(self):
        kda = {}
        for layer in state_mod.KDA_LAYER_INDICES:
            kda[layer] = KimiKDAState(
                recurrent=KDAState(values=np.full((2, 3, 3), layer + 0.1, dtype=np.float32)),
                q_conv=np.full((6, 2), layer + 1, dtype=np.float32),
                k_conv=np.full((6, 2), layer + 2, dtype=np.float32),
                v_conv=np.full((6, 2), layer + 3, dtype=np.float32),
            )
        dsa = {}
        for layer in state_mod.DSA_LAYER_INDICES:
            dsa[layer] = KimiDSAState(
                layer_index=layer, positions=[0],
                index_keys=np.full((1, 4), layer + 4, dtype=np.float32),
                k_nope=np.full((1, 2, 3), layer + 5, dtype=np.float32),
                k_pe=np.full((1, 2), layer + 6, dtype=np.float32),
                values=np.full((1, 2, 3), layer + 7, dtype=np.float32),
            )
        bank = state_mod.KimiIncrementalStateBank(
            token_history=[10], _kda_states=kda, _dsa_states=dsa,
        )
        bank.begin_token(11)
        first_kda = state_mod.KDA_LAYER_INDICES[0]
        bank.put_kda_state(first_kda, kda[first_kda])
        first_dsa = state_mod.DSA_LAYER_INDICES[0]
        bank.put_dsa_state(first_dsa, KimiDSAState(
            layer_index=first_dsa, positions=[0, 1],
            index_keys=np.full((2, 4), first_dsa + 4, dtype=np.float32),
            k_nope=np.full((2, 2, 3), first_dsa + 5, dtype=np.float32),
            k_pe=np.full((2, 2), first_dsa + 6, dtype=np.float32),
            values=np.full((2, 2, 3), first_dsa + 7, dtype=np.float32),
        ))
        return bank

    def test_roundtrip_restores_pending_attention_attnres_and_routes(self):
        bank = self._bank()
        runtime = KimiDecoderResidualState(
            prefix_sum=[[0.1, 0.2, 0.3, 0.4]],
            block_residual=[[[0.5, 0.6, 0.7, 0.8]]],
            next_layer_index=1,
        )
        pending_delta = [[0.9, 1.0, 1.1, 1.2]]
        events = [{
            "layer_index": 1, "token_index": 0, "token_id": 11,
            "native_selected_expert_ids": list(range(16)),
        }]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "inflight"
            report = save_inflight_checkpoint(
                bank, path, decoder_residual_state=runtime,
                pending_mlp_delta=pending_delta, route_trace_events=events,
            )
            restored = load_inflight_checkpoint(path)
            self.assertEqual(report["status"], "PASS_KIMI_INFLIGHT_CHECKPOINT")
            self.assertEqual(restored.token_history, [10])
            self.assertTrue(restored.has_pending_token)
            self.assertEqual(restored._pending.token_id, 11)
            self.assertEqual(restored._pending.updated_kda, {state_mod.KDA_LAYER_INDICES[0]})
            self.assertEqual(restored._pending.updated_dsa, {state_mod.DSA_LAYER_INDICES[0]})
            self.assertEqual(restored._decoder_residual_state.next_layer_index, 1)
            np.testing.assert_allclose(
                restored._decoder_residual_state.prefix_sum, runtime.prefix_sum,
                rtol=1e-6, atol=1e-7,
            )
            np.testing.assert_allclose(
                restored._decoder_residual_state.block_residual, runtime.block_residual,
                rtol=1e-6, atol=1e-7,
            )
            np.testing.assert_allclose(
                restored._pending_mlp_delta, pending_delta,
                rtol=1e-6, atol=1e-7,
            )
            self.assertEqual(restored._route_trace_events, events)
            self.assertEqual(restored._pending.dsa_states[state_mod.DSA_LAYER_INDICES[0]].positions, [0, 1])
            self.assertEqual(restored._pending.dsa_states[state_mod.DSA_LAYER_INDICES[1]].positions, [0])

    def test_first_token_sparse_layer_checkpoint_roundtrip(self):
        bank = state_mod.KimiIncrementalStateBank()
        bank.begin_token(11)
        layer = state_mod.KDA_LAYER_INDICES[0]
        bank.put_kda_state(layer, KimiKDAState(
            recurrent=KDAState(values=np.full((2, 3, 3), 0.1, dtype=np.float32)),
            q_conv=np.zeros((6, 2), dtype=np.float32),
            k_conv=np.zeros((6, 2), dtype=np.float32),
            v_conv=np.zeros((6, 2), dtype=np.float32),
        ))
        runtime = KimiDecoderResidualState(
            prefix_sum=[[0.1, 0.2, 0.3, 0.4]],
            block_residual=[[[0.5, 0.6, 0.7, 0.8]]],
            next_layer_index=1,
        )
        pending_delta = [[0.9, 1.0, 1.1, 1.2]]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "inflight"
            save_inflight_checkpoint(
                bank, path, decoder_residual_state=runtime,
                pending_mlp_delta=pending_delta,
            )
            manifest = __import__("json").loads((path / "manifest.json").read_text())
            restored = load_inflight_checkpoint(path)
            self.assertEqual(manifest["stored_kda_layers"], [layer])
            self.assertEqual(manifest["stored_dsa_layers"], [])
            self.assertEqual(restored.token_history, [])
            self.assertTrue(restored.has_pending_token)
            self.assertEqual(set(restored._pending.kda_states), {layer})
            self.assertEqual(restored._pending.dsa_states, {})
            self.assertEqual(restored._pending.updated_kda, {layer})
            self.assertEqual(restored._decoder_residual_state.next_layer_index, 1)
            np.testing.assert_allclose(
                restored._pending_mlp_delta, pending_delta,
                rtol=1e-6, atol=1e-7,
            )

    def test_runtime_payload_hash_is_checked(self):
        bank = self._bank()
        runtime = KimiDecoderResidualState(
            prefix_sum=[[0.1, 0.2, 0.3, 0.4]],
            block_residual=[[[0.5, 0.6, 0.7, 0.8]]],
            next_layer_index=1,
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "inflight"
            save_inflight_checkpoint(
                bank, path, decoder_residual_state=runtime,
                pending_mlp_delta=[[0.1, 0.2, 0.3, 0.4]],
            )
            runtime_file = path / "decoder_runtime.json"
            runtime_file.write_text(runtime_file.read_text() + " ", encoding="utf-8")
            with self.assertRaisesRegex(KimiInflightCheckpointError, "runtime JSON SHA-256"):
                load_inflight_checkpoint(path)

    def test_save_rejects_missing_runtime_delta_for_nonzero_cursor(self):
        bank = self._bank()
        runtime = KimiDecoderResidualState(
            prefix_sum=[[0.1, 0.2, 0.3, 0.4]],
            block_residual=[[[0.5, 0.6, 0.7, 0.8]]],
            next_layer_index=1,
        )
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(KimiInflightCheckpointError, "pending MLP delta"):
                save_inflight_checkpoint(
                    bank, Path(tmp) / "inflight", decoder_residual_state=runtime,
                )


if __name__ == "__main__":
    unittest.main()
