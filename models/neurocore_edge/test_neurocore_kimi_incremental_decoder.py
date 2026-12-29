#!/usr/bin/env python3
"""Deterministic integration tests for the incremental 93-layer driver."""
from __future__ import annotations

import unittest
from unittest.mock import patch
import numpy as np
import tempfile
from pathlib import Path

import neurocore_kimi_inflight_checkpoint as inflight_mod
from neurocore_kimi_inflight_checkpoint import save_inflight_checkpoint, load_inflight_checkpoint

import neurocore_kimi_incremental_state as state_mod
from neurocore_kimi_incremental_state import KDA_LAYER_INDICES, DSA_LAYER_INDICES, KimiIncrementalStateBank
from neurocore_kimi_incremental_decoder import KimiIncrementalDecoder, KimiIncrementalDecoderError
from neurocore_kimi_decoder_block_residual import (
    KimiDecoderLayerResidualWeights, KimiDecoderFinalResidualWeights,
    KimiDecoderResidualState,
)
from neurocore_kimi_kda_cpu import KDAState
from neurocore_kimi_kda_runtime import KimiKDAState
from neurocore_kimi_dsa_cpu import KimiDSAState

HIDDEN = 4

def zero_rows(rows):
    return [[0.0] * HIDDEN for _ in rows]

class FakeKDA:
    def __init__(self, layer):
        self.layer = layer
        self.seen_states = []

    def forward(self, hidden_rows, state=None):
        self.seen_states.append(state)
        if state is None:
            recurrent = np.zeros((2, 3, 3), dtype=np.float32)
            q = np.zeros((6, 2), dtype=np.float32)
            k = np.zeros((6, 2), dtype=np.float32)
            v = np.zeros((6, 2), dtype=np.float32)
        else:
            recurrent = np.asarray(state.recurrent.values, dtype=np.float32) + 1
            q = np.asarray(state.q_conv, dtype=np.float32) + 1
            k = np.asarray(state.k_conv, dtype=np.float32) + 1
            v = np.asarray(state.v_conv, dtype=np.float32) + 1
        new_state = KimiKDAState(
            recurrent=KDAState(values=recurrent.tolist()),
            q_conv=q.tolist(), k_conv=k.tolist(), v_conv=v.tolist(),
        )
        return {
            'status': 'PASS_KIMI_KDA_MAPPED_CPU_FORWARD',
            'output': zero_rows(hidden_rows),
            'state': new_state,
        }

class FakeDSA:
    def __init__(self, layer):
        self.layer = layer
        self.seen_states = []
        self.seen_positions = []

    def forward_chunk(self, hidden_rows, state=None, positions=None, *, input_is_normalized=False):
        self.seen_states.append(state)
        self.seen_positions.append(list(positions or []))
        current = state or KimiDSAState.empty(self.layer)
        pos = list(positions or [])
        expected = len(current.positions)
        if pos != [expected]:
            raise ValueError('fake DSA expected next sequential position')
        return {
            'status': 'PASS_KIMI_DSA_STREAM_CHUNK',
            'output': zero_rows(hidden_rows),
            'state': KimiDSAState(
                layer_index=self.layer,
                positions=current.positions + pos,
                index_keys=current.index_keys + [[float(pos[0])] * 4],
                k_nope=current.k_nope + [[[float(pos[0])] * 3 for _ in range(2)]],
                k_pe=current.k_pe + [[float(pos[0])] * 2],
                values=current.values + [[[float(pos[0])] * 3 for _ in range(2)]],
            ),
        }

class FakeProvider:
    def __init__(self, fail_at=None):
        self.fail_at = fail_at
        self.kda = {}
        self.dsa = {}
        for layer in range(93):
            if layer in KDA_LAYER_INDICES:
                self.kda[layer] = FakeKDA(layer)
            else:
                self.dsa[layer] = FakeDSA(layer)
        self.weights = KimiDecoderLayerResidualWeights(
            input_norm=[1.0] * HIDDEN,
            attention_res_norm=[1.0] * HIDDEN,
            attention_res_projection=[0.1] * HIDDEN,
            post_attention_norm=[1.0] * HIDDEN,
            mlp_res_norm=[1.0] * HIDDEN,
            mlp_res_projection=[0.1] * HIDDEN,
        )

    def __call__(self, layer):
        if layer == self.fail_at:
            raise RuntimeError('injected provider failure')
        runtime = self.kda[layer] if layer in self.kda else self.dsa[layer]
        return {
            'residual_weights': self.weights,
            'attention_runtime': runtime,
            'mlp_or_moe': zero_rows,
        }

def final_weights():
    return KimiDecoderFinalResidualWeights(
        output_res_norm=[1.0] * HIDDEN,
        output_res_projection=[0.1] * HIDDEN,
        model_norm=[1.0] * HIDDEN,
    )

class IncrementalDecoderTests(unittest.TestCase):
    def _small_state_geometry(self):
        return patch.multiple(
            state_mod,
            KDA_HEADS=2, KDA_HEAD_DIM=3, KDA_PROJECTION_SIZE=6,
            KDA_CONV_HISTORY=2, DSA_INDEX_DIM=4, DSA_NUM_HEADS=2,
            DSA_HEAD_DIM=3, DSA_ROPE_DIM=2,
        )

    def test_two_consecutive_tokens_complete_all_93_layers_and_reuse_state(self):
        provider = FakeProvider()
        bank = KimiIncrementalStateBank()
        with self._small_state_geometry():
            decoder = KimiIncrementalDecoder(provider, final_weights(), hidden_size=HIDDEN, state_bank=bank)
            first = decoder.step(30, [0.1, 0.2, 0.3, 0.4])
            second = decoder.step(31, [0.2, 0.3, 0.4, 0.5])
        for result, pos in ((first, 0), (second, 1)):
            self.assertEqual(result['status'], 'PASS_KIMI_INCREMENTAL_93_LAYER_TOKEN_STEP')
            self.assertEqual(result['executed_layer_count'], 93)
            self.assertEqual(result['executed_layer_indices'], list(range(93)))
            self.assertEqual(result['decoder_dimensions'], [HIDDEN])
            self.assertEqual(result['position'], pos)
            self.assertFalse(result['autoregressive_generation'])
            self.assertFalse(result['full_vocabulary_logits_executed'])
            self.assertTrue(result['attention_state_coverage']['complete_attention_state'])
        self.assertEqual(bank.token_history, [30, 31])
        for layer in KDA_LAYER_INDICES:
            self.assertIsNone(provider.kda[layer].seen_states[0])
            self.assertIsNotNone(provider.kda[layer].seen_states[1])
        for layer in DSA_LAYER_INDICES:
            self.assertIsNone(provider.dsa[layer].seen_states[0])
            self.assertIsNotNone(provider.dsa[layer].seen_states[1])
            self.assertEqual(provider.dsa[layer].seen_positions, [[0], [1]])

    def test_inflight_checkpoint_resume_executes_remaining_layer_chunks(self):
        provider = FakeProvider()
        bank = KimiIncrementalStateBank()
        embedding = [0.1, 0.2, 0.3, 0.4]
        events = [{
            "layer_index": 1, "token_index": 1, "token_id": 31,
            "native_selected_expert_ids": list(range(16)),
        }]

        with self._small_state_geometry(), patch.multiple(
            inflight_mod,
            KDA_HEADS=2, KDA_HEAD_DIM=3, KDA_PROJECTION_SIZE=6,
            KDA_CONV_HISTORY=2, DSA_INDEX_DIM=4, DSA_NUM_HEADS=2,
            DSA_HEAD_DIM=3, DSA_ROPE_DIM=2, CHECKPOINT_HIDDEN_SIZE=HIDDEN,
        ):
            decoder = KimiIncrementalDecoder(
                provider, final_weights(), hidden_size=HIDDEN, state_bank=bank,
            )
            # Seed complete committed attention state so a second token can be
            # checkpointed safely while all not-yet-visited layers retain cache.
            first = decoder.step(30, embedding)
            self.assertEqual(first["executed_layer_count"], 93)

            bank.begin_token(31)
            state = KimiDecoderResidualState.from_embeddings([embedding], HIDDEN)
            first_chunk = decoder.resume_step(
                31, embedding, start_layer=0, stop_layer=3,
                state=state, pending_mlp_delta=None,
            )
            self.assertEqual(first_chunk["executed_layer_indices"], [0, 1, 2, 3])
            self.assertEqual(first_chunk["next_layer_index"], 4)

            with tempfile.TemporaryDirectory() as tmp:
                checkpoint = Path(tmp) / "inflight"
                save_inflight_checkpoint(
                    bank, checkpoint,
                    decoder_residual_state=first_chunk["decoder_residual_state"],
                    pending_mlp_delta=first_chunk["pending_mlp_delta"],
                    route_trace_events=events,
                )
                bank = load_inflight_checkpoint(checkpoint)
                self.assertEqual(bank._decoder_residual_state.next_layer_index, 4)
                self.assertEqual(bank._route_trace_events, events)

                decoder = KimiIncrementalDecoder(
                    provider, final_weights(), hidden_size=HIDDEN, state_bank=bank,
                )
                chunks = [(4, 11), (12, 23), (24, 35), (36, 47),
                          (48, 59), (60, 71), (72, 83)]
                for start, stop in chunks:
                    result = decoder.resume_step(
                        31, embedding, start_layer=start, stop_layer=stop,
                        state=bank._decoder_residual_state,
                        pending_mlp_delta=bank._pending_mlp_delta,
                    )
                    self.assertEqual(result["executed_layer_count"], stop - start + 1)
                    self.assertEqual(result["next_layer_index"], stop + 1)
                    save_inflight_checkpoint(
                        bank, checkpoint,
                        decoder_residual_state=result["decoder_residual_state"],
                        pending_mlp_delta=result["pending_mlp_delta"],
                        route_trace_events=bank._route_trace_events,
                    )
                    bank = load_inflight_checkpoint(checkpoint)
                    self.assertEqual(bank._decoder_residual_state.next_layer_index, stop + 1)

                    decoder = KimiIncrementalDecoder(
                        provider, final_weights(), hidden_size=HIDDEN, state_bank=bank,
                    )

                final = decoder.resume_step(
                    31, embedding, start_layer=84, stop_layer=92,
                    state=bank._decoder_residual_state,
                    pending_mlp_delta=bank._pending_mlp_delta,
                    finalize=True,
                )
                self.assertEqual(final["executed_layer_indices"], list(range(84, 93)))
                self.assertTrue(final["token_committed"])
                self.assertEqual(bank.token_history, [30, 31])
                self.assertFalse(bank.has_pending_token)
                self.assertTrue(final["attention_state_coverage"]["complete_attention_state"])

    def test_mid_decoder_failure_aborts_token_without_committing_partial_state(self):
        provider = FakeProvider(fail_at=37)
        bank = KimiIncrementalStateBank()
        with self._small_state_geometry():
            decoder = KimiIncrementalDecoder(provider, final_weights(), hidden_size=HIDDEN, state_bank=bank)
            with self.assertRaises(KimiIncrementalDecoderError):
                decoder.step(30, [0.1, 0.2, 0.3, 0.4])
        self.assertEqual(bank.token_history, [])
        self.assertEqual(bank.next_position, 0)
        self.assertFalse(bank.has_pending_token)
        self.assertEqual(len(bank._kda_states), 0)
        self.assertEqual(len(bank._dsa_states), 0)

    def test_invalid_embedding_does_not_open_token_transaction(self):
        provider = FakeProvider()
        bank = KimiIncrementalStateBank()
        with self._small_state_geometry():
            decoder = KimiIncrementalDecoder(provider, final_weights(), hidden_size=HIDDEN, state_bank=bank)
            with self.assertRaises(KimiIncrementalDecoderError):
                decoder.step(30, [float('nan')] * HIDDEN)
        self.assertEqual(bank.token_history, [])
        self.assertFalse(bank.has_pending_token)

if __name__ == '__main__':
    unittest.main(verbosity=2)