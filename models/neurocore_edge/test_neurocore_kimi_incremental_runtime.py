#!/usr/bin/env python3
"""Exercise the actual Kimi KDA/DSA runtime classes in the incremental driver.

All projection tensors are deterministic zero-valued test doubles with tiny
geometry. This validates real kernel interfaces/state handoff, not checkpoint
weight correctness or text generation.
"""
from __future__ import annotations

import math
import unittest
from unittest.mock import patch

import neurocore_kimi_incremental_state as state_mod
import neurocore_kimi_kda_runtime as kda_mod
import neurocore_kimi_dsa_cpu as dsa_mod
from neurocore_kimi_incremental_state import KDA_LAYER_INDICES, DSA_LAYER_INDICES, KimiIncrementalStateBank
from neurocore_kimi_incremental_decoder import KimiIncrementalDecoder
from neurocore_kimi_decoder_block_residual import KimiDecoderLayerResidualWeights, KimiDecoderFinalResidualWeights
from neurocore_kimi_kda_runtime import KimiKDAProjectionRuntime, KimiKDATensorKeys
from neurocore_kimi_dsa_cpu import KimiDSAAttentionRuntime, KimiDSAProjectionKeys

HIDDEN = 4

class ZeroTensorRuntime:
    def __init__(self):
        self.shapes = {}

    def add(self, keys, shapes):
        for key, shape in zip(keys, shapes):
            self.shapes[key] = list(shape)

    def native_tensor_shape(self, key):
        return self.shapes[key]

    def native_tensor_values(self, key):
        return [0.0] * math.prod(self.shapes[key])

    def native_vector(self, key):
        return self.native_tensor_values(key)

    def native_matmul(self, key, rows):
        width = self.shapes[key][0]
        return [[0.0] * width for _ in rows]

def make_kda(layer, tensor_runtime):
    prefix = f'test.layer.{layer}.kda.'
    names = [prefix + name for name in ('q', 'k', 'v', 'qconv', 'kconv', 'vconv', 'fa', 'fb', 'beta', 'alog', 'dt', 'gate', 'onorm', 'out')]
    shapes = [
        [4, HIDDEN], [4, HIDDEN], [4, HIDDEN],
        [4, 1, 2], [4, 1, 2], [4, 1, 2],
        [2, HIDDEN], [4, 2], [2, HIDDEN], [2], [4],
        [4, HIDDEN], [2], [HIDDEN, 4],
    ]
    tensor_runtime.add(names, shapes)
    keys = KimiKDATensorKeys(*names)
    return KimiKDAProjectionRuntime(
        tensor_runtime, keys, layer_index=layer, hidden_size=HIDDEN,
        num_heads=2, head_dim=2, conv_kernel_size=2,
    )

def make_dsa(layer, tensor_runtime):
    prefix = f'test.layer.{layer}.dsa.'
    names = [prefix + name for name in ('qa', 'qb', 'kva', 'kvb', 'gate', 'out', 'iq', 'ik', 'iw', 'inorm', 'qanorm', 'kvanorm', 'iknormw', 'iknormb')]
    shapes = [
        [2, HIDDEN], [8, 2], [4, HIDDEN], [8, 2], [4, HIDDEN], [HIDDEN, 4],
        [4, 2], [2, HIDDEN], [2, HIDDEN], [HIDDEN], [2], [2], [2], [2],
    ]
    tensor_runtime.add(names, shapes)
    keys = KimiDSAProjectionKeys(*names)
    return KimiDSAAttentionRuntime(tensor_runtime, keys, layer_index=layer, index_topk=4)

class ActualAttentionRuntimeDriverTests(unittest.TestCase):
    def test_actual_kda_dsa_classes_execute_two_tokens_through_all_layers(self):
        state_overrides = {
            'KDA_HEADS': 2, 'KDA_HEAD_DIM': 2, 'KDA_PROJECTION_SIZE': 4,
            'KDA_CONV_HISTORY': 1, 'DSA_INDEX_DIM': 2, 'DSA_NUM_HEADS': 2,
            'DSA_HEAD_DIM': 2, 'DSA_ROPE_DIM': 2,
        }
        dsa_overrides = {
            'HIDDEN_SIZE': HIDDEN, 'NUM_HEADS': 2, 'Q_LORA_RANK': 2, 'KV_LORA_RANK': 2,
            'QK_NOPE_DIM': 2, 'QK_ROPE_DIM': 2, 'V_HEAD_DIM': 2,
            'INDEX_HEADS': 2, 'INDEX_HEAD_DIM': 2, 'INDEX_TOPK': 4,
        }
        tensor_runtime = ZeroTensorRuntime()
        provider_map = {}
        for layer in range(93):
            if layer in KDA_LAYER_INDICES:
                provider_map[layer] = make_kda(layer, tensor_runtime)
            else:
                provider_map[layer] = make_dsa(layer, tensor_runtime)

        weights = KimiDecoderLayerResidualWeights(
            input_norm=[1.0] * HIDDEN, attention_res_norm=[1.0] * HIDDEN,
            attention_res_projection=[0.1] * HIDDEN, post_attention_norm=[1.0] * HIDDEN,
            mlp_res_norm=[1.0] * HIDDEN, mlp_res_projection=[0.1] * HIDDEN,
        )
        final = KimiDecoderFinalResidualWeights(
            output_res_norm=[1.0] * HIDDEN, output_res_projection=[0.1] * HIDDEN,
            model_norm=[1.0] * HIDDEN,
        )
        def context(layer):
            return {
                'residual_weights': weights,
                'attention_runtime': provider_map[layer],
                'mlp_or_moe': lambda rows: [[0.0] * HIDDEN for _ in rows],
            }

        with patch.multiple(state_mod, **state_overrides), patch.multiple(dsa_mod, **dsa_overrides):
            bank = KimiIncrementalStateBank()
            decoder = KimiIncrementalDecoder(context, final, hidden_size=HIDDEN, state_bank=bank)
            first = decoder.step(7, [0.2, -0.1, 0.3, 0.4])
            second = decoder.step(8, [0.1, 0.2, -0.2, 0.5])

        for result, token_position in ((first, 0), (second, 1)):
            self.assertEqual(result['status'], 'PASS_KIMI_INCREMENTAL_93_LAYER_TOKEN_STEP')
            self.assertEqual(result['executed_layer_count'], 93)
            self.assertEqual(result['position'], token_position)
            self.assertTrue(result['attention_state_coverage']['complete_attention_state'])
        self.assertEqual(bank.token_history, [7, 8])

        # The real KDA runtime returns populated recurrent and convolution state.
        for layer in KDA_LAYER_INDICES:
            state = bank._kda_states[layer]
            self.assertEqual(state.recurrent.values.shape, (2, 2, 2))
            self.assertEqual(state.q_conv.shape, (4, 1))
        # The real DSA runtime advances all per-layer cache positions twice.
        for layer in DSA_LAYER_INDICES:
            state = bank._dsa_states[layer]
            self.assertEqual(state.positions, [0, 1])
            self.assertEqual(state.index_keys.shape, (2, 2))
            self.assertEqual(state.values.shape, (2, 2, 2))

if __name__ == '__main__':
    unittest.main(verbosity=2)