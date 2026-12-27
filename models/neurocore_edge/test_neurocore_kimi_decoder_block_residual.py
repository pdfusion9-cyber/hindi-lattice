from __future__ import annotations

import unittest

from neurocore_kimi_decoder_block_residual import (
    KimiDecoderBlockResidualRuntime,
    KimiDecoderFinalResidualWeights,
    KimiDecoderLayerResidualWeights,
    KimiDecoderResidualError,
    KimiDecoderResidualState,
    attn_residual_mix,
)


def layer_weights(width: int = 2) -> KimiDecoderLayerResidualWeights:
    ones = [1.0] * width
    zeros = [0.0] * width
    return KimiDecoderLayerResidualWeights(
        input_norm=ones,
        attention_res_norm=zeros,
        attention_res_projection=zeros,
        post_attention_norm=ones,
        mlp_res_norm=zeros,
        mlp_res_projection=zeros,
    )


def final_weights(width: int = 2) -> KimiDecoderFinalResidualWeights:
    return KimiDecoderFinalResidualWeights(
        output_res_norm=[0.0] * width,
        output_res_projection=[0.0] * width,
        model_norm=[1.0] * width,
    )


class AttnResMathTests(unittest.TestCase):
    def test_mix_uses_raw_sources_but_normalized_sources_for_scores(self):
        mixed, updated, bank = attn_residual_mix(
            prefix_sum=[[2.0, 0.0]],
            delta=[[0.0, 2.0]],
            block_residual=[[[0.0, 2.0]]],
            num_blocks=1,
            norm_weight=[0.0, 0.0],
            projection_weight=[0.0, 0.0],
            output_norm_weight=None,
        )
        self.assertEqual(updated, [[2.0, 2.0]])
        self.assertEqual(bank, [[[0.0, 2.0]]])
        self.assertAlmostEqual(mixed[0][0], 1.0)
        self.assertAlmostEqual(mixed[0][1], 2.0)

    def test_delta_is_added_before_anchor_write(self):
        _, updated, bank = attn_residual_mix(
            prefix_sum=[[1.0, 2.0]],
            delta=[[3.0, 4.0]],
            block_residual=[],
            num_blocks=0,
            block_write_index=0,
            norm_weight=[1.0, 1.0],
            projection_weight=[0.0, 0.0],
            output_norm_weight=None,
        )
        self.assertEqual(updated, [[4.0, 6.0]])
        self.assertEqual(bank, [[[4.0, 6.0]]])

    def test_bad_num_blocks_and_non_finite_values_are_rejected(self):
        with self.assertRaises(KimiDecoderResidualError):
            attn_residual_mix(
                [[1.0, 2.0]], None, [], num_blocks=1,
                norm_weight=[1.0, 1.0], projection_weight=[0.0, 0.0],
                output_norm_weight=None,
            )
        with self.assertRaises(KimiDecoderResidualError):
            attn_residual_mix(
                [[1.0, float("nan")]], None, [], num_blocks=0,
                norm_weight=[1.0, 1.0], projection_weight=[0.0, 0.0],
                output_norm_weight=None,
            )


class DecoderResidualStateTests(unittest.TestCase):
    def test_layer_zero_writes_anchor_and_returns_mlp_as_pending_delta(self):
        runtime = KimiDecoderBlockResidualRuntime(hidden_size=2, block_size=12, layer_count=93)
        state = KimiDecoderResidualState.from_embeddings([[2.0, 0.0]], hidden_size=2)
        result = runtime.forward(
            None, layer_index=0, state=state, weights=layer_weights(),
            attention=lambda rows: [[1.0, 0.0]],
            mlp_or_moe=lambda rows: [[0.0, 1.0]],
        )
        self.assertEqual(result["status"], "PASS_KIMI_DECODER_ATTNRES_LAYER")
        self.assertTrue(result["block_boundary"])
        self.assertEqual(result["block_residual_anchor_count"], 1)
        self.assertEqual(state.block_residual, [[[2.0, 0.0]]])
        self.assertEqual(result["pending_mlp_delta"], [[0.0, 1.0]])
        self.assertEqual(state.next_layer_index, 1)

    def test_non_boundary_accumulates_prior_mlp_delta_before_attention(self):
        runtime = KimiDecoderBlockResidualRuntime(hidden_size=2, block_size=12, layer_count=93)
        state = KimiDecoderResidualState.from_embeddings([[2.0, 0.0]], hidden_size=2)
        runtime.forward(
            None, layer_index=0, state=state, weights=layer_weights(),
            attention=lambda rows: [[1.0, 0.0]],
            mlp_or_moe=lambda rows: [[0.0, 1.0]],
        )
        seen_attention = []
        result = runtime.forward(
            [[0.0, 1.0]], layer_index=1, state=state, weights=layer_weights(),
            attention=lambda rows: seen_attention.append(rows) or [[0.5, 0.5]],
            mlp_or_moe=lambda rows: [[0.25, 0.25]],
        )
        self.assertFalse(result["block_boundary"])
        self.assertEqual(len(seen_attention), 1)
        self.assertEqual(state.next_layer_index, 2)
        self.assertEqual(result["block_residual_anchor_count"], 1)
        self.assertEqual(result["pending_mlp_delta"], [[0.25, 0.25]])

    def test_layer_twelve_starts_second_block_and_writes_second_anchor(self):
        runtime = KimiDecoderBlockResidualRuntime(hidden_size=2, block_size=12, layer_count=93)
        state = KimiDecoderResidualState.from_embeddings([[1.0, 1.0]], hidden_size=2)
        pending = None
        expected_second_anchor = None
        for layer in range(13):
            if layer == 12:
                expected_second_anchor = [
                    [a + b for a, b in zip(prefix_row, pending_row)]
                    for prefix_row, pending_row in zip(state.prefix_sum, pending)
                ]
            result = runtime.forward(
                pending, layer_index=layer, state=state, weights=layer_weights(),
                attention=lambda rows: [[0.1, 0.2]],
                mlp_or_moe=lambda rows: [[0.3, 0.4]],
            )
            pending = result["pending_mlp_delta"]
        self.assertTrue(result["block_boundary"])
        self.assertEqual(state.next_layer_index, 13)
        self.assertEqual(len(state.block_residual), 2)
        self.assertEqual(state.block_residual[1], expected_second_anchor)

    def test_layer_order_and_missing_pending_delta_are_rejected(self):
        runtime = KimiDecoderBlockResidualRuntime(hidden_size=2, block_size=12, layer_count=93)
        state = KimiDecoderResidualState.from_embeddings([[1.0, 0.0]], hidden_size=2)
        with self.assertRaises(KimiDecoderResidualError):
            runtime.forward(
                None, layer_index=1, state=state, weights=layer_weights(),
                attention=lambda rows: rows, mlp_or_moe=lambda rows: rows,
            )
        runtime.forward(
            None, layer_index=0, state=state, weights=layer_weights(),
            attention=lambda rows: rows, mlp_or_moe=lambda rows: rows,
        )
        with self.assertRaises(KimiDecoderResidualError):
            runtime.forward(
                None, layer_index=1, state=state, weights=layer_weights(),
                attention=lambda rows: rows, mlp_or_moe=lambda rows: rows,
            )

    def test_full_93_layer_residual_state_finalizes_eight_anchors(self):
        runtime = KimiDecoderBlockResidualRuntime(hidden_size=2, block_size=12, layer_count=93)
        state = KimiDecoderResidualState.from_embeddings([[0.5, 1.5]], hidden_size=2)
        pending = None
        for layer in range(93):
            result = runtime.forward(
                pending, layer_index=layer, state=state, weights=layer_weights(),
                attention=lambda rows: [[0.01, 0.02]],
                mlp_or_moe=lambda rows: [[0.03, 0.04]],
            )
            pending = result["pending_mlp_delta"]
        self.assertEqual(state.next_layer_index, 93)
        self.assertEqual(len(state.block_residual), 8)
        final = runtime.finalize(pending, state=state, weights=final_weights())
        self.assertEqual(final["status"], "PASS_KIMI_DECODER_FINAL_ATTNRES")
        self.assertEqual(final["block_anchor_count"], 8)
        self.assertEqual(len(final["output"]), 1)
        self.assertEqual(len(final["output"][0]), 2)

    def test_finalize_before_all_layers_is_rejected(self):
        runtime = KimiDecoderBlockResidualRuntime(hidden_size=2, block_size=12, layer_count=93)
        state = KimiDecoderResidualState.from_embeddings([[0.5, 1.5]], hidden_size=2)
        with self.assertRaises(KimiDecoderResidualError):
            runtime.finalize([[0.0, 0.0]], state=state, weights=final_weights())


if __name__ == "__main__":
    unittest.main()
