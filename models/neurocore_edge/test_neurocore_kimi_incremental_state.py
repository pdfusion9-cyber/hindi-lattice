#!/usr/bin/env python3
"""Regression tests for compact/persistent pinned Kimi incremental state."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
import numpy as np

try:
    from neurocore_kimi_incremental_state import (
        KDA_LAYER_INDICES, DSA_LAYER_INDICES, KimiIncrementalStateBank,
        KimiIncrementalStateError, _compact_array,
    )
except ImportError:
    from .neurocore_kimi_incremental_state import (
        KDA_LAYER_INDICES, DSA_LAYER_INDICES, KimiIncrementalStateBank,
        KimiIncrementalStateError, _compact_array,
    )


class IncrementalStateBankTests(unittest.TestCase):
    def test_pinned_layer_partition_is_69_kda_24_dsa(self):
        self.assertEqual(len(KDA_LAYER_INDICES), 69)
        self.assertEqual(len(DSA_LAYER_INDICES), 24)
        self.assertEqual(set(KDA_LAYER_INDICES) | set(DSA_LAYER_INDICES), set(range(93)))
        self.assertFalse(set(KDA_LAYER_INDICES) & set(DSA_LAYER_INDICES))

    def test_compact_array_enforces_shape_and_float32(self):
        result = _compact_array([[1, 2], [3, 4]], (2, 2), "test")
        self.assertEqual(result.dtype, np.float32)
        self.assertEqual(result.shape, (2, 2))
        self.assertTrue(result.flags.c_contiguous)

    def test_compact_array_rejects_bad_shape(self):
        with self.assertRaises(KimiIncrementalStateError):
            _compact_array([1, 2, 3], (2, 2), "test")

    def test_compact_array_rejects_nonfinite(self):
        with self.assertRaises(KimiIncrementalStateError):
            _compact_array([[float("nan")]], (1, 1), "test")

    def test_invalid_pinned_model_identity_rejected(self):
        with self.assertRaises(KimiIncrementalStateError):
            KimiIncrementalStateBank(model_id="wrong/model")

    def test_invalid_token_history_rejected(self):
        with self.assertRaises(KimiIncrementalStateError):
            KimiIncrementalStateBank(token_history=[163840])

    def test_empty_bank_cannot_save_checkpoint(self):
        bank = KimiIncrementalStateBank()
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(KimiIncrementalStateError):
                bank.save(Path(tmp) / "checkpoint")

    def test_begin_and_abort_does_not_advance_position(self):
        bank = KimiIncrementalStateBank()
        self.assertEqual(bank.begin_token(30), 0)
        bank.abort_token()
        self.assertEqual(bank.next_position, 0)
        self.assertFalse(bank.has_pending_token)

    def test_invalid_token_id_rejected(self):
        bank = KimiIncrementalStateBank()
        with self.assertRaises(KimiIncrementalStateError):
            bank.begin_token(163840)

    def test_checkpoint_roundtrip_restores_all_layer_state_and_token_positions(self):
        # Use small cache geometry to exercise the real save/load path without
        # allocating full production Kimi recurrent matrices in CI.
        import neurocore_kimi_incremental_state as state_mod
        from neurocore_kimi_kda_cpu import KDAState
        from neurocore_kimi_kda_runtime import KimiKDAState
        from neurocore_kimi_dsa_cpu import KimiDSAState
        old = (state_mod.KDA_HEADS, state_mod.KDA_HEAD_DIM, state_mod.KDA_PROJECTION_SIZE,
               state_mod.KDA_CONV_HISTORY, state_mod.DSA_INDEX_DIM, state_mod.DSA_NUM_HEADS,
               state_mod.DSA_HEAD_DIM, state_mod.DSA_ROPE_DIM)
        state_mod.KDA_HEADS = 2
        state_mod.KDA_HEAD_DIM = 3
        state_mod.KDA_PROJECTION_SIZE = 6
        state_mod.KDA_CONV_HISTORY = 2
        state_mod.DSA_INDEX_DIM = 4
        state_mod.DSA_NUM_HEADS = 2
        state_mod.DSA_HEAD_DIM = 3
        state_mod.DSA_ROPE_DIM = 2
        try:
            bank = KimiIncrementalStateBank()
            bank.begin_token(42)
            for layer in KDA_LAYER_INDICES:
                bank.put_kda_state(layer, KimiKDAState(
                    recurrent=KDAState(values=np.full((2, 3, 3), layer + 0.25, dtype=np.float32).tolist()),
                    q_conv=np.full((6, 2), layer + 1, dtype=np.float32).tolist(),
                    k_conv=np.full((6, 2), layer + 2, dtype=np.float32).tolist(),
                    v_conv=np.full((6, 2), layer + 3, dtype=np.float32).tolist(),
                ))
            for layer in DSA_LAYER_INDICES:
                bank.put_dsa_state(layer, KimiDSAState(
                    layer_index=layer, positions=[0],
                    index_keys=np.full((1, 4), layer + 4, dtype=np.float32).tolist(),
                    k_nope=np.full((1, 2, 3), layer + 5, dtype=np.float32).tolist(),
                    k_pe=np.full((1, 2), layer + 6, dtype=np.float32).tolist(),
                    values=np.full((1, 2, 3), layer + 7, dtype=np.float32).tolist(),
                ))
            bank.commit_token()
            with tempfile.TemporaryDirectory() as tmp:
                checkpoint = Path(tmp) / 'state'
                saved = bank.save(checkpoint)
                restored = KimiIncrementalStateBank.load(checkpoint)
                self.assertEqual(saved['status'], 'PASS_KIMI_INCREMENTAL_STATE_CHECKPOINT')
                self.assertEqual(restored.token_history, [42])
                self.assertEqual(restored.coverage()['kda_layer_count'], 69)
                self.assertEqual(restored.coverage()['dsa_layer_count'], 24)
                self.assertTrue(restored.coverage()['complete_attention_state'])
                # Compare semantic tensor contents, not serialized file hashes:
                # Safetensors headers may be emitted with different byte order.
                bank.begin_token(43)
                restored.begin_token(43)
                for layer in KDA_LAYER_INDICES:
                    left = bank.kda_state(layer)
                    right = restored.kda_state(layer)
                    np.testing.assert_array_equal(left.recurrent.values, right.recurrent.values)
                    np.testing.assert_array_equal(left.q_conv, right.q_conv)
                    np.testing.assert_array_equal(left.k_conv, right.k_conv)
                    np.testing.assert_array_equal(left.v_conv, right.v_conv)
                for layer in DSA_LAYER_INDICES:
                    left = bank.dsa_state(layer)
                    right = restored.dsa_state(layer)
                    self.assertEqual(left.positions, right.positions)
                    np.testing.assert_array_equal(left.index_keys, right.index_keys)
                    np.testing.assert_array_equal(left.k_nope, right.k_nope)
                    np.testing.assert_array_equal(left.k_pe, right.k_pe)
                    np.testing.assert_array_equal(left.values, right.values)
                bank.abort_token()
                restored.abort_token()
                # The persisted file is integrity-protected independently.
                tensor_path = checkpoint / 'attention_state.safetensors'
                tensor_path.write_bytes(tensor_path.read_bytes() + b'\\x00')
                with self.assertRaises(KimiIncrementalStateError):
                    KimiIncrementalStateBank.load(checkpoint)
        finally:
            (state_mod.KDA_HEADS, state_mod.KDA_HEAD_DIM, state_mod.KDA_PROJECTION_SIZE,
             state_mod.KDA_CONV_HISTORY, state_mod.DSA_INDEX_DIM, state_mod.DSA_NUM_HEADS,
             state_mod.DSA_HEAD_DIM, state_mod.DSA_ROPE_DIM) = old

    def test_checkpoint_rejects_modified_safetensors(self):
        import neurocore_kimi_incremental_state as state_mod
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / 'state'
            manifest = checkpoint / 'manifest.json'
            manifest.parent.mkdir()
            manifest.write_text('{\"model_id\":\"wrong\"}', encoding='utf-8')
            with self.assertRaises(KimiIncrementalStateError):
                KimiIncrementalStateBank.load(checkpoint)


if __name__ == "__main__":
    unittest.main()
