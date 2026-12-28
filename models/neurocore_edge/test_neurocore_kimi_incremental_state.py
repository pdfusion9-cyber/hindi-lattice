#!/usr/bin/env python3
"""Regression tests for transactional pinned Kimi incremental attention state."""
from __future__ import annotations

import unittest

try:
    from neurocore_kimi_incremental_state import (
        KDA_LAYER_INDICES, DSA_LAYER_INDICES, KimiIncrementalStateBank,
        KimiIncrementalStateError,
    )
    from neurocore_kimi_kda_runtime import KimiKDAState
    from neurocore_kimi_dsa_cpu import KimiDSAState
except ImportError:
    from .neurocore_kimi_incremental_state import (
        KDA_LAYER_INDICES, DSA_LAYER_INDICES, KimiIncrementalStateBank,
        KimiIncrementalStateError,
    )
    from .neurocore_kimi_kda_runtime import KimiKDAState
    from .neurocore_kimi_dsa_cpu import KimiDSAState


def fake_kda_state():
    return KimiKDAState(
        recurrent=type("R", (), {"validate": lambda self, *args: None})(),
        q_conv=[], k_conv=[], v_conv=[],
    )


def fake_dsa_state(layer, position):
    positions = list(range(position + 1))
    return KimiDSAState(
        layer_index=layer, positions=positions,
        index_keys=[[0.0] for _ in positions],
        k_nope=[[[0.0]] for _ in positions],
        k_pe=[[0.0] for _ in positions],
        values=[[[0.0]] for _ in positions],
    )


class IncrementalStateBankTests(unittest.TestCase):
    def test_pinned_layer_partition_is_69_kda_24_dsa(self):
        self.assertEqual(len(KDA_LAYER_INDICES), 69)
        self.assertEqual(len(DSA_LAYER_INDICES), 24)
        self.assertEqual(set(KDA_LAYER_INDICES) | set(DSA_LAYER_INDICES), set(range(93)))
        self.assertFalse(set(KDA_LAYER_INDICES) & set(DSA_LAYER_INDICES))

    def test_begin_token_and_commit_requires_all_layers(self):
        bank = KimiIncrementalStateBank()
        self.assertEqual(bank.begin_token(30), 0)
        for layer in KDA_LAYER_INDICES:
            bank.put_kda_state(layer, fake_kda_state())
        for layer in DSA_LAYER_INDICES:
            bank.put_dsa_state(layer, fake_dsa_state(layer, 0))
        self.assertEqual(bank.commit_token(), 1)
        self.assertEqual(bank.token_history, [30])
        self.assertTrue(bank.coverage()["complete_attention_state"])

    def test_incomplete_token_cannot_commit(self):
        bank = KimiIncrementalStateBank()
        bank.begin_token(30)
        with self.assertRaises(KimiIncrementalStateError):
            bank.commit_token()
        self.assertTrue(bank.has_pending_token)

    def test_abort_discards_pending_state_and_does_not_advance(self):
        bank = KimiIncrementalStateBank()
        bank.begin_token(30)
        bank.abort_token()
        self.assertEqual(bank.next_position, 0)
        self.assertFalse(bank.has_pending_token)

    def test_duplicate_layer_update_rejected(self):
        bank = KimiIncrementalStateBank()
        bank.begin_token(30)
        bank.put_kda_state(KDA_LAYER_INDICES[0], fake_kda_state())
        with self.assertRaises(KimiIncrementalStateError):
            bank.put_kda_state(KDA_LAYER_INDICES[0], fake_kda_state())

    def test_wrong_attention_family_rejected(self):
        bank = KimiIncrementalStateBank()
        bank.begin_token(30)
        with self.assertRaises(KimiIncrementalStateError):
            bank.put_kda_state(DSA_LAYER_INDICES[0], fake_kda_state())
        with self.assertRaises(KimiIncrementalStateError):
            bank.put_dsa_state(KDA_LAYER_INDICES[0], fake_dsa_state(KDA_LAYER_INDICES[0], 0))

    def test_dsa_positions_must_match_token_step(self):
        bank = KimiIncrementalStateBank()
        bank.begin_token(30)
        with self.assertRaises(KimiIncrementalStateError):
            bank.put_dsa_state(DSA_LAYER_INDICES[0], fake_dsa_state(DSA_LAYER_INDICES[0], 1))

    def test_invalid_token_id_rejected(self):
        bank = KimiIncrementalStateBank()
        with self.assertRaises(KimiIncrementalStateError):
            bank.begin_token(163840)

    def test_nested_begin_rejected(self):
        bank = KimiIncrementalStateBank()
        bank.begin_token(30)
        with self.assertRaises(KimiIncrementalStateError):
            bank.begin_token(31)


if __name__ == "__main__":
    unittest.main()
