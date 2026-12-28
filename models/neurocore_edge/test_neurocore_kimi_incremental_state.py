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


if __name__ == "__main__":
    unittest.main()
