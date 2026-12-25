from __future__ import annotations

import random
import unittest

from canonical_atom_sharing import CanonicalAtomError, TensorPayload, decode_tensors, encode_tensors


class CanonicalAtomSharingTests(unittest.TestCase):
    def test_exact_duplicate_atoms_are_shared_across_tensors(self):
        a, b = b"A" * 8, b"B" * 8
        tensors = [
            TensorPayload("layer.0.weight", "uint8", (4, 8), a + b + a + b, 1),
            TensorPayload("layer.1.weight", "uint8", (2, 8), b + a, 1),
        ]
        encoded = encode_tensors(tensors, atom_bytes=8)
        decoded = decode_tensors(encoded.data)
        self.assertEqual(encoded.stats["unique_atoms"], 2)
        self.assertEqual(encoded.stats["references"], 6)
        self.assertEqual(encoded.stats["duplicate_references"], 4)
        for tensor in tensors:
            self.assertEqual(decoded[tensor.name].raw, tensor.raw)

    def test_partial_final_atom_round_trips_bit_exactly(self):
        tensor = TensorPayload("tail", "uint8", (13,), b"hello world!!", 1)
        restored = decode_tensors(encode_tensors([tensor], atom_bytes=8).data)["tail"]
        self.assertEqual(restored.raw, tensor.raw)
        self.assertEqual(restored.shape, tensor.shape)
        self.assertEqual(restored.dtype, tensor.dtype)

    def test_raw_float_payload_round_trips_without_numeric_conversion(self):
        raw = bytes.fromhex("0000803f000000800000c07f")
        tensor = TensorPayload("f32", "float32-le", (3,), raw, 4)
        restored = decode_tensors(encode_tensors([tensor], atom_bytes=8).data)["f32"]
        self.assertEqual(restored.raw, raw)

    def test_unique_atoms_can_expand_archive_instead_of_compressing(self):
        raw = random.Random(20261225).randbytes(64 * 8)
        tensor = TensorPayload("unique", "uint8", (len(raw),), raw, 1)
        encoded = encode_tensors([tensor], atom_bytes=8)
        self.assertEqual(decode_tensors(encoded.data)["unique"].raw, raw)
        self.assertEqual(encoded.stats["unique_atoms"], 64)
        self.assertLess(encoded.stats["compression_ratio"], 1.0)

    def test_rejects_shape_mismatch(self):
        with self.assertRaises(CanonicalAtomError):
            encode_tensors([TensorPayload("bad", "uint8", (10,), b"short", 1)], atom_bytes=8)

    def test_rejects_empty_tensors(self):
        with self.assertRaises(CanonicalAtomError):
            encode_tensors([TensorPayload("empty", "uint8", (0,), b"", 1)], atom_bytes=8)

    def test_rejects_duplicate_names(self):
        tensors = [
            TensorPayload("same", "uint8", (8,), b"12345678", 1),
            TensorPayload("same", "uint8", (8,), b"abcdefgh", 1),
        ]
        with self.assertRaises(CanonicalAtomError):
            encode_tensors(tensors, atom_bytes=8)

    def test_rejects_corrupted_archive(self):
        encoded = bytearray(encode_tensors([TensorPayload("x", "uint8", (8,), b"12345678", 1)], atom_bytes=8).data)
        encoded[-1] ^= 0x01
        with self.assertRaises(CanonicalAtomError):
            decode_tensors(bytes(encoded))


if __name__ == "__main__":
    unittest.main()
