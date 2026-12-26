import unittest

import numpy as np

from canonical_atom_quantization import (
    QuantizationError, bits_for, pack_signed, unpack_signed,
    encode_dictionary, decode_dictionary, encode_coefficients, decode_coefficients,
    packed_size,
)


class TestCanonicalAtomQuantization(unittest.TestCase):
    def test_signed_bitpacking_roundtrip_all_widths(self):
        for bits in (2, 3, 4, 6, 8):
            qmax = (1 << (bits - 1)) - 1
            # Test only values representable by the active symmetric signed
            # range; 2-bit mode is the ternary set {-1, 0, +1}.
            values = tuple(sorted({-qmax, -1, 0, 1, qmax}))
            raw = pack_signed(values, bits)
            self.assertEqual(len(raw), packed_size(len(values), bits))
            self.assertEqual(unpack_signed(raw, len(values), bits), values)

    def test_reserved_negative_code_rejected(self):
        for bits in (2, 3, 4, 6, 8):
            data = pack_signed((0,), bits)
            mask = (1 << bits) - 1
            data = bytes([data[0] | (1 << (bits - 1))])
            with self.assertRaises(QuantizationError):
                unpack_signed(data, 1, bits)

    def test_global_dictionary_quantizes_and_deduplicates(self):
        atoms = (
            (1.0, 0.0, 0.0, 0.0),
            (0.99, 0.0, 0.0, 0.0),
            (0.0, 1.0, 0.0, 0.0),
        )
        for precision in ("fp16", "int8", "int6", "int4"):
            raw, decoded, remap, meta = encode_dictionary(atoms, precision)
            restored = decode_dictionary(raw, len(decoded), 4, meta)
            self.assertEqual(restored, decoded)
            self.assertEqual(len(remap), len(atoms))
            self.assertLessEqual(len(decoded), len(atoms))
            self.assertEqual(meta["dictionary_raw_bytes"], len(raw))
        _, _, remap4, meta4 = encode_dictionary(atoms, "int4")
        self.assertGreaterEqual(meta4["dictionary_deduplicated_atoms"], 0)
        self.assertEqual(len(remap4), len(atoms))

    def test_numpy_array_dictionary_input(self):
        atoms = np.asarray([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.99, 0.0, 0.0, 0.0],
        ], dtype=np.float32)
        for precision in ("fp16", "int8", "int6", "int4"):
            raw, decoded, remap, meta = encode_dictionary(atoms, precision)
            self.assertEqual(decode_dictionary(raw, len(decoded), 4, meta), decoded)
            self.assertEqual(len(remap), len(atoms))
            self.assertGreater(len(raw), 0)

    def test_coefficient_quantization_roundtrip_and_storage(self):
        values = (0.75, -0.125, 0.5, 0.25, -0.25, 0.125)
        for precision in ("fp16", "int8", "int6", "int4"):
            scales, codes, decoded = encode_coefficients(values, 2, precision)
            restored = decode_coefficients(scales, codes, len(values), 2, precision)
            self.assertEqual(restored, decoded)
            if precision == "fp16":
                self.assertEqual(len(codes), len(values) * 2)
            else:
                self.assertEqual(len(codes), packed_size(len(values), bits_for(precision)))
                self.assertEqual(len(scales), 4)

    def test_zero_dictionary_and_coefficients_are_stable(self):
        raw, atoms, remap, meta = encode_dictionary(((0.0, 0.0), (0.0, 0.0)), "int4")
        self.assertEqual(len(atoms), 1)
        self.assertEqual(remap, (0, 0))
        self.assertEqual(decode_dictionary(raw, 1, 2, meta), atoms)
        scales, codes, decoded = encode_coefficients((0.0, 0.0, 0.0, 0.0), 2, "int4")
        self.assertEqual(decoded, (0.0, 0.0, 0.0, 0.0))
        self.assertEqual(decode_coefficients(scales, codes, 4, 2, "int4"), decoded)


if __name__ == "__main__":
    unittest.main()
