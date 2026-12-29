import unittest
import numpy as np
from neurocore_kimi_family_structure_probe import pack_signed, tile_quant


class FamilyStructureProbeTests(unittest.TestCase):
    @staticmethod
    def unpack(raw, count, bits):
        values = []
        accumulator = 0
        pending = 0
        cursor = 0
        mask = (1 << bits) - 1
        sign = 1 << (bits - 1)
        for _ in range(count):
            while pending < bits:
                accumulator |= raw[cursor] << pending
                pending += 8
                cursor += 1
            code = accumulator & mask
            accumulator >>= bits
            pending -= bits
            values.append(code - (1 << bits) if code & sign else code)
        return values

    def test_pack_signed_roundtrip_supported_widths(self):
        rng = np.random.default_rng(7)
        for bits in (2, 4, 6, 8, 10, 12):
            qmax = (1 << (bits - 1)) - 1
            values = rng.integers(-qmax, qmax + 1, size=101, dtype=np.int32)
            raw = pack_signed(values, bits)
            self.assertEqual(len(raw), (len(values) * bits + 7) // 8)
            self.assertEqual(self.unpack(raw, len(values), bits), values.tolist())

    def test_tile_quant_accounting(self):
        rng = np.random.default_rng(8)
        values = rng.normal(size=(4, 128)).astype(np.float32)
        raw, sse, energy, count = tile_quant(values, 8)
        self.assertEqual(count, 512)
        self.assertEqual(len(raw), 16 * 2 + (count * 8 + 7) // 8)
        self.assertGreater(energy, 0.0)
        self.assertGreaterEqual(sse, 0.0)
        self.assertTrue(np.isfinite(sse))
        self.assertTrue(np.isfinite(energy))

    def test_12bit_error_is_below_4bit_error(self):
        rng = np.random.default_rng(9)
        values = rng.normal(size=(8, 256)).astype(np.float32)
        four_bit = tile_quant(values, 4)
        twelve_bit = tile_quant(values, 12)
        self.assertEqual(four_bit[3], twelve_bit[3])
        self.assertLess(twelve_bit[1], four_bit[1])
        self.assertGreater(len(twelve_bit[0]), len(four_bit[0]))

if __name__ == "__main__":
    unittest.main(verbosity=2)
