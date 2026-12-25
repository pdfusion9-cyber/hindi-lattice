import unittest
from kimi_mxfp4_global_lossless_benchmark import (
    build_canonical_code_lengths, canonical_codes, huffman_encode,
    huffman_decode, pack_nibbles,
)

class TestGlobalLosslessBenchmark(unittest.TestCase):
    def test_canonical_huffman_roundtrip_all_symbols(self):
        raw=bytes([0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15]*20)
        counts=[raw.count(bytes([x])) for x in range(16)]
        lengths=build_canonical_code_lengths(counts)
        encoded,bits=huffman_encode(raw,lengths)
        decoded=huffman_decode(encoded,bits,lengths,len(raw))
        self.assertEqual(decoded,raw)

    def test_one_symbol_roundtrip(self):
        raw=b'\x07'*500
        counts=[0]*16; counts[7]=len(raw)
        lengths=build_canonical_code_lengths(counts)
        encoded,bits=huffman_encode(raw,lengths)
        self.assertEqual(huffman_decode(encoded,bits,lengths,len(raw)),raw)

    def test_nibble_pack_low_then_high(self):
        self.assertEqual(pack_nibbles(bytes([1,2,15,0])),bytes([0x21,0x0F]))

    def test_missing_symbol_fails(self):
        lengths=build_canonical_code_lengths([1,1]+[0]*14)
        with self.assertRaises(ValueError): huffman_encode(bytes([3]),lengths)

    def test_invalid_stream_fails(self):
        # Two 2-bit codewords (00 and 01); a leading one has no tree edge.
        lengths=[2,2]+[0]*14
        with self.assertRaises(ValueError): huffman_decode(bytes([0x80]),1,lengths,1)

if __name__=='__main__': unittest.main()
