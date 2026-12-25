import unittest

from hierarchical_block_patterns import (
    BlockPatternError,
    build_hierarchical_patterns,
    decode_all_sequences,
    decode_hierarchical_sequence,
    deserialize_pattern_dictionaries,
    pack_unsigned,
    serialize_pattern_dictionaries,
    unpack_unsigned,
)


class HierarchicalBlockPatternTests(unittest.TestCase):
    def test_unsigned_symbol_bitpacking(self):
        values = (0, 1, 3, 7, 15, 31, 63, 127, 255)
        for bits in (1, 2, 3, 4, 6, 8):
            subset = tuple(value for value in values if value < (1 << bits))
            raw = pack_unsigned(subset, bits)
            self.assertEqual(unpack_unsigned(raw, len(subset), bits), subset)

    def test_cross_tensor_repeated_blocks_are_shared(self):
        sequences = {
            "layer.0.expert.0": tuple([0, 1, 2, 3] * 64),
            "layer.0.expert.1": tuple([0, 1, 2, 3] * 64),
            "layer.1.expert.0": tuple([0, 1, 2, 3] * 64),
        }
        encoded = build_hierarchical_patterns(
            sequences, 4, group_width=4, max_levels=4
        )
        self.assertGreaterEqual(encoded["statistics"]["level_count"], 1)
        self.assertLess(
            encoded["statistics"]["reference_and_dictionary_bytes"],
            encoded["statistics"]["base_reference_bytes"],
        )
        restored = decode_all_sequences(
            encoded["encoded_sequences"],
            {name: len(values) for name, values in sequences.items()},
            encoded["levels"],
        )
        self.assertEqual(restored, sequences)

    def test_roundtrip_with_partial_final_blocks_and_multiple_levels(self):
        sequences = {
            "a": tuple(([0, 1, 2, 3, 4, 5, 6, 7] * 80) + [3, 2, 1]),
            "b": tuple([7, 6, 5, 4, 3, 2, 1, 0] * 80),
        }
        encoded = build_hierarchical_patterns(
            sequences, 8, group_width=4, max_levels=6
        )
        raw = serialize_pattern_dictionaries(encoded["levels"])
        metadata = [
            {
                "width": level["width"],
                "previous_vocab_size": level["previous_vocab_size"],
                "pattern_count": level["pattern_count"],
                "packed_pattern_bytes": level["packed_pattern_bytes"],
            }
            for level in encoded["levels"]
        ]
        decoded_levels = deserialize_pattern_dictionaries(raw, metadata)
        restored = decode_all_sequences(
            encoded["encoded_sequences"],
            {name: len(values) for name, values in sequences.items()},
            decoded_levels,
        )
        self.assertEqual(restored, sequences)

    def test_nonrepeating_data_never_accepts_expanding_level(self):
        sequences = {"random-like": tuple(range(256))}
        encoded = build_hierarchical_patterns(
            sequences, 256, group_width=4, max_levels=8
        )
        self.assertEqual(encoded["levels"], ())
        self.assertEqual(encoded["encoded_sequences"], sequences)
        self.assertEqual(encoded["statistics"]["marginal_total_saving_bytes"], 0)

    def test_empty_sequences_and_zero_levels(self):
        sequences = {"empty": (), "nonempty": (0, 1, 0, 1)}
        encoded = build_hierarchical_patterns(
            sequences, 2, group_width=4, max_levels=0
        )
        self.assertEqual(encoded["encoded_sequences"], sequences)
        self.assertEqual(
            decode_all_sequences(
                encoded["encoded_sequences"],
                {name: len(values) for name, values in sequences.items()},
                encoded["levels"],
            ),
            sequences,
        )

    def test_corrupt_dictionary_payload_rejected(self):
        sequences = {"a": tuple([0, 1, 2, 3] * 64)}
        encoded = build_hierarchical_patterns(sequences, 4, group_width=4)
        if not encoded["levels"]:
            self.skipTest("pattern level was not size-beneficial")
        metadata = [{
            "width": level["width"],
            "previous_vocab_size": level["previous_vocab_size"],
            "pattern_count": level["pattern_count"],
            "packed_pattern_bytes": level["packed_pattern_bytes"],
        } for level in encoded["levels"]]
        raw = serialize_pattern_dictionaries(encoded["levels"]) + b"\x00"
        with self.assertRaises(BlockPatternError):
            deserialize_pattern_dictionaries(raw, metadata)


    def test_large_repeated_atom_id_stream_has_real_byte_savings(self):
        sequences = {
            "tensor.a": tuple([2, 7, 4, 1, 2, 7, 4, 1] * 4096),
            "tensor.b": tuple([2, 7, 4, 1, 2, 7, 4, 1] * 4096),
            "tensor.c": tuple([2, 7, 4, 1, 2, 7, 4, 1] * 4096),
        }
        encoded = build_hierarchical_patterns(sequences, 16, group_width=4, max_levels=6)
        stats = encoded["statistics"]
        self.assertGreater(stats["marginal_total_saving_bytes"], 0)
        restored = decode_all_sequences(
            encoded["encoded_sequences"],
            {name: len(values) for name, values in sequences.items()},
            encoded["levels"],
        )
        self.assertEqual(restored, sequences)

    def test_global_pattern_dictionary_is_exact_and_shared(self):
        sequences = {
            "layer0.expert0": tuple([1, 1, 3, 5] * 512),
            "layer0.expert1": tuple([1, 1, 3, 5] * 512),
            "layer1.expert2": tuple([1, 1, 3, 5] * 512),
        }
        encoded = build_hierarchical_patterns(sequences, 8, group_width=4)
        first = encoded["levels"][0]
        self.assertEqual(first["pattern_count"], 1)
        self.assertEqual(first["patterns"], ((1, 1, 3, 5),))

    def test_out_of_range_symbols_rejected(self):
        with self.assertRaises(BlockPatternError):
            build_hierarchical_patterns({"bad": (0, 4)}, 4)


if __name__ == "__main__":
    unittest.main()
