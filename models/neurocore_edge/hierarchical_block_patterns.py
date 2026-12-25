"""Lossless hierarchical block-pattern sharing for integer reference streams.

Repeated fixed-width sequences are interned globally across tensors. Each
accepted level replaces the prior reference stream only when its packed
pattern dictionary plus replacement references is smaller. Pattern
dictionaries are hierarchical: upper levels refer to lower-level pattern IDs.
"""
from __future__ import annotations

from typing import Mapping, Sequence


class BlockPatternError(ValueError):
    """Invalid hierarchical block-pattern stream."""


def bits_required(vocab_size: int) -> int:
    if type(vocab_size) is not int or vocab_size < 1:
        raise BlockPatternError("vocabulary size must be a positive integer")
    return max(1, (vocab_size - 1).bit_length())


def packed_size(count: int, bits: int) -> int:
    if type(count) is not int or count < 0 or type(bits) is not int or not 1 <= bits <= 32:
        raise BlockPatternError("invalid packed symbol count or width")
    return (count * bits + 7) // 8


def pack_unsigned(values: Sequence[int], bits: int) -> bytes:
    if type(bits) is not int or not 1 <= bits <= 32:
        raise BlockPatternError("symbol width must be between 1 and 32 bits")
    limit = 1 << bits
    acc = 0
    pending = 0
    output = bytearray()
    for value in values:
        if type(value) is not int or not 0 <= value < limit:
            raise BlockPatternError("symbol outside packed unsigned range")
        acc |= value << pending
        pending += bits
        while pending >= 8:
            output.append(acc & 0xFF)
            acc >>= 8
            pending -= 8
    if pending:
        output.append(acc & 0xFF)
    return bytes(output)


def unpack_unsigned(data: bytes, count: int, bits: int) -> tuple[int, ...]:
    expected = packed_size(count, bits)
    if not isinstance(data, bytes) or len(data) != expected:
        raise BlockPatternError("packed symbol byte length mismatch")
    acc = 0
    pending = 0
    cursor = 0
    result = []
    mask = (1 << bits) - 1
    for _ in range(count):
        while pending < bits:
            acc |= data[cursor] << pending
            pending += 8
            cursor += 1
        result.append(acc & mask)
        acc >>= bits
        pending -= bits
    if acc:
        raise BlockPatternError("nonzero trailing padding bits")
    return tuple(result)


def build_hierarchical_patterns(
    sequences: Mapping[str, Sequence[int]],
    vocab_size: int,
    *,
    group_width: int = 4,
    max_levels: int = 6,
    minimum_saving_bytes: int = 8,
) -> dict:
    """Build globally shared exact patterns and return compact top-level IDs.

    Padding uses the current vocabulary size as a reserved sentinel; each
    decoder trims to the original per-tensor symbol count. A level is retained
    only when packed dictionary + packed references + conservative metadata
    beats the previous packed reference stream.
    """
    if not isinstance(sequences, Mapping) or not sequences:
        raise BlockPatternError("at least one named sequence is required")
    if type(group_width) is not int or group_width < 2:
        raise BlockPatternError("group_width must be at least two")
    if type(max_levels) is not int or max_levels < 0:
        raise BlockPatternError("max_levels must be nonnegative")
    if type(minimum_saving_bytes) is not int or minimum_saving_bytes < 0:
        raise BlockPatternError("minimum_saving_bytes must be nonnegative")
    if type(vocab_size) is not int or vocab_size < 1:
        raise BlockPatternError("vocab_size must be positive")

    original = {}
    for name in sorted(sequences):
        if not isinstance(name, str) or not name:
            raise BlockPatternError("sequence names must be nonempty strings")
        values = tuple(sequences[name])
        if any(type(value) is not int or not 0 <= value < vocab_size for value in values):
            raise BlockPatternError(f"{name}: input symbol outside vocabulary")
        original[name] = values

    current = dict(original)
    current_vocab = vocab_size
    levels = []
    initial_reference_bytes = sum(
        len(pack_unsigned(values, bits_required(vocab_size)))
        for values in current.values()
    )

    for _ in range(max_levels):
        sentinel = current_vocab
        patterns_by_name = {}
        unique_patterns = set()
        for name, values in current.items():
            patterns = []
            for offset in range(0, len(values), group_width):
                group = tuple(values[offset:offset + group_width])
                if len(group) < group_width:
                    group += (sentinel,) * (group_width - len(group))
                patterns.append(group)
                unique_patterns.add(group)
            patterns_by_name[name] = tuple(patterns)
        if not unique_patterns:
            break

        ordered_patterns = tuple(sorted(unique_patterns))
        pattern_ids = {pattern: index for index, pattern in enumerate(ordered_patterns)}
        next_sequences = {
            name: tuple(pattern_ids[pattern] for pattern in patterns)
            for name, patterns in patterns_by_name.items()
        }

        dictionary_bits = bits_required(current_vocab + 1)
        packed_patterns = pack_unsigned(
            tuple(symbol for pattern in ordered_patterns for symbol in pattern),
            dictionary_bits,
        )
        next_vocab = len(ordered_patterns)
        code_bits = bits_required(next_vocab)
        next_reference_bytes = sum(
            len(pack_unsigned(values, code_bits)) for values in next_sequences.values()
        )
        baseline_reference_bytes = sum(
            len(pack_unsigned(values, bits_required(current_vocab)))
            for values in current.values()
        )
        metadata_allowance = 16 + 4 * len(current)
        candidate_bytes = len(packed_patterns) + next_reference_bytes + metadata_allowance
        if baseline_reference_bytes - candidate_bytes < minimum_saving_bytes:
            break

        levels.append({
            "width": group_width,
            "previous_vocab_size": current_vocab,
            "pattern_count": next_vocab,
            "packed_patterns": packed_patterns,
            "packed_pattern_bytes": len(packed_patterns),
            "replacement_reference_bytes": next_reference_bytes,
            "baseline_reference_bytes": baseline_reference_bytes,
            "metadata_allowance_bytes": metadata_allowance,
            "marginal_saving_bytes": baseline_reference_bytes - candidate_bytes,
            "patterns": ordered_patterns,
        })
        current = next_sequences
        current_vocab = next_vocab

    final_reference_bytes = sum(
        len(pack_unsigned(values, bits_required(current_vocab)))
        for values in current.values()
    )
    dictionary_bytes = sum(level["packed_pattern_bytes"] for level in levels)
    return {
        "original_sequences": original,
        "encoded_sequences": current,
        "original_vocab_size": vocab_size,
        "encoded_vocab_size": current_vocab,
        "levels": tuple(levels),
        "statistics": {
            "level_count": len(levels),
            "group_widths": [level["width"] for level in levels],
            "original_symbols": sum(len(values) for values in original.values()),
            "encoded_symbols": sum(len(values) for values in current.values()),
            "base_reference_bytes": initial_reference_bytes,
            "encoded_reference_bytes": final_reference_bytes,
            "block_dictionary_bytes": dictionary_bytes,
            "estimated_metadata_allowance_bytes": sum(
                level["metadata_allowance_bytes"] for level in levels
            ),
            "reference_and_dictionary_bytes": dictionary_bytes + final_reference_bytes,
            "reference_saving_bytes_before_dictionary": initial_reference_bytes - final_reference_bytes,
            "marginal_total_saving_bytes": initial_reference_bytes - dictionary_bytes - final_reference_bytes,
        },
    }


def serialize_pattern_dictionaries(levels: Sequence[dict]) -> bytes:
    return b"".join(level["packed_patterns"] for level in levels)


def deserialize_pattern_dictionaries(raw: bytes, level_metadata: Sequence[dict]) -> tuple[dict, ...]:
    if not isinstance(raw, bytes):
        raise BlockPatternError("pattern dictionary payload must be bytes")
    cursor = 0
    decoded = []
    for metadata in level_metadata:
        try:
            width = int(metadata["width"])
            previous_vocab = int(metadata["previous_vocab_size"])
            pattern_count = int(metadata["pattern_count"])
            packed_bytes = int(metadata["packed_pattern_bytes"])
        except (KeyError, TypeError, ValueError) as exc:
            raise BlockPatternError("invalid pattern dictionary metadata") from exc
        if width < 2 or previous_vocab < 1 or pattern_count < 1 or packed_bytes < 0:
            raise BlockPatternError("invalid pattern dictionary dimensions")
        end = cursor + packed_bytes
        if end > len(raw):
            raise BlockPatternError("truncated pattern dictionary payload")
        packed = raw[cursor:end]
        cursor = end
        flat = unpack_unsigned(
            packed, pattern_count * width, bits_required(previous_vocab + 1)
        )
        patterns = tuple(
            tuple(flat[index * width:(index + 1) * width])
            for index in range(pattern_count)
        )
        if len(set(patterns)) != pattern_count or tuple(sorted(patterns)) != patterns:
            raise BlockPatternError("pattern dictionary is duplicate or noncanonical")
        if any(symbol > previous_vocab for pattern in patterns for symbol in pattern):
            raise BlockPatternError("pattern references symbol outside lower vocabulary")
        decoded.append({
            "width": width,
            "previous_vocab_size": previous_vocab,
            "pattern_count": pattern_count,
            "packed_pattern_bytes": packed_bytes,
            "patterns": patterns,
        })
    if cursor != len(raw):
        raise BlockPatternError("trailing pattern dictionary bytes")
    return tuple(decoded)


def decode_hierarchical_sequence(
    encoded_symbols: Sequence[int],
    original_length: int,
    levels: Sequence[dict],
) -> tuple[int, ...]:
    if type(original_length) is not int or original_length < 0:
        raise BlockPatternError("original sequence length must be nonnegative")
    current = tuple(encoded_symbols)
    lengths = [original_length]
    for level in levels:
        width = int(level["width"])
        if width < 2:
            raise BlockPatternError("invalid pattern width")
        lengths.append((lengths[-1] + width - 1) // width)
    if len(current) != lengths[-1]:
        raise BlockPatternError("encoded reference count does not match original sequence length")

    for level_index in range(len(levels) - 1, -1, -1):
        level = levels[level_index]
        patterns = level["patterns"]
        target_length = lengths[level_index]
        expanded = []
        for pattern_id in current:
            if type(pattern_id) is not int or not 0 <= pattern_id < len(patterns):
                raise BlockPatternError("pattern reference outside dictionary")
            expanded.extend(patterns[pattern_id])
        current = tuple(expanded[:target_length])
        previous_vocab = int(level["previous_vocab_size"])
        if any(value < 0 or value > previous_vocab for value in current):
            raise BlockPatternError("decoded symbol outside lower vocabulary")

    return current


def decode_all_sequences(
    encoded_sequences: Mapping[str, Sequence[int]],
    original_lengths: Mapping[str, int],
    levels: Sequence[dict],
) -> dict[str, tuple[int, ...]]:
    if set(encoded_sequences) != set(original_lengths):
        raise BlockPatternError("encoded sequence inventory differs from original lengths")
    return {
        name: decode_hierarchical_sequence(
            encoded_sequences[name], original_lengths[name], levels
        )
        for name in sorted(encoded_sequences)
    }
