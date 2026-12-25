"""Serialized hierarchical coding for globally shared canonical atom IDs.

Sequences are losslessly transformed to shared fixed-width block patterns.
The serialized section includes pattern dictionaries, packed top-level
references, original lengths, vocabulary metadata, and checksums.
"""
from __future__ import annotations

import hashlib
import json
import struct
from typing import Mapping, Sequence

from hierarchical_block_patterns import (
    BlockPatternError, bits_required, build_hierarchical_patterns,
    decode_all_sequences, deserialize_pattern_dictionaries,
    pack_unsigned, serialize_pattern_dictionaries, unpack_unsigned,
)

MAGIC = b"NCIDS1\0\0"
VERSION = 1
MAX_HEADER = 16 * 1024 * 1024


class AtomIDStreamError(ValueError):
    """Invalid or corrupt hierarchical atom-ID stream."""


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def encode_atom_id_sequences(
    sequences: Mapping[str, Sequence[int]],
    vocab_size: int,
    *,
    group_width: int = 4,
    max_levels: int = 6,
    minimum_saving_bytes: int = 8,
) -> tuple[bytes, dict]:
    try:
        built = build_hierarchical_patterns(
            sequences, vocab_size, group_width=group_width,
            max_levels=max_levels, minimum_saving_bytes=minimum_saving_bytes,
        )
    except BlockPatternError as exc:
        raise AtomIDStreamError(str(exc)) from exc

    encoded_vocab = int(built["encoded_vocab_size"])
    reference_bits = bits_required(encoded_vocab)
    reference_parts = []
    records = []
    for name in sorted(built["encoded_sequences"]):
        values = tuple(built["encoded_sequences"][name])
        raw = pack_unsigned(values, reference_bits)
        reference_parts.append(raw)
        records.append({
            "name": name,
            "original_length": len(built["original_sequences"][name]),
            "encoded_count": len(values),
            "reference_bytes": len(raw),
        })
    reference_raw = b"".join(reference_parts)
    pattern_raw = serialize_pattern_dictionaries(built["levels"])
    levels_meta = [{
        "width": int(level["width"]),
        "previous_vocab_size": int(level["previous_vocab_size"]),
        "pattern_count": int(level["pattern_count"]),
        "packed_pattern_bytes": int(level["packed_pattern_bytes"]),
    } for level in built["levels"]]

    header = {
        "format": "neurocore-hierarchical-canonical-atom-id-stream",
        "version": VERSION,
        "original_vocab_size": int(vocab_size),
        "encoded_vocab_size": encoded_vocab,
        "reference_bits": reference_bits,
        "levels": levels_meta,
        "sequences": records,
        "pattern_bytes": len(pattern_raw),
        "reference_bytes": len(reference_raw),
        "pattern_sha256": _sha(pattern_raw),
        "reference_sha256": _sha(reference_raw),
    }
    header_raw = json.dumps(header, sort_keys=True, separators=(",", ":")).encode("utf-8")
    if len(header_raw) > MAX_HEADER:
        raise AtomIDStreamError("atom-ID stream header exceeds safety limit")
    blob = (
        MAGIC + struct.pack("<I", len(header_raw)) + header_raw
        + pattern_raw + reference_raw
    )
    stats = {
        "sequence_count": len(records),
        "original_symbols": int(built["statistics"]["original_symbols"]),
        "encoded_symbols": int(built["statistics"]["encoded_symbols"]),
        "level_count": len(levels_meta),
        "pattern_dictionary_bytes": len(pattern_raw),
        "packed_reference_bytes": len(reference_raw),
        "header_bytes": len(header_raw),
        "serialized_section_bytes": len(blob),
        "base_reference_bytes": int(built["statistics"]["base_reference_bytes"]),
        "marginal_total_saving_bytes_before_header": int(built["statistics"]["marginal_total_saving_bytes"]),
        "lossless": True,
        "group_width": group_width,
    }
    return blob, stats


def decode_atom_id_sequences(blob: bytes) -> dict[str, tuple[int, ...]]:
    if not isinstance(blob, bytes) or len(blob) < 12 or blob[:8] != MAGIC:
        raise AtomIDStreamError("invalid hierarchical atom-ID stream magic")
    header_size = struct.unpack_from("<I", blob, 8)[0]
    if header_size > MAX_HEADER or 12 + header_size > len(blob):
        raise AtomIDStreamError("invalid hierarchical atom-ID header size")
    try:
        header = json.loads(blob[12:12 + header_size])
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise AtomIDStreamError("invalid hierarchical atom-ID JSON header") from exc
    if (header.get("format") != "neurocore-hierarchical-canonical-atom-id-stream"
            or header.get("version") != VERSION):
        raise AtomIDStreamError("unsupported hierarchical atom-ID format/version")
    try:
        pattern_bytes = int(header["pattern_bytes"])
        reference_bytes = int(header["reference_bytes"])
        original_vocab = int(header["original_vocab_size"])
        encoded_vocab = int(header["encoded_vocab_size"])
        reference_bits = int(header["reference_bits"])
        records = header["sequences"]
        level_meta = header["levels"]
    except (KeyError, TypeError, ValueError) as exc:
        raise AtomIDStreamError("incomplete hierarchical atom-ID header") from exc
    if min(pattern_bytes, reference_bytes) < 0 or original_vocab < 1 or encoded_vocab < 1:
        raise AtomIDStreamError("invalid hierarchical atom-ID dimensions")
    if reference_bits != bits_required(encoded_vocab):
        raise AtomIDStreamError("reference bit width does not match encoded vocabulary")
    pattern_start = 12 + header_size
    pattern_end = pattern_start + pattern_bytes
    reference_end = pattern_end + reference_bytes
    if reference_end != len(blob):
        raise AtomIDStreamError("section lengths do not match stream size")
    pattern_raw = blob[pattern_start:pattern_end]
    reference_raw = blob[pattern_end:reference_end]
    if _sha(pattern_raw) != header.get("pattern_sha256") or _sha(reference_raw) != header.get("reference_sha256"):
        raise AtomIDStreamError("hierarchical atom-ID section digest mismatch")
    try:
        levels = deserialize_pattern_dictionaries(pattern_raw, level_meta)
    except BlockPatternError as exc:
        raise AtomIDStreamError(str(exc)) from exc

    cursor = 0
    encoded_sequences = {}
    original_lengths = {}
    for record in records:
        try:
            name = record["name"]
            original_length = int(record["original_length"])
            encoded_count = int(record["encoded_count"])
            size = int(record["reference_bytes"])
        except (KeyError, TypeError, ValueError) as exc:
            raise AtomIDStreamError("invalid atom-ID sequence record") from exc
        if (not isinstance(name, str) or not name or name in encoded_sequences
                or min(original_length, encoded_count, size) < 0):
            raise AtomIDStreamError("invalid or duplicate atom-ID sequence record")
        expected_count = original_length
        for level in levels:
            expected_count = (expected_count + int(level["width"]) - 1) // int(level["width"])
        if encoded_count != expected_count or size != (encoded_count * reference_bits + 7) // 8:
            raise AtomIDStreamError(f"{name}: encoded reference count/byte size mismatch")
        end = cursor + size
        if end > len(reference_raw):
            raise AtomIDStreamError(f"{name}: truncated reference section")
        try:
            encoded = unpack_unsigned(reference_raw[cursor:end], encoded_count, reference_bits)
        except BlockPatternError as exc:
            raise AtomIDStreamError(str(exc)) from exc
        if any(symbol >= encoded_vocab for symbol in encoded):
            raise AtomIDStreamError(f"{name}: top-level symbol outside encoded vocabulary")
        cursor = end
        encoded_sequences[name] = encoded
        original_lengths[name] = original_length
    if cursor != len(reference_raw):
        raise AtomIDStreamError("trailing bytes in atom-ID reference section")
    try:
        restored = decode_all_sequences(encoded_sequences, original_lengths, levels)
    except BlockPatternError as exc:
        raise AtomIDStreamError(str(exc)) from exc
    for name, values in restored.items():
        if any(value >= original_vocab for value in values):
            raise AtomIDStreamError(f"{name}: restored atom ID outside original vocabulary")
    return restored
