"""Exact sample-level atom-ID archive accounting with hierarchical pattern sharing.

The encoder includes per-tensor sequence metadata in both baseline and candidate
sections. It only selects hierarchical coding when the complete serialized ID
section (metadata + pattern dictionaries + final references) is smaller.
"""
from __future__ import annotations

import json
import zlib
from typing import Mapping, Sequence, Any

from hierarchical_block_patterns import (
    build_hierarchical_patterns,
    bits_required,
    decode_all_sequences,
    pack_unsigned,
    serialize_pattern_dictionaries,
)


class AtomIdArchiveError(ValueError):
    """Invalid atom-ID sequences or failed exact reconstruction."""


def _sequence_manifest(sequences: Mapping[str, Sequence[int]], bits: int) -> tuple[dict, bytes]:
    names = sorted(sequences)
    payload = bytearray()
    records = []
    for name in names:
        values = tuple(sequences[name])
        if not isinstance(name, str) or not name:
            raise AtomIdArchiveError("sequence name must be a non-empty string")
        if any(type(value) is not int for value in values):
            raise AtomIdArchiveError(f"{name}: atom IDs must be ordinary integers")
        raw = pack_unsigned(values, bits)
        records.append({
            "name": name,
            "symbol_count": len(values),
            "byte_offset": len(payload),
            "byte_length": len(raw),
        })
        payload.extend(raw)
    return {"sequences": records, "sequence_count": len(records)}, bytes(payload)


def encode_atom_id_archive(
    sequences: Mapping[str, Sequence[int]],
    vocab_size: int,
    *,
    group_width: int = 4,
    max_levels: int = 6,
    minimum_saving_bytes: int = 8,
) -> dict[str, Any]:
    if not isinstance(sequences, Mapping) or not sequences:
        raise AtomIdArchiveError("atom-ID sequence mapping must not be empty")
    if type(vocab_size) is not int or vocab_size < 1:
        raise AtomIdArchiveError("vocab_size must be a positive integer")

    normalized = {name: tuple(values) for name, values in sequences.items()}
    for name, values in normalized.items():
        if any(type(value) is not int or not 0 <= value < vocab_size for value in values):
            raise AtomIdArchiveError(f"{name}: atom ID outside dictionary vocabulary")

    base_bits = bits_required(vocab_size)
    base_manifest, base_refs = _sequence_manifest(normalized, base_bits)
    base_header = {
        "schema": "neurocore.atom_id_archive.baseline.v1",
        "codec": "bitpacked-direct-ids",
        "vocab_size": vocab_size,
        "id_bits": base_bits,
        **base_manifest,
    }
    base_header_raw = json.dumps(base_header, sort_keys=True, separators=(",", ":")).encode("utf-8")
    baseline_section = base_header_raw + b"\n" + base_refs

    encoded = build_hierarchical_patterns(
        normalized, vocab_size, group_width=group_width,
        max_levels=max_levels, minimum_saving_bytes=minimum_saving_bytes,
    )
    restored = decode_all_sequences(
        encoded["encoded_sequences"],
        {name: len(values) for name, values in normalized.items()},
        encoded["levels"],
    )
    if restored != normalized:
        raise AtomIdArchiveError("hierarchical atom-ID reconstruction differs from source")

    if encoded["levels"]:
        pattern_raw = serialize_pattern_dictionaries(encoded["levels"])
        final_bits = bits_required(encoded["encoded_vocab_size"])
        final_manifest, final_refs = _sequence_manifest(encoded["encoded_sequences"], final_bits)
        level_manifest = [
            {
                "width": int(level["width"]),
                "previous_vocab_size": int(level["previous_vocab_size"]),
                "pattern_count": int(level["pattern_count"]),
                "packed_pattern_bytes": int(level["packed_pattern_bytes"]),
            }
            for level in encoded["levels"]
        ]
        candidate_header = {
            "schema": "neurocore.atom_id_archive.hierarchical.v1",
            "codec": "global-hierarchical-block-patterns",
            "original_vocab_size": vocab_size,
            "encoded_vocab_size": int(encoded["encoded_vocab_size"]),
            "reference_id_bits": final_bits,
            "levels": level_manifest,
            **final_manifest,
        }
        candidate_header_raw = json.dumps(
            candidate_header, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        candidate_section = candidate_header_raw + b"\n" + pattern_raw + final_refs
    else:
        pattern_raw = b""
        candidate_header_raw = base_header_raw
        candidate_section = baseline_section
        final_bits = base_bits

    # Compare fully serialized sections, including the actual JSON framing.
    selected = len(candidate_section) < len(baseline_section)
    if not selected:
        candidate_section = baseline_section
        pattern_raw = b""
        candidate_header_raw = base_header_raw
        final_bits = base_bits

    baseline_compressed = zlib.compress(baseline_section, 9)
    candidate_compressed = zlib.compress(candidate_section, 9)
    if selected:
        final_sequences = encoded["encoded_sequences"]
        levels = encoded["levels"]
    else:
        final_sequences = normalized
        levels = ()

    # Decoder round-trip for the selected section is checked against the exact
    # source mapping above; encoded references/levels are returned for runtime.
    stats = encoded["statistics"]
    return {
        "schema": "neurocore.atom_id_archive_measurement.v1",
        "status": "EXACT_ROUNDTRIP_MEASURED",
        "codec_selected": "hierarchical" if selected else "direct-bitpacked-fallback",
        "hierarchical_selected": selected,
        "vocab_size": vocab_size,
        "base_id_bits": base_bits,
        "final_reference_id_bits": final_bits,
        "sequence_count": len(normalized),
        "original_id_count": sum(len(values) for values in normalized.values()),
        "baseline": {
            "header_bytes": len(base_header_raw) + 1,
            "reference_bytes": len(base_refs),
            "serialized_section_bytes": len(baseline_section),
            "zlib_section_bytes": len(baseline_compressed),
        },
        "hierarchical_candidate": {
            "header_bytes": len(candidate_header_raw) + 1,
            "pattern_dictionary_bytes": len(pattern_raw),
            "reference_bytes": len(candidate_section) - len(candidate_header_raw) - 1 - len(pattern_raw) if selected else len(base_refs),
            "serialized_section_bytes": len(candidate_section),
            "zlib_section_bytes": len(candidate_compressed),
            "levels": len(levels),
            "group_widths": [int(level["width"]) for level in levels],
        },
        "savings": {
            "serialized_bytes": len(baseline_section) - len(candidate_section),
            "serialized_percent": 100.0 * (len(baseline_section) - len(candidate_section)) / max(1, len(baseline_section)),
            "zlib_bytes": len(baseline_compressed) - len(candidate_compressed),
            "zlib_percent": 100.0 * (len(baseline_compressed) - len(candidate_compressed)) / max(1, len(baseline_compressed)),
        },
        "pattern_builder_statistics": stats,
        "source_sequences": normalized,
        "encoded_sequences": final_sequences,
        "levels": levels,
        "serialized_baseline_section": baseline_section,
        "serialized_selected_section": candidate_section,
    }
