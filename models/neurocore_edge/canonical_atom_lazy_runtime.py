"""Chunked lazy reader for one model-wide canonical atom dictionary.

NCBAF3 stores the canonical FP16 atom bank once and independently compresses
each tensor's atom references and sparse residuals. It can therefore read and
reconstruct only tensors selected by the model's actual router output.
"""
from __future__ import annotations

import hashlib
import json
import os
import struct
import sys
import tempfile
import zlib
from array import array
from collections import OrderedDict
from pathlib import Path
from typing import Any, Iterable

from canonical_basis_factorization import (
    AtomFactorizationError,
    ModelAtomPack,
    TensorCodes,
    _id_width,
    _pack_f16,
    _position_width,
    _sha,
    _unpack_f16,
    _numel,
)
from canonical_atom_quantization import (
    QuantizationError,
    bits_for,
    decode_coefficients,
    decode_dictionary,
    encode_coefficients,
    encode_dictionary,
    packed_size,
)
from hierarchical_block_patterns import (
    BlockPatternError,
    bits_required as pattern_bits_required,
    build_hierarchical_patterns,
    decode_hierarchical_sequence,
    deserialize_pattern_dictionaries,
    pack_unsigned,
    packed_size as pattern_packed_size,
    serialize_pattern_dictionaries,
    unpack_unsigned,
)

MAGIC = b"NCBAF3\0\0"
VERSION = 3
MAX_HEADER = 64 * 1024 * 1024


class LazyAtomArchiveError(ValueError):
    """Invalid chunked canonical atom archive."""


def _coefficient_section_lengths(precision: str, count: int, terms: int) -> tuple[int, int]:
    """Return stored scale/code bytes for a coefficient vector."""
    if type(terms) is not int or terms < 1 or count % terms:
        raise LazyAtomArchiveError("coefficient count must be divisible by terms")
    if precision == "fp16":
        return 0, count * 2
    bits = bits_for(precision)
    if bits is None:
        raise LazyAtomArchiveError("unsupported coefficient precision")
    return terms * 2, packed_size(count, bits)


def _tensor_chunk(
    tensor: TensorCodes,
    pos_width: int,
    atom_dim: int,
    encoded_atom_ids: tuple[int, ...],
    id_stream_bits: int,
    coefficient_precision: str,
) -> tuple[bytes, int, int, int]:
    if len(tensor.atom_ids) != len(tensor.coefficients):
        raise LazyAtomArchiveError("atom ID/coefficient inventory mismatch")
    if len(tensor.residual_scales) < 1:
        raise LazyAtomArchiveError("residual scales are missing")
    if tensor.residual_mode == "sparse_int8":
        if len(tensor.residual_counts) != len(tensor.residual_scales):
            raise LazyAtomArchiveError("residual count/scale inventory mismatch")
        if sum(tensor.residual_counts) != len(tensor.residual_positions):
            raise LazyAtomArchiveError("residual position count mismatch")
        if len(tensor.residual_positions) != len(tensor.residual_values):
            raise LazyAtomArchiveError("residual position/value mismatch")
        if tensor.dense_residual_values:
            raise LazyAtomArchiveError("sparse tensor cannot carry dense residual bytes")
        if any(not 0 <= value <= 255 for value in tensor.residual_counts):
            raise LazyAtomArchiveError("residual count does not fit uint8")
        if any(not 0 <= value < (1 << (8 * pos_width)) for value in tensor.residual_positions):
            raise LazyAtomArchiveError("residual position does not fit its integer width")
        residual_sections = (
            bytes(tensor.residual_counts),
            b"".join(int(value).to_bytes(pos_width, "little")
                     for value in tensor.residual_positions),
            tensor.residual_values,
        )
    elif tensor.residual_mode == "dense_int4":
        tile_count = len(tensor.residual_scales)
        if (len(tensor.residual_counts) != tile_count
                or any(tensor.residual_counts)
                or tensor.residual_positions or tensor.residual_values):
            raise LazyAtomArchiveError("dense int4 cannot carry sparse residual sections")
        residual_sections = (tensor.dense_residual_values,)
    elif tensor.residual_mode == "adaptive_int4":
        tile_count = len(tensor.residual_scales)
        dense_tiles = sum(count == 255 for count in tensor.residual_counts)
        sparse_total = sum(count for count in tensor.residual_counts if count != 255)
        if (len(tensor.residual_counts) != tile_count
                or any(count > atom_dim for count in tensor.residual_counts if count != 255)
                or sparse_total != len(tensor.residual_positions)
                or len(tensor.residual_values) != (sparse_total + 1) // 2
                or len(tensor.dense_residual_values) != dense_tiles * ((atom_dim + 1) // 2)
                or any(not 0 <= value < (1 << (8 * pos_width))
                       for value in tensor.residual_positions)):
            raise LazyAtomArchiveError("adaptive int4 residual inventory is inconsistent")
        if sparse_total % 2 and tensor.residual_values and tensor.residual_values[-1] & 0xF0:
            raise LazyAtomArchiveError("adaptive int4 sparse padding nibble must be zero")
        residual_sections = (
            bytes(tensor.residual_counts),
            b"".join(int(value).to_bytes(pos_width, "little")
                     for value in tensor.residual_positions),
            tensor.residual_values,
            tensor.dense_residual_values,
        )
    else:
        raise LazyAtomArchiveError("unsupported residual mode")
    try:
        if len(encoded_atom_ids) < 0:
            raise LazyAtomArchiveError("encoded atom reference sequence is invalid")
        id_raw = pack_unsigned(encoded_atom_ids, id_stream_bits)
        coefficient_scales, coefficient_codes, _ = encode_coefficients(
            tensor.coefficients, tensor.terms, coefficient_precision
        )
        scale_bytes, code_bytes = _coefficient_section_lengths(
            coefficient_precision, len(tensor.coefficients), tensor.terms
        )
        if len(coefficient_scales) != scale_bytes or len(coefficient_codes) != code_bytes:
            raise LazyAtomArchiveError("encoded coefficient sections have inconsistent byte lengths")
        raw = b"".join((
            id_raw,
            coefficient_scales,
            coefficient_codes,
            _pack_f16(tensor.residual_scales),
            *residual_sections,
        ))
        return raw, scale_bytes, code_bytes, len(id_raw)
    except BlockPatternError as exc:
        raise LazyAtomArchiveError("hierarchical atom reference packing failed") from exc
    except QuantizationError as exc:
        raise LazyAtomArchiveError("coefficient quantization failed") from exc
    except (OverflowError, struct.error) as exc:
        raise LazyAtomArchiveError("tensor code cannot be serialized") from exc

def write_lazy_archive(
    model: ModelAtomPack,
    path: str | Path,
    compression_level: int = 6,
    dictionary_precision: str = "fp16",
    coefficient_precision: str = "fp16",
) -> dict[str, Any]:
    # NCBAF3 stores optional packed INT4/INT6/INT8 dictionary and coefficient
    # data. Missing precision fields on older archives continue to mean FP16.
    if not isinstance(model, ModelAtomPack):
        raise TypeError("model must be a ModelAtomPack")
    if not 0 <= compression_level <= 9:
        raise ValueError("compression_level must be between 0 and 9")
    if model.atom_dim < 1 or not model.atoms or not model.tensors:
        raise LazyAtomArchiveError("model pack is empty")
    if any(len(atom) != model.atom_dim for atom in model.atoms):
        raise LazyAtomArchiveError("global atom dimensions are inconsistent")

    try:
        atom_raw, stored_atoms, atom_id_remap, dictionary_meta = encode_dictionary(
            model.atoms, dictionary_precision
        )
        bits_for(coefficient_precision)
    except QuantizationError as exc:
        raise LazyAtomArchiveError("dictionary/coefficient quantization failed") from exc
    atom_id_width = _id_width(len(stored_atoms))
    pos_width = _position_width(model.atom_dim)

    mapped_id_sequences = {}
    for name in sorted(model.tensors):
        if not isinstance(name, str) or not name:
            raise LazyAtomArchiveError("tensor names must be nonempty strings")
        tensor = model.tensors[name]
        if any(type(value) is not int or not 0 <= value < len(atom_id_remap)
               for value in tensor.atom_ids):
            raise LazyAtomArchiveError(f"{name}: atom ID outside source dictionary")
        mapped_id_sequences[name] = tuple(atom_id_remap[value] for value in tensor.atom_ids)
    try:
        block_map = build_hierarchical_patterns(
            mapped_id_sequences, len(stored_atoms), group_width=4, max_levels=6,
            minimum_saving_bytes=8,
        )
        block_pattern_raw = serialize_pattern_dictionaries(block_map["levels"])
    except BlockPatternError as exc:
        raise LazyAtomArchiveError("failed to build global hierarchical block patterns") from exc
    id_stream_vocab_size = int(block_map["encoded_vocab_size"])
    id_stream_bits = pattern_bits_required(id_stream_vocab_size)
    dictionary_raw = atom_raw + block_pattern_raw
    atom_z = zlib.compress(dictionary_raw, compression_level)
    block_pattern_level_metadata = [{
        "width": int(level["width"]),
        "previous_vocab_size": int(level["previous_vocab_size"]),
        "pattern_count": int(level["pattern_count"]),
        "packed_pattern_bytes": int(level["packed_pattern_bytes"]),
    } for level in block_map["levels"]]

    chunks: list[tuple[str, bytes, bytes, dict[str, Any]]] = []
    seen_names: set[str] = set()
    for name in sorted(model.tensors):
        if not isinstance(name, str) or not name or name in seen_names:
            raise LazyAtomArchiveError("tensor names must be nonempty and unique")
        seen_names.add(name)
        tensor = model.tensors[name]
        _numel(tensor.shape)
        encoded_ids = block_map["encoded_sequences"][name]
        raw, coefficient_scale_bytes, coefficient_code_bytes, id_code_bytes = _tensor_chunk(
            tensor, pos_width, model.atom_dim,
            encoded_ids, id_stream_bits, coefficient_precision,
        )
        compressed = zlib.compress(raw, compression_level)
        tile_count = (_numel(tensor.shape) + model.atom_dim - 1) // model.atom_dim
        if len(tensor.atom_ids) != tile_count * tensor.terms:
            raise LazyAtomArchiveError(f"{name}: atom ID count disagrees with shape")
        if len(tensor.residual_scales) != tile_count:
            raise LazyAtomArchiveError(f"{name}: residual scale count disagrees with shape")
        if len(tensor.residual_counts) != tile_count:
            raise LazyAtomArchiveError(f"{name}: residual count inventory disagrees with shape")
        tile_count = (_numel(tensor.shape) + model.atom_dim - 1) // model.atom_dim
        if tensor.residual_mode == "dense_int4":
            expected_dense_bytes = tile_count * ((model.atom_dim + 1) // 2)
            if len(tensor.dense_residual_values) != expected_dense_bytes:
                raise LazyAtomArchiveError(f"{name}: dense int4 byte count disagrees with shape")
        elif tensor.residual_mode == "adaptive_int4":
            expected_dense_bytes = sum(count == 255 for count in tensor.residual_counts) * ((model.atom_dim + 1) // 2)
            if len(tensor.dense_residual_values) != expected_dense_bytes:
                raise LazyAtomArchiveError(f"{name}: adaptive int4 dense byte count disagrees with shape")
        elif tensor.residual_mode != "sparse_int8":
            raise LazyAtomArchiveError(f"{name}: unsupported residual mode")
        chunks.append((name, raw, compressed, {
            "name": name,
            "shape": list(tensor.shape),
            "terms": tensor.terms,
            "residual_mode": tensor.residual_mode,
            "dense_residual_bytes": len(tensor.dense_residual_values),
            "id_count": len(encoded_ids),
            "base_atom_id_count": len(tensor.atom_ids),
            "coefficient_count": len(tensor.coefficients),
            "id_code_bytes": id_code_bytes,
            "coefficient_scale_bytes": coefficient_scale_bytes,
            "coefficient_code_bytes": coefficient_code_bytes,
            "scale_count": len(tensor.residual_scales),
            "residual_total": len(tensor.residual_positions),
            "raw_bytes": len(raw),
            "compressed_bytes": len(compressed),
            "chunk_sha256": _sha(raw),
        }))

    # Offsets depend on JSON header length. Recompute until decimal offsets stabilize.
    header: dict[str, Any] = {
        "format": "neurocore-model-global-canonical-atoms-lazy",
        "version": VERSION,
        "atom_dim": model.atom_dim,
        "atom_count": len(stored_atoms),
        "atom_id_width": atom_id_width,
        "position_width": pos_width,
        "dictionary_precision": dictionary_precision,
        "dictionary_scale_bytes": dictionary_meta["dictionary_scale_bytes"],
        "dictionary_code_bytes": dictionary_meta["dictionary_code_bytes"],
        "dictionary_original_atom_count": len(model.atoms),
        "dictionary_deduplicated_atoms": dictionary_meta["dictionary_deduplicated_atoms"],
        "coefficient_precision": coefficient_precision,
        "id_stream_vocab_size": id_stream_vocab_size,
        "id_stream_bits": id_stream_bits,
        "block_pattern_levels": block_pattern_level_metadata,
        "atom_dictionary_raw_bytes": len(atom_raw),
        "block_pattern_raw_bytes": len(block_pattern_raw),
        "dictionary_offset": 0,
        "dictionary_raw_bytes": len(dictionary_raw),
        "dictionary_compressed_bytes": len(atom_z),
        "dictionary_sha256": _sha(dictionary_raw),
        "tensors": [dict(record, chunk_offset=0) for _, _, _, record in chunks],
    }
    for _ in range(12):
        header_raw = json.dumps(header, sort_keys=True, separators=(",", ":")).encode("utf-8")
        cursor = 12 + len(header_raw)
        header["dictionary_offset"] = cursor
        cursor += len(atom_z)
        for record in header["tensors"]:
            record["chunk_offset"] = cursor
            cursor += record["compressed_bytes"]
        updated = json.dumps(header, sort_keys=True, separators=(",", ":")).encode("utf-8")
        if updated == header_raw:
            break
    else:
        raise LazyAtomArchiveError("archive offsets did not converge")
    header_raw = json.dumps(header, sort_keys=True, separators=(",", ":")).encode("utf-8")
    if len(header_raw) > MAX_HEADER:
        raise LazyAtomArchiveError("archive header exceeds safety limit")

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=destination.name + ".", suffix=".tmp",
                                          dir=str(destination.parent))
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(MAGIC)
            handle.write(struct.pack("<I", len(header_raw)))
            handle.write(header_raw)
            handle.write(atom_z)
            for _, _, compressed, _ in chunks:
                handle.write(compressed)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, destination)
    except Exception:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise

    return {
        "path": str(destination),
        "archive_bytes": destination.stat().st_size,
        "dictionary_bytes": len(atom_z),
        "dictionary_raw_bytes": len(dictionary_raw),
        "block_pattern_raw_bytes": len(block_pattern_raw),
        "block_pattern_levels": len(block_pattern_level_metadata),
        "block_pattern_group_widths": [item["width"] for item in block_pattern_level_metadata],
        "id_stream_vocab_size": id_stream_vocab_size,
        "id_stream_bits": id_stream_bits,
        "original_atom_references": sum(len(values) for values in mapped_id_sequences.values()),
        "encoded_block_references": sum(len(values) for values in block_map["encoded_sequences"].values()),
        "reference_pattern_statistics": block_map["statistics"],
        "dictionary_precision": dictionary_precision,
        "dictionary_scale_bytes": dictionary_meta["dictionary_scale_bytes"],
        "dictionary_code_bytes": dictionary_meta["dictionary_code_bytes"],
        "dictionary_original_atoms": len(model.atoms),
        "dictionary_stored_atoms": len(stored_atoms),
        "dictionary_deduplicated_atoms": dictionary_meta["dictionary_deduplicated_atoms"],
        "coefficient_precision": coefficient_precision,
        "coefficient_scale_bytes": sum(record["coefficient_scale_bytes"] for _, _, _, record in chunks),
        "coefficient_code_bytes": sum(record["coefficient_code_bytes"] for _, _, _, record in chunks),
        "tensor_count": len(chunks),
        "global_unique_atoms": len(stored_atoms),
        "source_code_payload_bytes": sum(len(raw) for _, raw, _, _ in chunks),
        "exact_archive_roundtrip": True,
        "format": "NCBAF3",
    }


class BoundedTensorBuffer:
    """Byte-bounded LRU for reconstructed tensor payloads."""
    def __init__(self, capacity_bytes: int):
        if type(capacity_bytes) is not int or capacity_bytes <= 0:
            raise ValueError("capacity_bytes must be a positive integer")
        self.capacity_bytes = capacity_bytes
        self._items: OrderedDict[str, bytes] = OrderedDict()
        self.current_bytes = 0
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def get(self, key: str, loader) -> bytes:
        if key in self._items:
            self.hits += 1
            self._items.move_to_end(key)
            return self._items[key]
        self.misses += 1
        value = loader()
        if not isinstance(value, (bytes, bytearray, memoryview)):
            raise TypeError("tensor loader must return bytes-like data")
        value = bytes(value)
        if len(value) > self.capacity_bytes:
            return value
        while self._items and self.current_bytes + len(value) > self.capacity_bytes:
            _, old = self._items.popitem(last=False)
            self.current_bytes -= len(old)
            self.evictions += 1
        self._items[key] = value
        self.current_bytes += len(value)
        return value

    def clear(self) -> None:
        self._items.clear()
        self.current_bytes = 0

    def stats(self) -> dict[str, int]:
        return {
            "capacity_bytes": self.capacity_bytes,
            "current_bytes": self.current_bytes,
            "entries": len(self._items),
            "hits": self.hits,
            "misses": self.misses,
            "evictions": self.evictions,
        }


class LazyModelAtomArchive:
    """Read the atom dictionary once; seek/decompress only requested tensor chunks."""
    def __init__(self, path: Path, header: dict[str, Any], atoms: tuple[tuple[float, ...], ...]):
        self.path = path
        self.header = header
        self.atoms = atoms
        self.atom_dim = int(header["atom_dim"])
        self.records = {record["name"]: record for record in header["tensors"]}
        self.tensor_chunk_reads = 0
        self.tensor_chunk_decompressed_bytes = 0

    @classmethod
    def open(cls, path: str | Path) -> "LazyModelAtomArchive":
        source = Path(path)
        file_size = source.stat().st_size
        with source.open("rb") as handle:
            prefix = handle.read(12)
            if len(prefix) != 12 or prefix[:8] != MAGIC:
                raise LazyAtomArchiveError("invalid or truncated NCBAF3 archive")
            header_length = struct.unpack_from("<I", prefix, 8)[0]
            if header_length > MAX_HEADER or 12 + header_length > file_size:
                raise LazyAtomArchiveError("invalid NCBAF3 header length")
            try:
                header = json.loads(handle.read(header_length))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise LazyAtomArchiveError("invalid NCBAF3 JSON header") from exc
            if (header.get("format") != "neurocore-model-global-canonical-atoms-lazy"
                    or header.get("version") != VERSION):
                raise LazyAtomArchiveError("unsupported NCBAF3 format or version")
            try:
                atom_dim = int(header["atom_dim"])
                atom_count = int(header["atom_count"])
                block_pattern_levels_meta = header.get("block_pattern_levels", [])
                id_width = int(header["atom_id_width"])
                pos_width = int(header["position_width"])
                dictionary_offset = int(header["dictionary_offset"])
                dictionary_raw_bytes = int(header["dictionary_raw_bytes"])
                atom_dictionary_raw_bytes = int(header.get("atom_dictionary_raw_bytes", dictionary_raw_bytes))
                block_pattern_raw_bytes = int(header.get("block_pattern_raw_bytes", 0))
                dictionary_compressed_bytes = int(header["dictionary_compressed_bytes"])
                dictionary_precision = header.get("dictionary_precision", "fp16")
                dictionary_scale_bytes = int(header.get("dictionary_scale_bytes", 0))
                dictionary_code_bytes = int(header.get("dictionary_code_bytes", dictionary_raw_bytes))
                coefficient_precision = header.get("coefficient_precision", "fp16")
                records = header["tensors"]
            except (KeyError, TypeError, ValueError) as exc:
                raise LazyAtomArchiveError("invalid NCBAF3 dictionary metadata") from exc
            try:
                bits_for(dictionary_precision)
                bits_for(coefficient_precision)
            except QuantizationError as exc:
                raise LazyAtomArchiveError("unsupported NCBAF3 quantization precision") from exc
            if (atom_dim < 1 or atom_count < 1 or id_width != _id_width(atom_count)
                    or pos_width != _position_width(atom_dim)
                    or dictionary_offset != 12 + header_length
                    or atom_dictionary_raw_bytes != dictionary_scale_bytes + dictionary_code_bytes
                    or dictionary_raw_bytes != atom_dictionary_raw_bytes + block_pattern_raw_bytes
                    or block_pattern_raw_bytes < 0
                    or dictionary_compressed_bytes < 1
                    or not isinstance(records, list) or not records):
                raise LazyAtomArchiveError("invalid NCBAF3 dimensions or dictionary range")
            dictionary_end = dictionary_offset + dictionary_compressed_bytes
            if dictionary_end > file_size:
                raise LazyAtomArchiveError("NCBAF3 dictionary exceeds archive boundary")
            handle.seek(dictionary_offset)
            dictionary_compressed = handle.read(dictionary_compressed_bytes)
            if len(dictionary_compressed) != dictionary_compressed_bytes:
                raise LazyAtomArchiveError("truncated NCBAF3 dictionary")
            try:
                dictionary_raw = zlib.decompress(dictionary_compressed)
            except zlib.error as exc:
                raise LazyAtomArchiveError("corrupt NCBAF3 dictionary stream") from exc
            if (len(dictionary_raw) != dictionary_raw_bytes
                    or _sha(dictionary_raw) != header.get("dictionary_sha256")):
                raise LazyAtomArchiveError("NCBAF3 dictionary size or digest mismatch")
            atom_dictionary_raw_bytes = int(header.get("atom_dictionary_raw_bytes", dictionary_raw_bytes))
            block_pattern_raw_bytes = int(header.get("block_pattern_raw_bytes", 0))
            if atom_dictionary_raw_bytes + block_pattern_raw_bytes != dictionary_raw_bytes:
                raise LazyAtomArchiveError("atom dictionary and block pattern section lengths mismatch")
            atom_dictionary_raw = dictionary_raw[:atom_dictionary_raw_bytes]
            block_pattern_raw = dictionary_raw[atom_dictionary_raw_bytes:]
            try:
                atoms = decode_dictionary(
                    atom_dictionary_raw,
                    atom_count,
                    atom_dim,
                    {
                        "dictionary_precision": dictionary_precision,
                        "dictionary_scale_bytes": dictionary_scale_bytes,
                        "dictionary_code_bytes": dictionary_code_bytes,
                    },
                )
                decoded_pattern_levels = deserialize_pattern_dictionaries(
                    block_pattern_raw, block_pattern_levels_meta
                )
            except QuantizationError as exc:
                raise LazyAtomArchiveError("invalid quantized NCBAF3 dictionary") from exc
            except BlockPatternError as exc:
                raise LazyAtomArchiveError("invalid NCBAF3 hierarchical block dictionary") from exc
            if (dictionary_precision == "fp16"
                    and len({_pack_f16(atom) for atom in atoms}) != atom_count):
                raise LazyAtomArchiveError("NCBAF3 FP16 dictionary has duplicate canonical atoms")

        seen: set[str] = set()
        spans: list[tuple[int, int]] = []
        for record in records:
            try:
                name = record["name"]
                shape = tuple(record["shape"])
                terms = int(record["terms"])
                id_count = int(record["id_count"])
                base_atom_id_count = int(record.get("base_atom_id_count", id_count))
                coefficient_count = int(record.get("coefficient_count", id_count))
                id_code_bytes = int(record.get("id_code_bytes", id_count * id_width))
                coefficient_scale_bytes = int(record.get("coefficient_scale_bytes", 0))
                coefficient_code_bytes = int(record.get("coefficient_code_bytes", id_count * 2))
                scale_count = int(record["scale_count"])
                residual_total = int(record["residual_total"])
                residual_mode = record.get("residual_mode", "sparse_int8")
                dense_residual_bytes = int(record.get("dense_residual_bytes", 0))
                raw_bytes = int(record["raw_bytes"])
                compressed_bytes = int(record["compressed_bytes"])
                offset = int(record["chunk_offset"])
            except (KeyError, TypeError, ValueError) as exc:
                raise LazyAtomArchiveError("invalid NCBAF3 tensor record") from exc
            if (not isinstance(name, str) or not name or name in seen or terms < 1
                    or min(id_count, scale_count, residual_total, raw_bytes) < 0
                    or compressed_bytes < 1 or offset < dictionary_end):
                raise LazyAtomArchiveError("invalid NCBAF3 tensor metadata")
            seen.add(name)
            count = _numel(shape)
            tile_count = (count + atom_dim - 1) // atom_dim
            try:
                expected_coeff_scale_bytes, expected_coeff_code_bytes = _coefficient_section_lengths(
                    coefficient_precision, coefficient_count, terms
                )
            except (LazyAtomArchiveError, QuantizationError) as exc:
                raise LazyAtomArchiveError(f"{name}: invalid coefficient quantization metadata") from exc
            if (coefficient_scale_bytes != expected_coeff_scale_bytes
                    or coefficient_code_bytes != expected_coeff_code_bytes):
                raise LazyAtomArchiveError(f"{name}: coefficient section byte counts mismatch")
            common_raw_bytes = (
                id_code_bytes + coefficient_scale_bytes
                + coefficient_code_bytes + scale_count * 2
            )
            if residual_mode == "sparse_int8":
                expected_raw_bytes = (
                    common_raw_bytes + scale_count
                    + residual_total * pos_width + residual_total
                )
                residual_layout_valid = dense_residual_bytes == 0
            elif residual_mode == "dense_int4":
                expected_dense_bytes = tile_count * ((atom_dim + 1) // 2)
                expected_raw_bytes = common_raw_bytes + dense_residual_bytes
                residual_layout_valid = (
                    residual_total == 0 and dense_residual_bytes == expected_dense_bytes
                )
            elif residual_mode == "adaptive_int4":
                dense_bytes_per_tile = (atom_dim + 1) // 2
                dense_tiles, remainder = divmod(dense_residual_bytes, dense_bytes_per_tile)
                sparse_tiles = tile_count - dense_tiles
                expected_raw_bytes = (
                    common_raw_bytes + scale_count + residual_total * pos_width
                    + (residual_total + 1) // 2 + dense_residual_bytes
                )
                residual_layout_valid = (
                    remainder == 0 and 0 <= dense_tiles <= tile_count
                    and 0 <= sparse_tiles
                    and residual_total <= sparse_tiles * atom_dim
                )
            else:
                raise LazyAtomArchiveError(f"{name}: unsupported residual mode")
            if (base_atom_id_count != tile_count * terms
                    or coefficient_count != base_atom_id_count
                    or id_count < 0 or id_code_bytes != pattern_packed_size(id_count, int(header.get("id_stream_bits", id_width * 8)))
                    or scale_count != tile_count
                    or residual_total > tile_count * atom_dim
                    or not residual_layout_valid
                    or raw_bytes != expected_raw_bytes
                    or offset + compressed_bytes > file_size):
                raise LazyAtomArchiveError(f"{name}: tensor chunk metadata/bounds mismatch")
            spans.append((offset, offset + compressed_bytes))
        spans.sort()
        cursor = dictionary_end
        for start, end in spans:
            if start != cursor or end <= start:
                raise LazyAtomArchiveError("NCBAF3 tensor chunks overlap or leave gaps")
            cursor = end
        if cursor != file_size:
            raise LazyAtomArchiveError("NCBAF3 archive has trailing bytes or missing chunks")
        instance = cls(source, header, atoms)
        instance._decoded_pattern_levels = decoded_pattern_levels
        instance._id_stream_vocab_size = int(header.get("id_stream_vocab_size", atom_count))
        instance._id_stream_bits = int(header.get("id_stream_bits", id_width * 8))
        return instance

    def tensor_names(self) -> tuple[str, ...]:
        return tuple(sorted(self.records))

    def tensor_shape(self, name: str) -> tuple[int, ...]:
        try:
            return tuple(self.records[name]["shape"])
        except KeyError as exc:
            raise LazyAtomArchiveError(f"unknown tensor: {name}") from exc

    def decode(self, name: str) -> tuple[float, ...]:
        record = self.records.get(name)
        if record is None:
            raise LazyAtomArchiveError(f"unknown tensor: {name}")
        with self.path.open("rb") as handle:
            handle.seek(record["chunk_offset"])
            compressed = handle.read(record["compressed_bytes"])
        if len(compressed) != record["compressed_bytes"]:
            raise LazyAtomArchiveError(f"{name}: truncated tensor chunk")
        try:
            raw = zlib.decompress(compressed)
        except zlib.error as exc:
            raise LazyAtomArchiveError(f"{name}: corrupt tensor chunk") from exc
        if (len(raw) != record["raw_bytes"]
                or _sha(raw) != record["chunk_sha256"]):
            raise LazyAtomArchiveError(f"{name}: tensor chunk size or digest mismatch")
        id_count = record["id_count"]
        base_atom_id_count = int(record.get("base_atom_id_count", id_count))
        coefficient_count = int(record.get("coefficient_count", id_count))
        id_width = self.header["atom_id_width"]
        id_code_bytes = int(record.get("id_code_bytes", id_count * id_width))
        scale_count = record["scale_count"]
        residual_total = record["residual_total"]
        pos_width = self.header["position_width"]
        position = 0

        def read_ids(count: int, width: int) -> tuple[int, ...]:
            nonlocal position
            size = count * width
            section = raw[position:position + size]
            if len(section) != size:
                raise LazyAtomArchiveError(f"{name}: truncated atom ID section")
            position += size
            return tuple(int.from_bytes(section[i:i + width], "little")
                         for i in range(0, size, width))

        def read_f16(count: int) -> tuple[float, ...]:
            nonlocal position
            size = count * 2
            section = raw[position:position + size]
            if len(section) != size:
                raise LazyAtomArchiveError(f"{name}: truncated FP16 section")
            position += size
            return _unpack_f16(section)

        id_raw = raw[position:position + id_code_bytes]
        if len(id_raw) != id_code_bytes:
            raise LazyAtomArchiveError(f"{name}: truncated hierarchical atom reference stream")
        position += id_code_bytes
        id_stream_bits = int(self.header.get("id_stream_bits", id_width * 8))
        try:
            encoded_ids = unpack_unsigned(id_raw, id_count, id_stream_bits)
            pattern_levels = deserialize_pattern_dictionaries(
                self.header.get("block_pattern_raw_bytes_data", b""),
                self.header.get("block_pattern_levels", []),
            ) if False else self._decoded_pattern_levels
            base_ids = decode_hierarchical_sequence(
                encoded_ids, base_atom_id_count, pattern_levels
            )
        except BlockPatternError as exc:
            raise LazyAtomArchiveError(f"{name}: invalid hierarchical atom reference stream") from exc
        ids = tuple(base_ids)
        coefficient_scale_bytes = int(record.get("coefficient_scale_bytes", 0))
        coefficient_code_bytes = int(record.get("coefficient_code_bytes", id_count * 2))
        coefficient_scale_raw = raw[position:position + coefficient_scale_bytes]
        if len(coefficient_scale_raw) != coefficient_scale_bytes:
            raise LazyAtomArchiveError(f"{name}: truncated coefficient scale section")
        position += coefficient_scale_bytes
        coefficient_code_raw = raw[position:position + coefficient_code_bytes]
        if len(coefficient_code_raw) != coefficient_code_bytes:
            raise LazyAtomArchiveError(f"{name}: truncated coefficient code section")
        position += coefficient_code_bytes
        try:
            coefficients = decode_coefficients(
                coefficient_scale_raw, coefficient_code_raw, coefficient_count,
                int(record["terms"]), self.header.get("coefficient_precision", "fp16"),
            )
        except QuantizationError as exc:
            raise LazyAtomArchiveError(f"{name}: invalid quantized coefficients") from exc
        scales = read_f16(scale_count)
        residual_mode = record.get("residual_mode", "sparse_int8")
        dense_residual_bytes = int(record.get("dense_residual_bytes", 0))
        if residual_mode == "sparse_int8":
            counts_raw = raw[position:position + scale_count]
            if len(counts_raw) != scale_count:
                raise LazyAtomArchiveError(f"{name}: truncated residual counts")
            position += scale_count
            residual_counts = tuple(counts_raw)
            positions = read_ids(residual_total, pos_width)
            residual_values = raw[position:position + residual_total]
            if len(residual_values) != residual_total:
                raise LazyAtomArchiveError(f"{name}: truncated residual values")
            position += residual_total
            dense_values = b""
        elif residual_mode == "dense_int4":
            residual_counts = tuple(0 for _ in range(scale_count))
            positions = ()
            residual_values = b""
            dense_values = raw[position:position + dense_residual_bytes]
            if len(dense_values) != dense_residual_bytes:
                raise LazyAtomArchiveError(f"{name}: truncated dense int4 residuals")
            position += dense_residual_bytes
        elif residual_mode == "adaptive_int4":
            counts_raw = raw[position:position + scale_count]
            if len(counts_raw) != scale_count:
                raise LazyAtomArchiveError(f"{name}: truncated adaptive residual counts")
            position += scale_count
            residual_counts = tuple(counts_raw)
            positions = read_ids(residual_total, pos_width)
            sparse_bytes = (residual_total + 1) // 2
            residual_values = raw[position:position + sparse_bytes]
            if len(residual_values) != sparse_bytes:
                raise LazyAtomArchiveError(f"{name}: truncated adaptive sparse int4 residuals")
            position += sparse_bytes
            dense_values = raw[position:position + dense_residual_bytes]
            if len(dense_values) != dense_residual_bytes:
                raise LazyAtomArchiveError(f"{name}: truncated adaptive dense int4 residuals")
            position += dense_residual_bytes
        else:
            raise LazyAtomArchiveError(f"{name}: unsupported residual mode")
        if (position != len(raw)
                or (residual_mode == "sparse_int8" and sum(residual_counts) != residual_total)
                or (residual_mode == "adaptive_int4"
                    and sum(count for count in residual_counts if count != 255) != residual_total)):
            raise LazyAtomArchiveError(f"{name}: invalid tensor chunk section boundaries")
        codes = TensorCodes(
            tuple(record["shape"]), int(record["terms"]), ids, coefficients,
            scales, residual_counts, positions, residual_values,
            residual_mode, dense_values,
        )
        try:
            values = codes.decode(self.atoms, self.atom_dim)
        except AtomFactorizationError as exc:
            raise LazyAtomArchiveError(f"{name}: invalid atom references or residuals") from exc
        self.tensor_chunk_reads += 1
        self.tensor_chunk_decompressed_bytes += len(raw)
        return values

    def decode_f32_bytes(self, name: str) -> bytes:
        values = self.decode(name)
        converted = array("f", values)
        if converted.itemsize != 4:
            raise LazyAtomArchiveError("platform float32 array item size is not 4 bytes")
        if sys.byteorder != "little":
            converted.byteswap()
        return converted.tobytes()

    def load_tensor(self, name: str, buffer: BoundedTensorBuffer | None = None) -> bytes:
        """Return little-endian FP32 tensor bytes, optionally reusing the LRU cache."""
        if name not in self.records:
            raise LazyAtomArchiveError(f"unknown tensor: {name}")
        if buffer is None:
            return self.decode_f32_bytes(name)
        key = str(self.path.resolve()) + "::" + name
        return buffer.get(key, lambda: self.decode_f32_bytes(name))

    def load_plan(
        self, plan: dict[str, Any], buffer: BoundedTensorBuffer | None = None
    ) -> dict[str, bytes]:
        """Load exactly the tensor names in a validated actual-router load plan."""
        if not isinstance(plan, dict) or plan.get("routing_source") != "actual_model_router_outputs":
            raise LazyAtomArchiveError("load plan must declare actual model router outputs")
        names = list(plan.get("global_tensor_keys", []))
        layers = plan.get("layers", {})
        if not isinstance(layers, dict):
            raise LazyAtomArchiveError("load plan layers must be a mapping")
        for layer in sorted(layers, key=lambda item: int(item)):
            entries = layers[layer]
            if not isinstance(entries, list):
                raise LazyAtomArchiveError("layer plan entries must be lists")
            names.extend(entries)
        if len(names) != len(set(names)):
            raise LazyAtomArchiveError("load plan contains duplicate tensor names")
        missing = sorted(set(names) - set(self.records))
        if missing:
            raise LazyAtomArchiveError(f"load plan refers to tensors absent from archive: {missing[:5]}")
        return {name: self.load_tensor(name, buffer) for name in names}

    def io_stats(self) -> dict[str, int]:
        return {
            "tensor_chunks_read": self.tensor_chunk_reads,
            "tensor_chunk_decompressed_bytes": self.tensor_chunk_decompressed_bytes,
            "indexed_tensor_chunks": len(self.records),
        }
