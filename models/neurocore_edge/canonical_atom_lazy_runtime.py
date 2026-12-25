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

MAGIC = b"NCBAF3\0\0"
VERSION = 3
MAX_HEADER = 64 * 1024 * 1024


class LazyAtomArchiveError(ValueError):
    """Invalid chunked canonical atom archive."""


def _tensor_chunk(tensor: TensorCodes, id_width: int, pos_width: int,
                  atom_dim: int) -> bytes:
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
        return b"".join((
            b"".join(int(value).to_bytes(id_width, "little") for value in tensor.atom_ids),
            _pack_f16(tensor.coefficients),
            _pack_f16(tensor.residual_scales),
            *residual_sections,
        ))
    except (OverflowError, struct.error) as exc:
        raise LazyAtomArchiveError("tensor code cannot be serialized") from exc

def write_lazy_archive(
    model: ModelAtomPack, path: str | Path, compression_level: int = 6
) -> dict[str, Any]:
    """Write a single global dictionary plus independently compressed tensors."""
    if not isinstance(model, ModelAtomPack):
        raise TypeError("model must be a ModelAtomPack")
    if not 0 <= compression_level <= 9:
        raise ValueError("compression_level must be between 0 and 9")
    if model.atom_dim < 1 or not model.atoms or not model.tensors:
        raise LazyAtomArchiveError("model pack is empty")
    if any(len(atom) != model.atom_dim for atom in model.atoms):
        raise LazyAtomArchiveError("global atom dimensions are inconsistent")

    atom_raw = _pack_f16(value for atom in model.atoms for value in atom)
    atom_z = zlib.compress(atom_raw, compression_level)
    atom_id_width = _id_width(len(model.atoms))
    pos_width = _position_width(model.atom_dim)

    chunks: list[tuple[str, bytes, bytes, dict[str, Any]]] = []
    seen_names: set[str] = set()
    for name in sorted(model.tensors):
        if not isinstance(name, str) or not name or name in seen_names:
            raise LazyAtomArchiveError("tensor names must be nonempty and unique")
        seen_names.add(name)
        tensor = model.tensors[name]
        _numel(tensor.shape)
        raw = _tensor_chunk(tensor, atom_id_width, pos_width, model.atom_dim)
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
            "id_count": len(tensor.atom_ids),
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
        "atom_count": len(model.atoms),
        "atom_id_width": atom_id_width,
        "position_width": pos_width,
        "dictionary_offset": 0,
        "dictionary_raw_bytes": len(atom_raw),
        "dictionary_compressed_bytes": len(atom_z),
        "dictionary_sha256": _sha(atom_raw),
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
        "tensor_count": len(chunks),
        "global_unique_atoms": len(model.atoms),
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
                id_width = int(header["atom_id_width"])
                pos_width = int(header["position_width"])
                dictionary_offset = int(header["dictionary_offset"])
                dictionary_raw_bytes = int(header["dictionary_raw_bytes"])
                dictionary_compressed_bytes = int(header["dictionary_compressed_bytes"])
                records = header["tensors"]
            except (KeyError, TypeError, ValueError) as exc:
                raise LazyAtomArchiveError("invalid NCBAF3 dictionary metadata") from exc
            if (atom_dim < 1 or atom_count < 1 or id_width != _id_width(atom_count)
                    or pos_width != _position_width(atom_dim)
                    or dictionary_offset != 12 + header_length
                    or dictionary_raw_bytes != atom_dim * atom_count * 2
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
            values = _unpack_f16(dictionary_raw)
            atoms = tuple(tuple(values[i * atom_dim:(i + 1) * atom_dim])
                          for i in range(atom_count))
            if len({_pack_f16(atom) for atom in atoms}) != atom_count:
                raise LazyAtomArchiveError("NCBAF3 dictionary has duplicate canonical atoms")

        seen: set[str] = set()
        spans: list[tuple[int, int]] = []
        for record in records:
            try:
                name = record["name"]
                shape = tuple(record["shape"])
                terms = int(record["terms"])
                id_count = int(record["id_count"])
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
            common_raw_bytes = id_count * id_width + id_count * 2 + scale_count * 2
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
            if (id_count != tile_count * terms or scale_count != tile_count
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
        return cls(source, header, atoms)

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
        scale_count = record["scale_count"]
        residual_total = record["residual_total"]
        id_width = self.header["atom_id_width"]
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

        ids = read_ids(id_count, id_width)
        coefficients = read_f16(id_count)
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
