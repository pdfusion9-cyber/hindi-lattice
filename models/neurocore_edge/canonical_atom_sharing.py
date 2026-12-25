"""Bit-exact canonical atom sharing for bounded NeuroCore checkpoint shards.

Identical fixed-size byte atoms across tensor boundaries are stored once in a
shared dictionary; occurrences store compact dictionary indices. Raw tensor
bytes are never numerically converted, so decode is exact. This is a shard-level
storage codec, not a model inference or distillation engine.
"""
from __future__ import annotations

import hashlib
import json
import struct
import zlib
from dataclasses import dataclass
from typing import Iterable

MAGIC = b"NCUCAS1\0"
VERSION = 1
MAX_HEADER = 64 * 1024 * 1024


class CanonicalAtomError(ValueError):
    """Invalid archive or tensor metadata."""


@dataclass(frozen=True)
class TensorPayload:
    name: str
    dtype: str
    shape: tuple[int, ...]
    raw: bytes
    itemsize: int = 1


@dataclass(frozen=True)
class EncodedArchive:
    data: bytes
    stats: dict[str, int | float]


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _width(count: int) -> int:
    return 1 if count <= 256 else 2 if count <= 65536 else 4 if count <= 2**32 else 8


def encode_tensors(
    tensors: Iterable[TensorPayload], *, atom_bytes: int = 256, compression_level: int = 6
) -> EncodedArchive:
    """Encode one bounded shard/tensor group; exact duplicates share one atom."""
    if not isinstance(atom_bytes, int) or atom_bytes < 8 or atom_bytes > 2**20 or atom_bytes & (atom_bytes - 1):
        raise CanonicalAtomError("atom_bytes must be a power of two from 8 through 1,048,576")
    if not isinstance(compression_level, int) or not 0 <= compression_level <= 9:
        raise CanonicalAtomError("compression_level must be between 0 and 9")

    atom_to_id: dict[bytes, int] = {}
    atoms: list[bytes] = []
    all_indices: list[int] = []
    records: list[dict[str, object]] = []
    names: set[str] = set()
    source_bytes = 0

    for t in tensors:
        if not isinstance(t.name, str) or not t.name or t.name in names:
            raise CanonicalAtomError("tensor names must be non-empty and unique")
        if not isinstance(t.dtype, str) or not t.dtype or not isinstance(t.raw, bytes):
            raise CanonicalAtomError(f"{t.name}: invalid dtype or raw payload")
        if not t.shape or any(not isinstance(d, int) or d < 0 for d in t.shape):
            raise CanonicalAtomError(f"{t.name}: invalid shape")
        if not isinstance(t.itemsize, int) or t.itemsize <= 0 or atom_bytes % t.itemsize:
            raise CanonicalAtomError(f"{t.name}: invalid itemsize for atom_bytes")
        expected = 1
        for dim in t.shape:
            expected *= dim
        expected *= t.itemsize
        if not t.raw or expected != len(t.raw):
            raise CanonicalAtomError(f"{t.name}: empty payload or shape/itemsize byte mismatch")

        names.add(t.name)
        first_index = len(all_indices)
        count = (len(t.raw) + atom_bytes - 1) // atom_bytes
        for offset in range(0, len(t.raw), atom_bytes):
            atom = t.raw[offset : offset + atom_bytes].ljust(atom_bytes, b"\0")
            atom_id = atom_to_id.get(atom)
            if atom_id is None:
                atom_id = len(atoms)
                atom_to_id[atom] = atom_id
                atoms.append(atom)
            all_indices.append(atom_id)
        records.append({
            "name": t.name, "dtype": t.dtype, "shape": list(t.shape),
            "itemsize": t.itemsize, "nbytes": len(t.raw), "atom_count": count,
            "first_index": first_index, "sha256": _sha(t.raw),
        })
        source_bytes += len(t.raw)

    if not records:
        raise CanonicalAtomError("at least one tensor is required")
    index_width = _width(len(atoms))
    dictionary_raw = b"".join(atoms)
    indices_raw = b"".join(i.to_bytes(index_width, "little") for i in all_indices)
    dictionary_z = zlib.compress(dictionary_raw, compression_level)
    indices_z = zlib.compress(indices_raw, compression_level)
    header = {
        "format": "neurocore-canonical-atom-sharing", "version": VERSION,
        "atom_bytes": atom_bytes, "index_width": index_width,
        "unique_atoms": len(atoms), "references": len(all_indices),
        "source_bytes": source_bytes, "dictionary_sha256": _sha(dictionary_raw),
        "indices_sha256": _sha(indices_raw), "tensors": records,
    }
    header_raw = json.dumps(header, sort_keys=True, separators=(",", ":")).encode()
    if len(header_raw) > MAX_HEADER:
        raise CanonicalAtomError("header exceeds safety limit")
    out = bytearray(MAGIC)
    out += struct.pack("<Q", len(header_raw)) + header_raw
    out += struct.pack("<Q", len(dictionary_z)) + dictionary_z
    out += struct.pack("<Q", len(indices_z)) + indices_z
    blob = bytes(out)
    stats = {
        "source_bytes": source_bytes, "archive_bytes": len(blob),
        "unique_atoms": len(atoms), "references": len(all_indices),
        "duplicate_references": len(all_indices) - len(atoms),
        "atom_bytes": atom_bytes, "index_width": index_width,
        "compression_ratio": source_bytes / len(blob), "exact_lossless": 1,
    }
    return EncodedArchive(blob, stats)


def decode_tensors(blob: bytes) -> dict[str, TensorPayload]:
    """Decode the UCAS archive and verify all section and tensor digests."""
    if not isinstance(blob, bytes) or len(blob) < 24 or blob[:8] != MAGIC:
        raise CanonicalAtomError("invalid or truncated UCAS archive")
    pos = 8

    def section() -> bytes:
        nonlocal pos
        if pos + 8 > len(blob):
            raise CanonicalAtomError("truncated section length")
        size = struct.unpack_from("<Q", blob, pos)[0]
        pos += 8
        if size > len(blob) - pos:
            raise CanonicalAtomError("section length exceeds archive")
        data = blob[pos : pos + size]
        pos += size
        return data

    header_raw = section()
    if len(header_raw) > MAX_HEADER:
        raise CanonicalAtomError("header exceeds safety limit")
    try:
        header = json.loads(header_raw)
        dictionary = zlib.decompress(section())
        indices = zlib.decompress(section())
    except (ValueError, zlib.error, json.JSONDecodeError) as exc:
        raise CanonicalAtomError("invalid archive header or compressed section") from exc
    if pos != len(blob) or header.get("format") != "neurocore-canonical-atom-sharing" or header.get("version") != VERSION:
        raise CanonicalAtomError("unsupported format or trailing archive bytes")

    atom_bytes, width, unique = header.get("atom_bytes"), header.get("index_width"), header.get("unique_atoms")
    references = header.get("references")
    if (not isinstance(atom_bytes, int) or atom_bytes < 8 or atom_bytes & (atom_bytes - 1)
            or width not in (1, 2, 4, 8) or not isinstance(unique, int) or unique < 1
            or not isinstance(references, int) or references < 1):
        raise CanonicalAtomError("invalid atom/index metadata")
    if len(dictionary) != unique * atom_bytes or len(indices) != references * width:
        raise CanonicalAtomError("dictionary or index size mismatch")
    if _sha(dictionary) != header.get("dictionary_sha256") or _sha(indices) != header.get("indices_sha256"):
        raise CanonicalAtomError("dictionary or index digest mismatch")

    restored: dict[str, TensorPayload] = {}
    total_source = 0
    for rec in header.get("tensors", []):
        try:
            name, dtype, shape = rec["name"], rec["dtype"], rec["shape"]
            itemsize, nbytes = rec["itemsize"], rec["nbytes"]
            count, first, digest = rec["atom_count"], rec["first_index"], rec["sha256"]
        except (KeyError, TypeError) as exc:
            raise CanonicalAtomError("invalid tensor record") from exc
        if (not isinstance(name, str) or not name or name in restored or not isinstance(dtype, str)
                or not isinstance(shape, list) or not shape or any(not isinstance(d, int) or d < 0 for d in shape)
                or not isinstance(itemsize, int) or itemsize <= 0 or not isinstance(nbytes, int) or nbytes <= 0
                or not isinstance(count, int) or not isinstance(first, int) or first < 0):
            raise CanonicalAtomError("invalid tensor metadata")
        expected = 1
        for dim in shape:
            expected *= dim
        if expected * itemsize != nbytes or count != (nbytes + atom_bytes - 1) // atom_bytes:
            raise CanonicalAtomError(f"{name}: shape or atom count mismatch")
        if first + count > references:
            raise CanonicalAtomError(f"{name}: index range outside archive")
        output = bytearray()
        for index in range(first, first + count):
            atom_id = int.from_bytes(indices[index * width : (index + 1) * width], "little")
            if atom_id >= unique:
                raise CanonicalAtomError(f"{name}: atom ID outside dictionary")
            start = atom_id * atom_bytes
            output += dictionary[start : start + atom_bytes]
        raw = bytes(output[:nbytes])
        if _sha(raw) != digest:
            raise CanonicalAtomError(f"{name}: reconstructed tensor digest mismatch")
        restored[name] = TensorPayload(name, dtype, tuple(shape), raw, itemsize)
        total_source += nbytes
    if not restored or total_source != header.get("source_bytes"):
        raise CanonicalAtomError("tensor inventory/source byte count mismatch")
    return restored
