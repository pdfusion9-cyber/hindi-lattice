"""Model-wide canonical basis atom factorization with sparse residuals.

One global atom dictionary is stored once for the entire model. Every layer,
tensor and expert stores references into that one canonical ID namespace.
Weight tiles are reconstructed from a small sum of shared basis atoms plus a
configurable top-k sparse residual. This is an experimental lossy codec:
quality must be measured on the complete model before deployment.
"""
from __future__ import annotations

import hashlib
import json
import math
import struct
import zlib
from dataclasses import dataclass
from typing import Sequence

MAGIC = b"NCBAF2\0\0"
VERSION = 2
NCBAF3_MAGIC = b"NCBAF3\0\0"
NCBAF3_VERSION = 3
MAX_HEADER = 16 * 1024 * 1024


class AtomFactorizationError(ValueError):
    """Invalid model-wide atom dictionary, tensor codes, or archive."""


def _f16(value: float) -> float:
    try:
        return struct.unpack("<e", struct.pack("<e", float(value)))[0]
    except (OverflowError, struct.error) as exc:
        raise AtomFactorizationError("value does not fit float16") from exc


def _pack_f16(values) -> bytes:
    try:
        return b"".join(struct.pack("<e", float(v)) for v in values)
    except (OverflowError, struct.error) as exc:
        raise AtomFactorizationError("value does not fit float16") from exc


def _unpack_f16(data: bytes) -> tuple[float, ...]:
    if len(data) % 2:
        raise AtomFactorizationError("invalid float16 section length")
    return tuple(v[0] for v in struct.iter_unpack("<e", data))


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _numel(shape: Sequence[int]) -> int:
    if not shape or any(type(dim) is not int or dim <= 0 for dim in shape):
        raise AtomFactorizationError("shape must contain positive integer dimensions")
    count = 1
    for dim in shape:
        count *= dim
    return count


def _id_width(count: int) -> int:
    return 1 if count <= 256 else 2 if count <= 65536 else 4


def _position_width(dim: int) -> int:
    return 1 if dim <= 256 else 2 if dim <= 65536 else 4


def canonicalize_atoms(atoms):
    """Deduplicate atoms after the selected storage precision (FP16) is applied."""
    serialized = []
    for atom in atoms:
        vector = tuple(float(value) for value in atom)
        if not vector or any(not math.isfinite(value) for value in vector):
            raise AtomFactorizationError("atoms must be nonempty and finite")
        raw = _pack_f16(vector)
        unpacked = _unpack_f16(raw)
        if any(not math.isfinite(value) for value in unpacked):
            raise AtomFactorizationError("atom overflows FP16")
        serialized.append(raw)
    if not serialized or len({len(raw) for raw in serialized}) != 1:
        raise AtomFactorizationError("all atoms must have the same nonzero dimension")
    unique = sorted(set(serialized))
    bank = tuple(_unpack_f16(raw) for raw in unique)
    lookup = {raw: index for index, raw in enumerate(unique)}
    return bank, tuple(lookup[raw] for raw in serialized)


def fit_atoms(samples, atom_count: int, iterations: int = 8):
    """Fit a deterministic shared dictionary from fixed-width model weight tiles."""
    rows = [tuple(float(value) for value in row) for row in samples]
    if not rows or not rows[0]:
        raise AtomFactorizationError("atom training samples are empty")
    dim = len(rows[0])
    if any(len(row) != dim or any(not math.isfinite(v) for v in row) for row in rows):
        raise AtomFactorizationError("all atom samples must be finite and have equal dimensions")
    if type(atom_count) is not int or not 1 <= atom_count <= len(rows):
        raise AtomFactorizationError("atom_count must be within the sample count")
    if type(iterations) is not int or not 1 <= iterations <= 100:
        raise AtomFactorizationError("iterations must be between 1 and 100")

    def distance(left, right):
        return sum((a - b) ** 2 for a, b in zip(left, right))

    first = max(range(len(rows)), key=lambda i: (sum(v * v for v in rows[i]), -i))
    centers = [list(rows[first])]
    nearest = [distance(row, centers[0]) for row in rows]
    chosen = {first}
    while len(centers) < atom_count:
        candidate = max((i for i in range(len(rows)) if i not in chosen),
                        key=lambda i: (nearest[i], -i))
        chosen.add(candidate)
        centers.append(list(rows[candidate]))
        for i, row in enumerate(rows):
            nearest[i] = min(nearest[i], distance(row, centers[-1]))

    for _ in range(iterations):
        buckets = [[] for _ in centers]
        for row in rows:
            index = min(range(len(centers)), key=lambda i: (distance(row, centers[i]), i))
            buckets[index].append(row)
        for index, bucket in enumerate(buckets):
            if bucket:
                centers[index] = [
                    sum(row[column] for row in bucket) / len(bucket)
                    for column in range(dim)
                ]
    return canonicalize_atoms(centers)[0]


def fit_model_atoms(tensors, atom_dim: int, atom_count: int,
                    max_samples: int = 10000, iterations: int = 8):
    """Fit exactly one codebook from sampled tiles across all layers and experts.

    tensors maps parameter names to (flat_values, shape). Samples are selected
    deterministically across the entire state dict; no tensor gets its own bank.
    """
    if not isinstance(tensors, dict) or not tensors:
        raise AtomFactorizationError("model tensor inventory is empty")
    if type(atom_dim) is not int or atom_dim < 1:
        raise AtomFactorizationError("atom_dim must be positive")
    if type(max_samples) is not int or max_samples < 1:
        raise AtomFactorizationError("max_samples must be positive")

    ordered = []
    total_tiles = 0
    for name in sorted(tensors):
        if not isinstance(name, str) or not name:
            raise AtomFactorizationError("tensor names must be nonempty strings")
        values, shape = tensors[name]
        if len(values) != _numel(shape):
            raise AtomFactorizationError(f"{name}: value count does not match shape")
        ordered.append((name, values))
        total_tiles += (len(values) + atom_dim - 1) // atom_dim

    stride = max(1, (total_tiles + max_samples - 1) // max_samples)
    samples = []
    global_tile = 0
    for _, values in ordered:
        for start in range(0, len(values), atom_dim):
            if global_tile % stride == 0 and len(samples) < max_samples:
                tile = [float(v) for v in values[start:start + atom_dim]]
                tile.extend([0.0] * (atom_dim - len(tile)))
                samples.append(tuple(tile))
            global_tile += 1
    return fit_atoms(samples, atom_count=atom_count, iterations=iterations)


@dataclass(frozen=True)
class TensorCodes:
    """Sparse references into the one model-wide dictionary."""

    shape: tuple[int, ...]
    terms: int
    atom_ids: tuple[int, ...]
    coefficients: tuple[float, ...]
    residual_scales: tuple[float, ...]
    residual_counts: tuple[int, ...]
    residual_positions: tuple[int, ...]
    residual_values: bytes
    residual_mode: str = "sparse_int8"
    dense_residual_values: bytes = b""

    def decode(self, atoms, atom_dim: int):
        value_count = _numel(self.shape)
        tile_count = (value_count + atom_dim - 1) // atom_dim
        if self.terms < 1 or len(self.atom_ids) != tile_count * self.terms:
            raise AtomFactorizationError("atom ID count does not match tensor shape")
        if len(self.coefficients) != len(self.atom_ids):
            raise AtomFactorizationError("coefficient count does not match atom IDs")
        if len(self.residual_scales) != tile_count:
            raise AtomFactorizationError("residual scale count does not match tensor tiles")

        dense_bytes_per_tile = (atom_dim + 1) // 2
        if self.residual_mode == "sparse_int8":
            if (len(self.residual_counts) != tile_count
                    or sum(self.residual_counts) != len(self.residual_positions)
                    or len(self.residual_positions) != len(self.residual_values)
                    or self.dense_residual_values):
                raise AtomFactorizationError("sparse residual inventory is inconsistent")
        elif self.residual_mode == "dense_int4":
            if (len(self.residual_counts) != tile_count
                    or any(self.residual_counts)
                    or self.residual_positions or self.residual_values
                    or len(self.dense_residual_values) != tile_count * dense_bytes_per_tile):
                raise AtomFactorizationError("dense int4 residual inventory is inconsistent")
        elif self.residual_mode == "adaptive_int4":
            if len(self.residual_counts) != tile_count:
                raise AtomFactorizationError("adaptive int4 residual count inventory is inconsistent")
            dense_tiles = sum(count == 255 for count in self.residual_counts)
            sparse_total = sum(count for count in self.residual_counts if count != 255)
            if (any(count > atom_dim for count in self.residual_counts if count != 255)
                    or sparse_total != len(self.residual_positions)
                    or len(self.residual_values) != (sparse_total + 1) // 2
                    or len(self.dense_residual_values) != dense_tiles * dense_bytes_per_tile):
                raise AtomFactorizationError("adaptive int4 residual inventory is inconsistent")
            if sparse_total % 2 and self.residual_values and self.residual_values[-1] & 0xF0:
                raise AtomFactorizationError("adaptive int4 sparse padding nibble must be zero")
            if atom_dim % 2 and any(
                self.dense_residual_values[offset + dense_bytes_per_tile - 1] & 0xF0
                for offset in range(0, len(self.dense_residual_values), dense_bytes_per_tile)
            ):
                raise AtomFactorizationError("adaptive int4 dense padding nibble must be zero")
        else:
            raise AtomFactorizationError("unsupported residual mode")

        output = []
        reference = 0
        residual_offset = 0
        dense_offset = 0
        for tile in range(tile_count):
            block = [0.0] * atom_dim
            for _ in range(self.terms):
                atom_id = self.atom_ids[reference]
                coefficient = self.coefficients[reference]
                reference += 1
                if not 0 <= atom_id < len(atoms):
                    raise AtomFactorizationError("atom ID outside global dictionary")
                atom = atoms[atom_id]
                if len(atom) != atom_dim:
                    raise AtomFactorizationError("atom dimension mismatch")
                for index, value in enumerate(atom):
                    block[index] += coefficient * value

            scale = self.residual_scales[tile]
            if self.residual_mode == "sparse_int8":
                count = self.residual_counts[tile]
                seen = set()
                for offset in range(residual_offset, residual_offset + count):
                    position = self.residual_positions[offset]
                    if not 0 <= position < atom_dim or position in seen:
                        raise AtomFactorizationError("invalid or duplicate sparse residual position")
                    seen.add(position)
                    quantized = self.residual_values[offset]
                    signed = quantized if quantized < 128 else quantized - 256
                    block[position] += signed * scale
                residual_offset += count
            elif self.residual_mode == "dense_int4" or (
                self.residual_mode == "adaptive_int4" and self.residual_counts[tile] == 255
            ):
                packed = self.dense_residual_values[
                    dense_offset:dense_offset + dense_bytes_per_tile
                ]
                dense_offset += dense_bytes_per_tile
                for index in range(atom_dim):
                    byte = packed[index // 2]
                    nibble = (byte & 0x0F) if index % 2 == 0 else (byte >> 4)
                    signed = nibble if nibble < 8 else nibble - 16
                    if signed == -8:
                        raise AtomFactorizationError("dense int4 residual uses reserved -8 code")
                    block[index] += signed * scale
            else:
                count = self.residual_counts[tile]
                seen = set()
                for offset in range(residual_offset, residual_offset + count):
                    position = self.residual_positions[offset]
                    if not 0 <= position < atom_dim or position in seen:
                        raise AtomFactorizationError("invalid or duplicate adaptive residual position")
                    seen.add(position)
                    packed_value = self.residual_values[offset // 2]
                    nibble = (packed_value & 0x0F) if offset % 2 == 0 else (packed_value >> 4)
                    signed = nibble if nibble < 8 else nibble - 16
                    if signed == -8:
                        raise AtomFactorizationError("adaptive int4 residual uses reserved -8 code")
                    block[position] += signed * scale
                residual_offset += count
            output.extend(block)
        return tuple(output[:value_count])


@dataclass(frozen=True)
class ModelAtomPack:
    """A single canonical atom dictionary shared by every model tensor."""

    atom_dim: int
    atoms: tuple[tuple[float, ...], ...]
    tensors: dict[str, TensorCodes]

    def decode(self, name: str):
        if name not in self.tensors:
            raise AtomFactorizationError(f"missing tensor: {name}")
        return self.tensors[name].decode(self.atoms, self.atom_dim)

    def validate_shapes(self, expected_shapes, strict: bool = True):
        expected = {name: tuple(shape) for name, shape in expected_shapes.items()}
        present = set(self.tensors)
        required = set(expected)
        if strict and present != required:
            raise AtomFactorizationError(
                f"state dict keys differ; missing={sorted(required-present)}, extra={sorted(present-required)}"
            )
        for name in present & required:
            if self.tensors[name].shape != expected[name]:
                raise AtomFactorizationError(f"{name}: parameter shape mismatch")
        return {name: self.decode(name) for name in sorted(present)}

    def metrics(self, originals):
        if set(originals) != set(self.tensors):
            raise AtomFactorizationError("metrics require the complete packed tensor inventory")
        total = 0
        squared_error = 0.0
        maximum_error = 0.0
        source_bytes = 0
        for name, source in originals.items():
            decoded = self.decode(name)
            if len(decoded) != len(source):
                raise AtomFactorizationError(f"{name}: decoded length mismatch")
            for expected, actual in zip(source, decoded):
                error = float(expected) - actual
                squared_error += error * error
                maximum_error = max(maximum_error, abs(error))
            total += len(source)
            source_bytes += len(source) * 4
        archive_bytes = len(self.to_bytes())
        mse = squared_error / total if total else 0.0
        return {
            "tensor_count": len(self.tensors),
            "global_unique_atoms": len(self.atoms),
            "weight_values": total,
            "mse": mse,
            "rmse": math.sqrt(mse),
            "max_abs_error": maximum_error,
            "source_float32_bytes": source_bytes,
            "archive_bytes": archive_bytes,
            "compression_ratio_vs_float32": source_bytes / archive_bytes if archive_bytes else 0.0,
            "bits_per_weight": 8.0 * archive_bytes / total if total else 0.0,
        }

    def to_bytes(self):
        if self.atom_dim < 1 or not self.atoms or not self.tensors:
            raise AtomFactorizationError("model pack requires atoms and tensors")
        if any(len(atom) != self.atom_dim for atom in self.atoms):
            raise AtomFactorizationError("global atom dimensions are inconsistent")
        atom_raw = _pack_f16(value for atom in self.atoms for value in atom)
        id_width = _id_width(len(self.atoms))
        position_width = _position_width(self.atom_dim)
        payload = bytearray(atom_raw)
        records = []
        for name in sorted(self.tensors):
            if not name:
                raise AtomFactorizationError("tensor names cannot be empty")
            tensor = self.tensors[name]
            if tensor.residual_mode != "sparse_int8":
                raise AtomFactorizationError(
                    "NCBAF2 serialization supports sparse_int8 residuals only; use NCBAF3 for dense_int4"
                )
            if len(tensor.atom_ids) != len(tensor.coefficients):
                raise AtomFactorizationError(f"{name}: atom ID/coefficient count mismatch")
            if sum(tensor.residual_counts) != len(tensor.residual_positions):
                raise AtomFactorizationError(f"{name}: residual count mismatch")
            payload.extend(b"".join(i.to_bytes(id_width, "little") for i in tensor.atom_ids))
            payload.extend(_pack_f16(tensor.coefficients))
            payload.extend(_pack_f16(tensor.residual_scales))
            payload.extend(bytes(tensor.residual_counts))
            payload.extend(b"".join(p.to_bytes(position_width, "little") for p in tensor.residual_positions))
            payload.extend(tensor.residual_values)
            records.append({
                "name": name, "shape": list(tensor.shape), "terms": tensor.terms,
                "id_count": len(tensor.atom_ids), "scale_count": len(tensor.residual_scales),
                "residual_counts": len(tensor.residual_counts),
                "residual_count_total": len(tensor.residual_positions),
                "residual_position_width": position_width,
            })
        header = {
            "format": "neurocore-model-global-canonical-atoms",
            "version": VERSION, "atom_dim": self.atom_dim,
            "atom_count": len(self.atoms), "id_width": id_width,
            "tensors": records, "payload_sha256": _sha(payload),
        }
        header_raw = json.dumps(header, sort_keys=True, separators=(",", ":")).encode("utf-8")
        if len(header_raw) > MAX_HEADER:
            raise AtomFactorizationError("archive header exceeds safety limit")
        return MAGIC + struct.pack("<I", len(header_raw)) + header_raw + zlib.compress(payload, 9)

    @classmethod
    def from_bytes(cls, archive: bytes):
        if not isinstance(archive, bytes) or len(archive) < 12 or archive[:8] != MAGIC:
            raise AtomFactorizationError("invalid model atom archive")
        header_length = struct.unpack_from("<I", archive, 8)[0]
        if header_length > MAX_HEADER or 12 + header_length > len(archive):
            raise AtomFactorizationError("invalid archive header length")
        try:
            header = json.loads(archive[12:12 + header_length])
            payload = zlib.decompress(archive[12 + header_length:])
        except (ValueError, zlib.error, json.JSONDecodeError) as exc:
            raise AtomFactorizationError("corrupt model atom archive") from exc
        if (header.get("format") != "neurocore-model-global-canonical-atoms"
                or header.get("version") != VERSION
                or _sha(payload) != header.get("payload_sha256")):
            raise AtomFactorizationError("archive format/version/digest mismatch")
        try:
            atom_dim = int(header["atom_dim"])
            atom_count = int(header["atom_count"])
            id_width = int(header["id_width"])
            records = header["tensors"]
        except (KeyError, TypeError, ValueError) as exc:
            raise AtomFactorizationError("invalid model archive metadata") from exc
        if atom_dim < 1 or atom_count < 1 or id_width not in (1, 2, 4) or not isinstance(records, list):
            raise AtomFactorizationError("invalid global atom dictionary metadata")
        atom_bytes = atom_dim * atom_count * 2
        if atom_bytes > len(payload):
            raise AtomFactorizationError("truncated global atom dictionary")
        atom_values = _unpack_f16(payload[:atom_bytes])
        atoms = tuple(tuple(atom_values[i * atom_dim:(i + 1) * atom_dim])
                      for i in range(atom_count))
        if len({_pack_f16(atom) for atom in atoms}) != atom_count:
            raise AtomFactorizationError("global dictionary contains duplicate canonical atoms")

        position_width = _position_width(atom_dim)
        position = atom_bytes
        tensors = {}
        for record in records:
            try:
                name = record["name"]
                shape = tuple(record["shape"])
                terms = int(record["terms"])
                id_count = int(record["id_count"])
                scale_count = int(record["scale_count"])
                count_count = int(record["residual_counts"])
                residual_total = int(record["residual_count_total"])
                record_pos_width = int(record["residual_position_width"])
            except (KeyError, TypeError, ValueError) as exc:
                raise AtomFactorizationError("invalid tensor record") from exc
            if (not isinstance(name, str) or not name or name in tensors or terms < 1
                    or min(id_count, scale_count, count_count, residual_total) < 0
                    or record_pos_width != position_width):
                raise AtomFactorizationError("invalid tensor metadata")
            _numel(shape)
            id_bytes = id_count * id_width
            coeff_bytes = id_count * 2
            scale_bytes = scale_count * 2
            counts_bytes = count_count
            positions_bytes = residual_total * position_width
            value_bytes = residual_total
            end = position + id_bytes + coeff_bytes + scale_bytes + counts_bytes + positions_bytes + value_bytes
            if end > len(payload):
                raise AtomFactorizationError(f"{name}: truncated tensor code section")
            raw = payload[position:position + id_bytes]; position += id_bytes
            ids = tuple(int.from_bytes(raw[i:i + id_width], "little")
                        for i in range(0, len(raw), id_width))
            coeffs = _unpack_f16(payload[position:position + coeff_bytes]); position += coeff_bytes
            scales = _unpack_f16(payload[position:position + scale_bytes]); position += scale_bytes
            counts = tuple(payload[position:position + counts_bytes]); position += counts_bytes
            raw_positions = payload[position:position + positions_bytes]; position += positions_bytes
            positions = tuple(int.from_bytes(raw_positions[i:i + position_width], "little")
                              for i in range(0, len(raw_positions), position_width))
            values = payload[position:position + value_bytes]; position += value_bytes
            if len(counts) != scale_count or sum(counts) != residual_total:
                raise AtomFactorizationError(f"{name}: residual counts/scales mismatch")
            tensor = TensorCodes(shape, terms, ids, coeffs, scales, counts, positions, values)
            tensor.decode(atoms, atom_dim)
            tensors[name] = tensor
        if position != len(payload) or not tensors:
            raise AtomFactorizationError("trailing payload or empty tensor inventory")
        return cls(atom_dim, atoms, tensors)


def encode_model(tensors, atoms, terms: int = 2, residual_keep: int = 8):
    """Encode all model tensors using one atom bank and top-k sparse residuals.

    residual_keep is the maximum number of residual coordinates retained per
    tile. Increasing it improves reconstruction but increases storage. Set it
    to zero for atom-only encoding. All tensors must use one shared atom shape.
    """
    if not isinstance(tensors, dict) or not tensors:
        raise AtomFactorizationError("model tensor inventory is empty")
    if type(terms) is not int or terms < 1 or terms > 64:
        raise AtomFactorizationError("terms must be between 1 and 64")
    if type(residual_keep) is not int or residual_keep < 0:
        raise AtomFactorizationError("residual_keep must be nonnegative")
    bank, _ = canonicalize_atoms(atoms)
    atom_dim = len(bank[0])
    if residual_keep > atom_dim:
        raise AtomFactorizationError("residual_keep cannot exceed atom_dim")
    tensors_out = {}
    for name in sorted(tensors):
        if not isinstance(name, str) or not name:
            raise AtomFactorizationError("tensor names must be nonempty")
        values, shape = tensors[name]
        count = _numel(shape)
        source = tuple(float(value) for value in values)
        if len(source) != count or any(not math.isfinite(v) for v in source):
            raise AtomFactorizationError(f"{name}: values must be finite and match shape")
        ids, coefficients, scales, residual_counts = [], [], [], []
        residual_positions, residual_values = [], []
        tile_count = (count + atom_dim - 1) // atom_dim
        for tile in range(tile_count):
            start = tile * atom_dim
            block = list(source[start:start + atom_dim])
            block.extend([0.0] * (atom_dim - len(block)))
            residual = block[:]
            for _ in range(terms):
                best_id = None
                best_score = -1.0
                best_coefficient = 0.0
                for atom_id, atom in enumerate(bank):
                    norm = sum(value * value for value in atom)
                    if norm <= 1e-20:
                        continue
                    dot = sum(left * right for left, right in zip(residual, atom))
                    score = abs(dot) / math.sqrt(norm)
                    if score > best_score:
                        best_id = atom_id
                        best_score = score
                        best_coefficient = dot / norm
                if best_id is None:
                    raise AtomFactorizationError("global atom bank contains only zero atoms")
                coefficient = _f16(best_coefficient)
                ids.append(best_id)
                coefficients.append(coefficient)
                residual = [left - coefficient * right
                            for left, right in zip(residual, bank[best_id])]

            selected = sorted(range(atom_dim), key=lambda i: (-abs(residual[i]), i))[:residual_keep]
            selected = [i for i in selected if residual[i] != 0.0]
            max_abs = max((abs(residual[i]) for i in selected), default=0.0)
            scale = _f16(max_abs / 127.0) if max_abs else 0.0
            if max_abs and scale == 0.0:
                scale = 5.960464477539063e-08
            scales.append(scale)
            residual_counts.append(len(selected))
            for index in selected:
                quantized = max(-127, min(127, int(round(residual[index] / scale))))
                residual_positions.append(index)
                residual_values.append(quantized & 0xFF)

        tensor = TensorCodes(
            tuple(shape), terms, tuple(ids), tuple(coefficients), tuple(scales),
            tuple(residual_counts), tuple(residual_positions), bytes(residual_values)
        )
        tensor.decode(bank, atom_dim)
        tensors_out[name] = tensor
    return ModelAtomPack(atom_dim, bank, tensors_out)
