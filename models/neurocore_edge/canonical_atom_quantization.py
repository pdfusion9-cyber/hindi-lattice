"""Bit-packed grouped quantizers for NeuroCore's shared canonical atoms.

INT4/INT6/INT8 values are physically bit-packed. Dictionary atoms use one
FP16 scale per atom; coefficients use one FP16 scale per term slot per tensor.
Quantized dictionary atoms that become identical are globally deduplicated.
"""
from __future__ import annotations

import math
import struct
from typing import Sequence


PRECISIONS = ("fp16", "int8", "int6", "int4")


class QuantizationError(ValueError):
    """Invalid quantization metadata or payload."""


def bits_for(precision: str) -> int | None:
    if precision == "fp16":
        return None
    if precision not in PRECISIONS:
        raise QuantizationError(f"unsupported precision: {precision}")
    return int(precision[3:])


def _fp16(value: float) -> float:
    try:
        return struct.unpack("<e", struct.pack("<e", float(value)))[0]
    except (OverflowError, struct.error) as exc:
        raise QuantizationError("value cannot be represented as FP16") from exc


def _fp16_bytes(values: Sequence[float]) -> bytes:
    try:
        return b"".join(struct.pack("<e", float(value)) for value in values)
    except (OverflowError, struct.error) as exc:
        raise QuantizationError("value cannot be represented as FP16") from exc


def _read_fp16(data: bytes) -> tuple[float, ...]:
    if len(data) % 2:
        raise QuantizationError("FP16 section has odd byte length")
    return tuple(value[0] for value in struct.iter_unpack("<e", data))


def _scale(value: float) -> float:
    result = _fp16(value)
    return 5.960464477539063e-08 if value > 0.0 and result == 0.0 else result


def packed_size(count: int, bits: int) -> int:
    if type(count) is not int or count < 0 or bits not in (2, 3, 4, 6, 8):
        raise QuantizationError("invalid packed value count or bit width")
    return (count * bits + 7) // 8


def pack_signed(values: Sequence[int], bits: int) -> bytes:
    if bits not in (2, 3, 4, 6, 8):
        raise QuantizationError("only 2, 3, 4, 6, and 8-bit signed packing is supported")
    qmax = (1 << (bits - 1)) - 1
    mask = (1 << bits) - 1
    accumulator = 0
    pending = 0
    output = bytearray()
    for value in values:
        if type(value) is not int or not -qmax <= value <= qmax:
            raise QuantizationError("quantized value outside symmetric signed range")
        accumulator |= (value & mask) << pending
        pending += bits
        while pending >= 8:
            output.append(accumulator & 0xFF)
            accumulator >>= 8
            pending -= 8
    if pending:
        output.append(accumulator & 0xFF)
    return bytes(output)


def unpack_signed(data: bytes, count: int, bits: int) -> tuple[int, ...]:
    expected = packed_size(count, bits)
    if not isinstance(data, bytes) or len(data) != expected:
        raise QuantizationError("packed byte length does not match value count")
    mask = (1 << bits) - 1
    sign_bit = 1 << (bits - 1)
    accumulator = 0
    pending = 0
    cursor = 0
    values = []
    for _ in range(count):
        while pending < bits:
            accumulator |= data[cursor] << pending
            pending += 8
            cursor += 1
        code = accumulator & mask
        accumulator >>= bits
        pending -= bits
        value = code - (1 << bits) if code & sign_bit else code
        if value == -sign_bit:
            raise QuantizationError("reserved most-negative signed code")
        values.append(value)
    if accumulator:
        raise QuantizationError("nonzero packed padding bits")
    return tuple(values)


def _quantize(values: Sequence[float], bits: int) -> tuple[float, tuple[int, ...]]:
    qmax = (1 << (bits - 1)) - 1
    numeric = [float(value) for value in values]
    if any(not math.isfinite(value) for value in numeric):
        raise QuantizationError("quantization values must be finite")
    maximum = max((abs(value) for value in numeric), default=0.0)
    scale = _scale(maximum / qmax) if maximum else 0.0
    if scale == 0.0:
        return scale, tuple(0 for _ in numeric)
    codes = tuple(max(-qmax, min(qmax, int(round(value / scale)))) for value in numeric)
    return scale, codes


def encode_dictionary(atoms: Sequence[Sequence[float]], precision: str):
    """Return (raw, decoded_atoms, old_to_new_ID, header_fields)."""
    # Avoid truth-value coercion: NumPy arrays deliberately reject ambiguous
    # bool(array), and the global sample fitter passes an ndarray here.
    try:
        atom_count = len(atoms)
    except TypeError as exc:
        raise QuantizationError("global dictionary must be a sized sequence") from exc
    if atom_count == 0:
        raise QuantizationError("global dictionary is empty")
    if len(atoms[0]) == 0:
        raise QuantizationError("global dictionary atoms must not be empty")
    atom_dim = len(atoms[0])
    if any(len(atom) != atom_dim for atom in atoms):
        raise QuantizationError("atom dimensions differ")
    bits = bits_for(precision)
    if precision == "fp16":
        unique: dict[bytes, int] = {}
        stored = []
        remap = []
        payloads = []
        for atom in atoms:
            raw = _fp16_bytes(atom)
            decoded = _read_fp16(raw)
            index = unique.get(raw)
            if index is None:
                index = len(stored)
                unique[raw] = index
                stored.append(decoded)
                payloads.append(raw)
            remap.append(index)
        raw = b"".join(payloads)
        meta = {
            "dictionary_precision": precision,
            "dictionary_scale_bytes": 0,
            "dictionary_code_bytes": len(raw),
            "dictionary_raw_bytes": len(raw),
            "dictionary_original_atoms": len(atoms),
            "dictionary_deduplicated_atoms": len(atoms) - len(stored),
        }
        return raw, tuple(stored), tuple(remap), meta

    assert bits is not None
    unique: dict[bytes, int] = {}
    stored = []
    remap = []
    scale_values = []
    code_payloads = []
    for atom in atoms:
        scale, codes = _quantize(atom, bits)
        scale_raw = struct.pack("<e", scale)
        code_raw = pack_signed(codes, bits)
        key = scale_raw + code_raw
        index = unique.get(key)
        if index is None:
            index = len(stored)
            unique[key] = index
            scale_values.append(scale)
            code_payloads.append(code_raw)
            stored.append(tuple(code * scale for code in codes))
        remap.append(index)
    scale_raw = _fp16_bytes(scale_values)
    codes_raw = b"".join(code_payloads)
    raw = scale_raw + codes_raw
    meta = {
        "dictionary_precision": precision,
        "dictionary_scale_bytes": len(scale_raw),
        "dictionary_code_bytes": len(codes_raw),
        "dictionary_raw_bytes": len(raw),
        "dictionary_original_atoms": len(atoms),
        "dictionary_deduplicated_atoms": len(atoms) - len(stored),
    }
    return raw, tuple(stored), tuple(remap), meta


def decode_dictionary(raw: bytes, atom_count: int, atom_dim: int, meta: dict):
    precision = meta["dictionary_precision"]
    scale_bytes = int(meta["dictionary_scale_bytes"])
    code_bytes = int(meta["dictionary_code_bytes"])
    if scale_bytes + code_bytes != len(raw):
        raise QuantizationError("dictionary byte counts do not match")
    bits = bits_for(precision)
    if precision == "fp16":
        if scale_bytes or len(raw) != atom_count * atom_dim * 2:
            raise QuantizationError("invalid FP16 dictionary section")
        values = _read_fp16(raw)
        return tuple(tuple(values[i * atom_dim:(i + 1) * atom_dim]) for i in range(atom_count))
    assert bits is not None
    expected_scale = atom_count * 2
    per_atom_code_bytes = packed_size(atom_dim, bits)
    expected_codes = atom_count * per_atom_code_bytes
    if scale_bytes != expected_scale or code_bytes != expected_codes:
        raise QuantizationError("quantized dictionary dimensions do not match payload")
    scales = _read_fp16(raw[:scale_bytes])
    code_raw = raw[scale_bytes:]
    atoms = []
    for atom_id in range(atom_count):
        start = atom_id * per_atom_code_bytes
        codes = unpack_signed(code_raw[start:start + per_atom_code_bytes], atom_dim, bits)
        atoms.append(tuple(code * scales[atom_id] for code in codes))
    return tuple(atoms)


def encode_coefficients(coefficients: Sequence[float], terms: int, precision: str):
    """Return (scale bytes, packed value bytes, decoded coefficients)."""
    if type(terms) is not int or terms < 1 or len(coefficients) % terms:
        raise QuantizationError("coefficient count must be divisible by terms")
    bits = bits_for(precision)
    numeric = [float(value) for value in coefficients]
    if any(not math.isfinite(value) for value in numeric):
        raise QuantizationError("coefficient values must be finite")
    if precision == "fp16":
        raw = _fp16_bytes(numeric)
        return b"", raw, _read_fp16(raw)
    assert bits is not None
    scales = []
    per_group_codes = []
    decoded = [0.0] * len(numeric)
    for term in range(terms):
        indices = range(term, len(numeric), terms)
        values = [numeric[index] for index in indices]
        scale, codes = _quantize(values, bits)
        scales.append(scale)
        per_group_codes.append(codes)
        for index, code in zip(indices, codes):
            decoded[index] = code * scale
    # Store codes in original interleaved tile/term order.
    interleaved = []
    for tile in range(len(numeric) // terms):
        for term in range(terms):
            interleaved.append(per_group_codes[term][tile])
    return _fp16_bytes(scales), pack_signed(interleaved, bits), tuple(decoded)


def decode_coefficients(scale_raw: bytes, code_raw: bytes, count: int,
                        terms: int, precision: str):
    if count % terms:
        raise QuantizationError("coefficient count must be divisible by terms")
    bits = bits_for(precision)
    if precision == "fp16":
        if scale_raw or len(code_raw) != count * 2:
            raise QuantizationError("invalid FP16 coefficient section")
        return _read_fp16(code_raw)
    assert bits is not None
    scales = _read_fp16(scale_raw)
    if len(scales) != terms or any(not math.isfinite(v) or v < 0.0 for v in scales):
        raise QuantizationError("invalid coefficient scale table")
    codes = unpack_signed(code_raw, count, bits)
    return tuple(codes[index] * scales[index % terms] for index in range(count))
