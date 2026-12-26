"""Vector-valued shared coefficient codebook and packed tile IDs."""
from __future__ import annotations

import struct
import numpy as np

_MAGIC = b"NCVC"
_VERSION = 1
_HEADER = struct.Struct("<4sBBHHI")


class CoefficientVectorCodebookError(ValueError):
    """Invalid vector coefficient codebook or stream."""


def _nearest_labels(values: np.ndarray, centers: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    centers = np.asarray(centers, dtype=np.float64)
    result = np.empty(len(values), dtype=np.int32)
    center_norms = np.sum(centers * centers, axis=1)
    for start in range(0, len(values), 2048):
        block = values[start:start + 2048]
        block_norms = np.sum(block * block, axis=1)
        distances = block_norms[:, None] + center_norms[None, :] - 2.0 * (block @ centers.T)
        result[start:start + len(block)] = np.argmin(np.maximum(distances, 0.0), axis=1)
    return result


def fit_coefficient_vector_codebook(
    samples: np.ndarray,
    codebook_size: int,
    *,
    iterations: int = 16,
    seed: int = 20261226,
) -> np.ndarray:
    """Fit a deterministic Lloyd codebook to coefficient vectors."""
    values = np.asarray(samples, dtype=np.float64)
    if values.ndim != 2 or not len(values) or not values.shape[1]:
        raise CoefficientVectorCodebookError("training coefficients must be a non-empty matrix")
    if not np.isfinite(values).all():
        raise CoefficientVectorCodebookError("training coefficients must be finite")
    if type(codebook_size) is not int or codebook_size < 2 or codebook_size > 256:
        raise CoefficientVectorCodebookError("codebook_size must be in 2..256")
    if type(iterations) is not int or iterations < 1 or iterations > 100:
        raise CoefficientVectorCodebookError("iterations must be in 1..100")
    if codebook_size > len(values):
        raise CoefficientVectorCodebookError("codebook_size cannot exceed training vectors")

    rng = np.random.default_rng(seed)
    centers = [values[int(rng.integers(len(values)))].copy()]
    min_dist = np.sum((values - centers[0]) ** 2, axis=1)
    for _ in range(1, codebook_size):
        total = float(min_dist.sum())
        if total > 0.0 and np.isfinite(total):
            index = int(rng.choice(len(values), p=min_dist / total))
        else:
            index = int(rng.integers(len(values)))
        centers.append(values[index].copy())
        min_dist = np.minimum(min_dist, np.sum((values - centers[-1]) ** 2, axis=1))
    centers_array = np.asarray(centers, dtype=np.float64)

    for _ in range(iterations):
        labels = _nearest_labels(values, centers_array)
        counts = np.bincount(labels, minlength=len(centers_array))
        sums = np.zeros_like(centers_array)
        np.add.at(sums, labels, values)
        occupied = counts > 0
        updated = centers_array.copy()
        updated[occupied] = sums[occupied] / counts[occupied, None]
        if np.allclose(updated, centers_array, rtol=0.0, atol=1e-12):
            centers_array = updated
            break
        centers_array = updated

    # FP16 rows are the canonical decoder table; deduplicate after quantization.
    stored = np.unique(centers_array.astype("<f2"), axis=0)
    if not len(stored) or not np.isfinite(stored).all():
        raise CoefficientVectorCodebookError("FP16 vector codebook is empty or non-finite")
    return stored.astype(np.float32)


def _pack_ids(ids: np.ndarray, bits: int) -> bytes:
    values = np.asarray(ids, dtype=np.uint16).reshape(-1)
    if type(bits) is not int or bits < 1 or bits > 8:
        raise CoefficientVectorCodebookError("ID width must be in 1..8")
    if np.any(values >= (1 << bits)):
        raise CoefficientVectorCodebookError("vector codebook ID exceeds bit width")
    accumulator = 0
    pending = 0
    output = bytearray()
    for value in values:
        accumulator |= int(value) << pending
        pending += bits
        while pending >= 8:
            output.append(accumulator & 0xFF)
            accumulator >>= 8
            pending -= 8
    if pending:
        output.append(accumulator & 0xFF)
    return bytes(output)


def _unpack_ids(raw: bytes, count: int, bits: int) -> np.ndarray:
    if len(raw) != (count * bits + 7) // 8:
        raise CoefficientVectorCodebookError("packed vector-ID byte count mismatch")
    accumulator = 0
    pending = 0
    cursor = 0
    result = np.empty(count, dtype=np.uint16)
    mask = (1 << bits) - 1
    for index in range(count):
        while pending < bits:
            accumulator |= raw[cursor] << pending
            pending += 8
            cursor += 1
        result[index] = accumulator & mask
        accumulator >>= bits
        pending -= bits
    if accumulator:
        raise CoefficientVectorCodebookError("nonzero vector-ID padding")
    return result


def encode_coefficient_vectors(
    samples: np.ndarray,
    codebook: np.ndarray,
) -> tuple[bytes, np.ndarray, dict]:
    """Encode each coefficient row as one shared codebook ID."""
    values = np.asarray(samples, dtype=np.float64)
    centers = np.asarray(codebook, dtype=np.float64)
    if values.ndim != 2 or not len(values) or not values.shape[1]:
        raise CoefficientVectorCodebookError("coefficients must be a non-empty matrix")
    if centers.ndim != 2 or not len(centers) or centers.shape[1] != values.shape[1]:
        raise CoefficientVectorCodebookError("codebook dimensions do not match coefficients")
    if not np.isfinite(values).all() or not np.isfinite(centers).all():
        raise CoefficientVectorCodebookError("coefficients and codebook must be finite")
    table = np.unique(centers.astype("<f2"), axis=0)
    if not len(table) or len(table) > 256 or not np.isfinite(table).all():
        raise CoefficientVectorCodebookError("stored codebook must contain 1..256 finite vectors")
    decoded_table = table.astype(np.float32)
    ids = _nearest_labels(values, decoded_table.astype(np.float64)).astype(np.uint16)
    bits = max(1, (len(decoded_table) - 1).bit_length())
    id_stream = _pack_ids(ids, bits)
    header = _HEADER.pack(_MAGIC, _VERSION, bits, values.shape[1], len(decoded_table), len(values))
    table_raw = table.tobytes(order="C")
    payload = header + table_raw + id_stream
    decoded = decoded_table[ids].astype(np.float32)
    metadata = {
        "codebook_size": int(len(decoded_table)),
        "coefficient_dimensions": int(values.shape[1]),
        "coefficient_vector_count": int(len(values)),
        "id_bits": int(bits),
        "table_bytes": len(table_raw),
        "header_bytes": len(header),
        "codebook_bytes": len(header) + len(table_raw),
        "id_bytes": len(id_stream),
        "payload_bytes": len(payload),
    }
    return payload, decoded, metadata


def decode_coefficient_vectors(payload: bytes, expected_count: int | None = None) -> np.ndarray:
    """Decode the versioned vector-codebook stream."""
    if not isinstance(payload, bytes) or len(payload) < _HEADER.size:
        raise CoefficientVectorCodebookError("coefficient-vector payload is truncated")
    magic, version, bits, dimensions, codebook_size, count = _HEADER.unpack_from(payload)
    if magic != _MAGIC or version != _VERSION:
        raise CoefficientVectorCodebookError("unsupported coefficient-vector stream")
    if bits < 1 or bits > 8 or dimensions < 1 or codebook_size < 1 or codebook_size > 256:
        raise CoefficientVectorCodebookError("invalid coefficient-vector header")
    if bits != max(1, (codebook_size - 1).bit_length()):
        raise CoefficientVectorCodebookError("coefficient-vector ID width mismatch")
    if expected_count is not None and count != expected_count:
        raise CoefficientVectorCodebookError("coefficient-vector count mismatch")
    table_bytes = codebook_size * dimensions * 2
    id_bytes = (count * bits + 7) // 8
    if len(payload) != _HEADER.size + table_bytes + id_bytes:
        raise CoefficientVectorCodebookError("coefficient-vector payload length mismatch")
    table = np.frombuffer(payload, dtype="<f2", count=codebook_size * dimensions, offset=_HEADER.size)
    table = table.reshape(codebook_size, dimensions)
    if not np.isfinite(table).all():
        raise CoefficientVectorCodebookError("coefficient-vector table contains non-finite values")
    indices = _unpack_ids(payload[_HEADER.size + table_bytes:], count, bits)
    if np.any(indices >= codebook_size):
        raise CoefficientVectorCodebookError("coefficient-vector ID out of range")
    return table.astype(np.float32)[indices]
