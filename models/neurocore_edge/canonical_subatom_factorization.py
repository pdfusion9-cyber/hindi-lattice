#!/usr/bin/env python3
"""Shared global sub-atom basis factorization codec for NeuroCore weight tiles.

The dictionary is trained globally across sampled tensors. Each 32-value tile
references multiple shared sub-atoms, a shared coefficient-vector ID, and a
quantized residual. This is an experimental lossy codec, not a full-model codec.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import zipfile
import zlib
from pathlib import Path
from typing import Iterable

import numpy as np

from canonical_coefficient_vector_codebook import (
    decode_coefficient_vectors,
    encode_coefficient_vectors,
    fit_coefficient_vector_codebook,
)
from canonical_atom_quantization import pack_signed

_MAGIC = b"NCSB"
_VERSION = 1
_HEADER = struct.Struct("<4sBBHHHHIBBIIIII")
_SUPPORTED_RESIDUAL_BITS = (2, 3, 4, 6, 8)
_SAMPLE_SCHEMA = "neurocore.kimi.decoded_weight_sample_shard.v1"


class SubAtomCodecError(ValueError):
    """Invalid sub-atom dictionary, stream, or worker artifact."""


def _validate_tiles(tiles: np.ndarray, subatom_dim: int | None = None) -> np.ndarray:
    values = np.asarray(tiles, dtype=np.float32)
    if values.ndim != 2 or not len(values) or not values.shape[1]:
        raise SubAtomCodecError("tiles must be a non-empty rank-2 matrix")
    if not np.isfinite(values).all():
        raise SubAtomCodecError("tiles must contain only finite values")
    if subatom_dim is not None and (
        type(subatom_dim) is not int or subatom_dim < 1 or values.shape[1] % subatom_dim
    ):
        raise SubAtomCodecError("subatom_dim must divide the tile dimension")
    return values


def _fit_kmeans(samples: np.ndarray, codebook_size: int, iterations: int, seed: int) -> np.ndarray:
    values = np.asarray(samples, dtype=np.float32)
    if values.ndim != 2 or not len(values) or not values.shape[1]:
        raise SubAtomCodecError("sub-atom training vectors must be a non-empty matrix")
    if type(codebook_size) is not int or not 2 <= codebook_size <= min(256, len(values)):
        raise SubAtomCodecError("dictionary size must be between 2 and min(256, sample count)")
    if type(iterations) is not int or not 1 <= iterations <= 100:
        raise SubAtomCodecError("iterations must be in 1..100")

    rng = np.random.default_rng(seed)
    centers = np.empty((codebook_size, values.shape[1]), dtype=np.float32)
    first = int(rng.integers(len(values)))
    centers[0] = values[first]
    min_dist = np.sum((values - centers[0]) ** 2, axis=1, dtype=np.float64)
    for index in range(1, codebook_size):
        total = float(min_dist.sum())
        if total > 1e-20 and math.isfinite(total):
            chosen = int(rng.choice(len(values), p=min_dist / total))
        else:
            chosen = int(rng.integers(len(values)))
        centers[index] = values[chosen]
        distance = np.sum((values - centers[index]) ** 2, axis=1, dtype=np.float64)
        min_dist = np.minimum(min_dist, distance)

    for _ in range(iterations):
        sums = np.zeros_like(centers, dtype=np.float64)
        counts = np.zeros(codebook_size, dtype=np.int64)
        center_norms = np.sum(centers.astype(np.float64) ** 2, axis=1)
        for start in range(0, len(values), 8192):
            block = values[start:start + 8192]
            block_norms = np.sum(block.astype(np.float64) ** 2, axis=1)
            distances = block_norms[:, None] + center_norms[None, :] - (
                2.0 * block.astype(np.float64) @ centers.astype(np.float64).T
            )
            labels = np.argmin(np.maximum(distances, 0.0), axis=1)
            counts += np.bincount(labels, minlength=codebook_size)
            np.add.at(sums, labels, block)
        occupied = counts > 0
        centers[occupied] = (sums[occupied] / counts[occupied, None]).astype(np.float32)

    # FP16 is the physical canonical basis representation. Deduplicate after
    # quantization, then sort lexicographically for deterministic IDs/indexes.
    stored = np.unique(centers.astype("<f2"), axis=0)
    if not len(stored) or not np.isfinite(stored).all():
        raise SubAtomCodecError("quantized sub-atom dictionary is empty or non-finite")
    return stored.astype(np.float32)


def fit_subatom_dictionary(
    training_tiles: np.ndarray,
    subatom_dim: int = 8,
    dictionary_size: int = 64,
    *,
    iterations: int = 8,
    seed: int = 20261226,
) -> np.ndarray:
    """Fit one shared dictionary over every subvector position in every tile."""
    values = _validate_tiles(training_tiles, subatom_dim)
    subvectors = values.reshape(-1, subatom_dim)
    return _fit_kmeans(subvectors, dictionary_size, iterations, seed)


def _assign_subatoms(tiles: np.ndarray, dictionary: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    values = _validate_tiles(tiles)
    centers = np.asarray(dictionary, dtype=np.float32)
    if centers.ndim != 2 or not len(centers) or centers.shape[1] == 0:
        raise SubAtomCodecError("dictionary must be a non-empty rank-2 matrix")
    if len(centers) > 256 or not np.isfinite(centers).all():
        raise SubAtomCodecError("dictionary must contain 1..256 finite vectors")
    subdim = centers.shape[1]
    if values.shape[1] % subdim:
        raise SubAtomCodecError("dictionary dimension must divide the tile dimension")
    segments = values.shape[1] // subdim
    norm2 = np.sum(centers.astype(np.float64) ** 2, axis=1).astype(np.float32)
    if np.any(norm2 <= 1e-20):
        raise SubAtomCodecError("dictionary contains a zero or near-zero sub-atom")

    ids = np.empty((len(values), segments), dtype=np.uint16)
    coefficients = np.empty((len(values), segments), dtype=np.float32)
    base = np.empty_like(values)
    for start in range(0, len(values), 4096):
        block = values[start:start + 4096]
        subvectors = block.reshape(-1, subdim)
        projections = subvectors @ centers.T
        selected = np.argmax(np.abs(projections) / np.sqrt(norm2)[None, :], axis=1)
        coeff = projections[np.arange(len(subvectors)), selected] / norm2[selected]
        reconstructed = coeff[:, None] * centers[selected]
        end = start + len(block)
        ids[start:end] = selected.reshape(-1, segments)
        coefficients[start:end] = coeff.reshape(-1, segments)
        base[start:end] = reconstructed.reshape(-1, values.shape[1])
    return ids, coefficients, base


def fit_subatom_model(
    training_tiles: np.ndarray,
    subatom_dim: int = 8,
    dictionary_size: int = 64,
    coefficient_codebook_size: int = 64,
    *,
    iterations: int = 8,
    seed: int = 20261226,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Fit shared sub-atoms and a shared vector codebook for tile coefficients."""
    values = _validate_tiles(training_tiles, subatom_dim)
    dictionary = fit_subatom_dictionary(
        values, subatom_dim, dictionary_size, iterations=iterations, seed=seed
    )
    _, coefficients, _ = _assign_subatoms(values, dictionary)
    coefficient_codebook = fit_coefficient_vector_codebook(
        coefficients,
        coefficient_codebook_size,
        iterations=min(16, max(4, iterations * 2)),
        seed=seed + 1,
    )
    model_meta = {
        "schema": "neurocore.subatom_factorization_model.v1",
        "tile_dimension": int(values.shape[1]),
        "subatom_dimension": int(subatom_dim),
        "subatoms_per_tile": int(values.shape[1] // subatom_dim),
        "dictionary_size": int(len(dictionary)),
        "coefficient_codebook_size": int(len(coefficient_codebook)),
        "dictionary_precision": "fp16",
        "coefficient_codebook_precision": "fp16",
        "training_tile_count": int(len(values)),
        "seed": int(seed),
    }
    return dictionary, coefficient_codebook, model_meta


def _pack_unsigned(values: np.ndarray, bits: int) -> bytes:
    codes = np.asarray(values, dtype=np.uint16).reshape(-1)
    if type(bits) is not int or not 1 <= bits <= 8:
        raise SubAtomCodecError("unsigned ID width must be in 1..8")
    if len(codes) and int(codes.max()) >= (1 << bits):
        raise SubAtomCodecError("sub-atom ID exceeds declared bit width")
    bit_positions = np.arange(len(codes), dtype=np.uint64) * bits
    byte_positions = (bit_positions // 8).astype(np.int64)
    shifts = (bit_positions % 8).astype(np.uint8)
    output = np.zeros((len(codes) * bits + 7) // 8, dtype=np.uint8)
    low = ((codes.astype(np.uint64) << shifts) & 0xFF).astype(np.uint8)
    np.bitwise_or.at(output, byte_positions, low)
    high_mask = shifts.astype(np.int16) + bits > 8
    if np.any(high_mask):
        np.bitwise_or.at(
            output,
            byte_positions[high_mask] + 1,
            (codes[high_mask].astype(np.uint64) >> (8 - shifts[high_mask])).astype(np.uint8),
        )
    return output.tobytes()


def _unpack_unsigned(raw: bytes, count: int, bits: int) -> np.ndarray:
    expected = (count * bits + 7) // 8
    if not isinstance(raw, bytes) or len(raw) != expected:
        raise SubAtomCodecError("sub-atom ID payload length mismatch")
    data = np.frombuffer(raw, dtype=np.uint8)
    positions = np.arange(count, dtype=np.uint64) * bits
    byte_pos = (positions // 8).astype(np.int64)
    shifts = (positions % 8).astype(np.uint8)
    values = data[byte_pos].astype(np.uint16) >> shifts
    cross = shifts.astype(np.int16) + bits > 8
    if np.any(cross):
        values[cross] |= (
            data[byte_pos[cross] + 1].astype(np.uint16) << (8 - shifts[cross])
        )
    result = values & ((1 << bits) - 1)
    used_bits = count * bits
    if used_bits % 8 and len(data):
        unused_mask = (0xFF << (used_bits % 8)) & 0xFF
        if int(data[-1]) & unused_mask:
            raise SubAtomCodecError("nonzero sub-atom ID padding")
    return result.astype(np.uint16)


def _pack_residuals(values: np.ndarray, bits: int) -> bytes:
    numeric = np.asarray(values, dtype=np.int16).reshape(-1)
    return pack_signed([int(value) for value in numeric], bits)


def _unpack_residuals(raw: bytes, count: int, bits: int) -> np.ndarray:
    # Reuse the project's strict signed integer decoder.
    from canonical_atom_quantization import unpack_signed
    return np.asarray(unpack_signed(raw, count, bits), dtype=np.int16)


def canonical_subatom_ids(dictionary: np.ndarray) -> list[str]:
    """Return stable global content IDs for every unique FP16 sub-atom."""
    centers = np.asarray(dictionary, dtype="<f2")
    if centers.ndim != 2 or not len(centers):
        raise SubAtomCodecError("dictionary must be a non-empty matrix")
    ids = []
    seen = set()
    for row in centers:
        raw = row.tobytes(order="C")
        digest = hashlib.sha256(b"NEUROCORE-SUBATOM-V1\x00" + struct.pack("<H", centers.shape[1]) + raw).hexdigest()
        canonical_id = f"NC1:subatom:{digest}"
        if canonical_id in seen:
            raise SubAtomCodecError("dictionary contains duplicate canonical sub-atom content")
        seen.add(canonical_id)
        ids.append(canonical_id)
    return ids


def encode_subatom_tiles(
    tiles: np.ndarray,
    dictionary: np.ndarray,
    coefficient_codebook: np.ndarray,
    residual_bits: int = 4,
    residual_scale_group_size: int | None = None,
    residual_scale_percentile: float = 100.0,
) -> tuple[bytes, dict]:
    """Encode tiles with shared sub-atom IDs, coefficient-vector IDs and residuals."""
    values = _validate_tiles(tiles)
    centers = np.asarray(dictionary, dtype="<f2").astype(np.float32)
    coefficient_table = np.asarray(coefficient_codebook, dtype="<f2").astype(np.float32)
    if residual_bits not in _SUPPORTED_RESIDUAL_BITS:
        raise SubAtomCodecError("residual_bits must be one of 2, 3, 4, 6, or 8")
    if (
        type(residual_scale_percentile) not in (int, float)
        or not math.isfinite(float(residual_scale_percentile))
        or not 0.0 < float(residual_scale_percentile) <= 100.0
    ):
        raise SubAtomCodecError("residual_scale_percentile must be in (0, 100]")
    residual_scale_percentile = float(residual_scale_percentile)
    if centers.ndim != 2 or not len(centers) or len(centers) > 256:
        raise SubAtomCodecError("sub-atom dictionary must contain 1..256 vectors")
    if coefficient_table.ndim != 2 or not len(coefficient_table):
        raise SubAtomCodecError("coefficient codebook must be a non-empty matrix")

    ids, raw_coefficients, _ = _assign_subatoms(values, centers)
    coefficient_payload, decoded_coefficients, coefficient_meta = encode_coefficient_vectors(
        raw_coefficients, coefficient_table
    )
    # Rebuild the base using decoder-returned FP16 coefficient vectors.
    segments = ids.shape[1]
    base = np.zeros_like(values)
    for segment in range(segments):
        base[:, segment * centers.shape[1]:(segment + 1) * centers.shape[1]] = (
            decoded_coefficients[:, segment, None] * centers[ids[:, segment]]
        )
    residual = values - base

    tile_dim = int(values.shape[1])
    tile_count = int(len(values))
    scale_group_size = tile_dim if residual_scale_group_size is None else residual_scale_group_size
    if type(scale_group_size) is not int or scale_group_size < 1 or tile_dim % scale_group_size:
        raise SubAtomCodecError("residual scale group size must be a positive divisor of tile dimension")
    scale_group_count = tile_dim // scale_group_size

    qmax = (1 << (residual_bits - 1)) - 1
    residual_groups = residual.reshape(tile_count, scale_group_count, scale_group_size)
    scale32 = np.percentile(
        np.abs(residual_groups), residual_scale_percentile, axis=2
    ) / qmax
    scales = scale32.astype("<f2")
    underflow = (scale32 > 0.0) & (scales == 0.0)
    if np.any(underflow):
        scales[underflow] = np.nextafter(np.float16(0), np.float16(1), dtype=np.float16)
    scale_decoded = scales.astype(np.float32)
    codes_groups = np.zeros_like(residual_groups, dtype=np.int16)
    for group_index in range(scale_group_count):
        nonzero = scale_decoded[:, group_index] > 0.0
        if np.any(nonzero):
            codes_groups[nonzero, group_index, :] = np.rint(
                residual_groups[nonzero, group_index, :]
                / scale_decoded[nonzero, group_index, None]
            ).clip(-qmax, qmax).astype(np.int16)
    codes = codes_groups.reshape(tile_count, tile_dim)
    residual_payload = _pack_residuals(codes, residual_bits)
    scale_payload = scales.tobytes(order="C")

    id_bits = max(1, (len(centers) - 1).bit_length())
    id_payload = _pack_unsigned(ids, id_bits)
    dictionary_payload = centers.astype("<f2").tobytes(order="C")
    subdim = int(centers.shape[1])
    dictionary_count = int(len(centers))
    dictionary_bytes = len(dictionary_payload)
    id_bytes = len(id_payload)
    coefficient_bytes = len(coefficient_payload)
    scale_bytes = len(scale_payload)
    residual_bytes = len(residual_payload)
    stream_version = 1 if scale_group_count == 1 else 2
    scale_groups_field = 0 if scale_group_count == 1 else scale_group_count
    header = _HEADER.pack(
        _MAGIC, stream_version, residual_bits, tile_dim, subdim, dictionary_count,
        segments, tile_count, id_bits, scale_groups_field, dictionary_bytes, id_bytes,
        coefficient_bytes, scale_bytes, residual_bytes,
    )
    stream = header + dictionary_payload + id_payload + coefficient_payload + scale_payload + residual_payload

    restored = decode_subatom_tiles(stream)
    error = values.astype(np.float64) - restored.astype(np.float64)
    error_energy = float(np.sum(error * error))
    signal_energy = float(np.sum(values.astype(np.float64) ** 2))
    relative_rmse = math.sqrt(error_energy / max(signal_energy, 1e-30))
    metadata = {
        "schema": "neurocore.subatom_factorized_stream.v2" if scale_group_count > 1 else "neurocore.subatom_factorized_stream.v1",
        "tile_count": tile_count,
        "tile_dimension": tile_dim,
        "subatom_dimension": subdim,
        "subatoms_per_tile": segments,
        "dictionary_count": dictionary_count,
        "coefficient_codebook_size": int(len(coefficient_table)),
        "subatom_id_bits": id_bits,
        "residual_bits": residual_bits,
        "residual_scale_group_size": scale_group_size,
        "residual_scale_groups_per_tile": scale_group_count,
        "residual_scale_percentile": residual_scale_percentile,
        "dictionary_bytes": dictionary_bytes,
        "subatom_id_bytes": id_bytes,
        "coefficient_vector_payload_bytes": coefficient_bytes,
        "residual_scale_bytes": scale_bytes,
        "residual_value_bytes": residual_bytes,
        "header_bytes": len(header),
        "total_payload_bytes": len(stream),
        "zlib_payload_bytes": len(zlib.compress(stream, level=9)),
        "input_fp32_bytes": int(values.nbytes),
        "squared_error_sum": error_energy,
        "signal_energy_sum": signal_energy,
        "relative_rmse": relative_rmse,
        "canonical_subatom_ids": canonical_subatom_ids(centers),
        "coefficient_vector_meta": coefficient_meta,
    }
    return stream, metadata


def decode_subatom_tiles(stream: bytes) -> np.ndarray:
    """Decode a sub-atom stream using only its embedded global dictionaries."""
    if not isinstance(stream, bytes) or len(stream) < _HEADER.size:
        raise SubAtomCodecError("sub-atom stream is truncated")
    (
        magic, version, residual_bits, tile_dim, subdim, dictionary_count,
        segments, tile_count, id_bits, reserved, dictionary_bytes, id_bytes,
        coefficient_bytes, scale_bytes, residual_bytes,
    ) = _HEADER.unpack_from(stream)
    if magic != _MAGIC or version not in (1, 2):
        raise SubAtomCodecError("unsupported sub-atom stream header")
    if version == 1:
        if reserved != 0:
            raise SubAtomCodecError("legacy stream must have a zero reserved field")
        scale_group_count = 1
    else:
        if reserved < 2 or tile_dim < 1 or tile_dim % reserved:
            raise SubAtomCodecError("invalid group-wise residual scale count")
        scale_group_count = reserved
    if residual_bits not in _SUPPORTED_RESIDUAL_BITS or tile_dim < 1 or subdim < 1:
        raise SubAtomCodecError("invalid sub-atom stream dimensions or residual width")
    if tile_dim % subdim or segments != tile_dim // subdim:
        raise SubAtomCodecError("sub-atom segment count does not match tile shape")
    if not 1 <= dictionary_count <= 256 or not 1 <= tile_count:
        raise SubAtomCodecError("invalid dictionary or tile count")
    if id_bits != max(1, (dictionary_count - 1).bit_length()):
        raise SubAtomCodecError("sub-atom ID bit width mismatch")
    if dictionary_bytes != dictionary_count * subdim * 2:
        raise SubAtomCodecError("dictionary byte count mismatch")
    if id_bytes != (tile_count * segments * id_bits + 7) // 8:
        raise SubAtomCodecError("sub-atom ID byte count mismatch")
    if scale_bytes != tile_count * scale_group_count * 2:
        raise SubAtomCodecError("residual scale byte count mismatch")
    if residual_bytes != (tile_count * tile_dim * residual_bits + 7) // 8:
        raise SubAtomCodecError("residual value byte count mismatch")
    expected_size = _HEADER.size + dictionary_bytes + id_bytes + coefficient_bytes + scale_bytes + residual_bytes
    if len(stream) != expected_size:
        raise SubAtomCodecError("sub-atom stream length does not match its header")

    cursor = _HEADER.size
    dictionary_raw = stream[cursor:cursor + dictionary_bytes]
    cursor += dictionary_bytes
    dictionary = np.frombuffer(dictionary_raw, dtype="<f2").astype(np.float32).reshape(dictionary_count, subdim)
    if not np.isfinite(dictionary).all():
        raise SubAtomCodecError("dictionary contains non-finite values")
    id_raw = stream[cursor:cursor + id_bytes]
    cursor += id_bytes
    ids = _unpack_unsigned(id_raw, tile_count * segments, id_bits).reshape(tile_count, segments)
    if np.any(ids >= dictionary_count):
        raise SubAtomCodecError("sub-atom ID references an absent dictionary entry")
    coefficient_raw = stream[cursor:cursor + coefficient_bytes]
    cursor += coefficient_bytes
    try:
        coefficients = decode_coefficient_vectors(coefficient_raw, expected_count=tile_count)
    except ValueError as exc:
        raise SubAtomCodecError("coefficient-vector stream is invalid") from exc
    if coefficients.shape != (tile_count, segments):
        raise SubAtomCodecError("coefficient-vector dimensions do not match tile shape")
    scale_raw = stream[cursor:cursor + scale_bytes]
    cursor += scale_bytes
    scales = np.frombuffer(scale_raw, dtype="<f2").astype(np.float32).reshape(tile_count, scale_group_count)
    if not np.isfinite(scales).all() or np.any(scales < 0):
        raise SubAtomCodecError("residual scales must be finite and non-negative")
    residual_raw = stream[cursor:cursor + residual_bytes]
    codes = _unpack_residuals(residual_raw, tile_count * tile_dim, residual_bits).reshape(tile_count, tile_dim)
    qmax = (1 << (residual_bits - 1)) - 1
    if np.any(codes < -qmax) or np.any(codes > qmax):
        raise SubAtomCodecError("residual code outside symmetric signed range")

    output = np.empty((tile_count, tile_dim), dtype=np.float32)
    for segment in range(segments):
        output[:, segment * subdim:(segment + 1) * subdim] = (
            coefficients[:, segment, None] * dictionary[ids[:, segment]]
        )
    scale_group_size = tile_dim // scale_group_count
    residual_values = codes.astype(np.float32).reshape(tile_count, scale_group_count, scale_group_size)
    residual_values *= scales[:, :, None]
    output += residual_values.reshape(tile_count, tile_dim)
    if not np.isfinite(output).all():
        raise SubAtomCodecError("decoded tile matrix contains non-finite values")
    return output


def _codebook_digest(dictionary: np.ndarray, coefficient_codebook: np.ndarray) -> str:
    """Fingerprint the exact FP16 decoder tables shared by all workers."""
    digest = hashlib.sha256()
    digest.update(b"NEUROCORE-GLOBAL-SUBATOM-CODEBOOK-V1\\x00")
    digest.update(np.asarray(dictionary, dtype="<f2").tobytes(order="C"))
    digest.update(np.asarray(coefficient_codebook, dtype="<f2").tobytes(order="C"))
    return digest.hexdigest()


def save_model(path: Path, dictionary: np.ndarray, coefficient_codebook: np.ndarray, metadata: dict) -> None:
    expected_digest = _codebook_digest(dictionary, coefficient_codebook)
    if metadata.get("global_codebook_sha256") != expected_digest:
        raise SubAtomCodecError("model metadata does not match the global codebook payload")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        dictionary=np.asarray(dictionary, dtype="<f2"),
        coefficient_codebook=np.asarray(coefficient_codebook, dtype="<f2"),
        metadata_json=np.asarray(json.dumps(metadata, sort_keys=True)),
    )


def load_model(path: Path) -> tuple[np.ndarray, np.ndarray, dict]:
    try:
        with np.load(Path(path), allow_pickle=False) as archive:
            dictionary = archive["dictionary"].astype(np.float32)
            coefficient_codebook = archive["coefficient_codebook"].astype(np.float32)
            metadata = json.loads(str(archive["metadata_json"].item()))
    except (OSError, KeyError, ValueError, json.JSONDecodeError) as exc:
        raise SubAtomCodecError("invalid sub-atom model artifact") from exc
    if metadata.get("schema") != "neurocore.subatom_factorization_model.v1":
        raise SubAtomCodecError("unsupported sub-atom model artifact")
    canonical_subatom_ids(dictionary)
    if coefficient_codebook.ndim != 2 or coefficient_codebook.shape[1] != metadata["subatoms_per_tile"]:
        raise SubAtomCodecError("coefficient codebook does not match sub-atom model")
    if dictionary.ndim != 2 or dictionary.shape[1] != metadata["subatom_dimension"]:
        raise SubAtomCodecError("sub-atom dictionary dimensions do not match metadata")
    if dictionary.shape[0] != metadata["dictionary_size"]:
        raise SubAtomCodecError("sub-atom dictionary size does not match metadata")
    if coefficient_codebook.shape[0] != metadata["coefficient_codebook_size"]:
        raise SubAtomCodecError("coefficient codebook size does not match metadata")
    if metadata.get("global_codebook_sha256") != _codebook_digest(dictionary, coefficient_codebook):
        raise SubAtomCodecError("global codebook SHA-256 mismatch")
    return dictionary, coefficient_codebook, metadata


def _read_sample_archive(path: Path) -> tuple[dict, np.ndarray]:
    try:
        with zipfile.ZipFile(path, "r") as archive:
            manifest = json.loads(archive.read("manifest.json").decode("utf-8"))
            raw = archive.read("decoded_samples.f32")
    except (OSError, KeyError, zipfile.BadZipFile, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SubAtomCodecError(f"invalid sample archive: {path}") from exc
    if manifest.get("schema") != _SAMPLE_SCHEMA or manifest.get("status") != "REAL_MXFP4_WEIGHT_SAMPLES_DECODED":
        raise SubAtomCodecError("unsupported sample archive schema")
    if len(raw) != int(manifest.get("decoded_fp32_bytes", -1)) or len(raw) % (32 * 4):
        raise SubAtomCodecError("sample FP32 byte length does not reconcile to 32-value tiles")
    if int(manifest.get("task_count", -1)) != len(manifest.get("records", [])):
        raise SubAtomCodecError("sample manifest task count does not match its records")
    cursor = 0
    for record in manifest["records"]:
        offset = int(record.get("decoded_offset", -1))
        size = int(record.get("decoded_bytes", -1))
        if offset != cursor or size <= 0 or size % (32 * 4):
            raise SubAtomCodecError("sample manifest decoded ranges are not contiguous 32-value tiles")
        segment = raw[offset:offset + size]
        if len(segment) != size or hashlib.sha256(segment).hexdigest() != record.get("decoded_sha256"):
            raise SubAtomCodecError("sample record decoded bytes failed SHA-256 validation")
        cursor += size
    if cursor != len(raw):
        raise SubAtomCodecError("sample manifest records do not cover decoded payload")
    tiles = np.frombuffer(raw, dtype="<f4").reshape(-1, 32).copy()
    if not np.isfinite(tiles).all():
        raise SubAtomCodecError("sample tiles contain non-finite values")
    return manifest, tiles


def _load_sample_directory(path: Path) -> tuple[list[dict], np.ndarray]:
    paths = sorted(Path(path).rglob("*.zip"))
    if not paths:
        raise SubAtomCodecError("no decoded sample ZIPs found")
    manifests = []
    matrices = []
    for sample_path in paths:
        manifest, values = _read_sample_archive(sample_path)
        manifests.append(manifest)
        matrices.append(values)
    identities = {(m.get("model_id"), m.get("revision"), m.get("plan_sha256"), m.get("worker_count")) for m in manifests}
    if len(identities) != 1:
        raise SubAtomCodecError("sample shards do not belong to the same checkpoint and plan")
    worker_count = int(manifests[0]["worker_count"])
    worker_ids = [int(m["worker_id"]) for m in manifests]
    if worker_count != len(manifests) or sorted(worker_ids) != list(range(worker_count)):
        raise SubAtomCodecError("global fit requires every unique sample worker shard")
    return manifests, np.concatenate(matrices, axis=0)


def fit_command(args) -> dict:
    manifests, tiles = _load_sample_directory(args.samples_dir)
    cap = min(len(tiles), args.training_tiles)
    rng = np.random.default_rng(args.seed)
    selected = np.sort(rng.choice(len(tiles), size=cap, replace=False))
    training = tiles[selected]
    dictionary, coefficient_codebook, metadata = fit_subatom_model(
        training,
        args.subatom_dim,
        args.dictionary_size,
        args.coefficient_codebook_size,
        iterations=args.iterations,
        seed=args.seed,
    )
    metadata.update({
        "model_id": manifests[0]["model_id"],
        "revision": manifests[0]["revision"],
        "plan_sha256": manifests[0]["plan_sha256"],
        "sample_shards_used": len(manifests),
        "available_sample_tiles": len(tiles),
        "training_seed": args.seed,
    })
    metadata["global_codebook_sha256"] = _codebook_digest(dictionary, coefficient_codebook)
    save_model(args.output, dictionary, coefficient_codebook, metadata)
    return {
        "status": "GLOBAL_SUBATOM_CODEBOOK_FITTED",
        "model": str(args.output),
        "training_tiles": cap,
        "sample_shards": len(manifests),
        "dictionary_size": len(dictionary),
        "coefficient_codebook_size": len(coefficient_codebook),
        "canonical_subatom_id_count": len(canonical_subatom_ids(dictionary)),
        "model_metadata": metadata,
        "model_file_bytes": Path(args.output).stat().st_size,
    }


def encode_command(args) -> dict:
    manifest, tiles = _read_sample_archive(args.input_zip)
    dictionary, coefficient_codebook, metadata = load_model(args.model)
    for key in ("model_id", "revision", "plan_sha256"):
        if metadata.get(key) != manifest.get(key):
            raise SubAtomCodecError(f"sub-atom model {key} does not match sample shard")
    stream, metrics = encode_subatom_tiles(
        tiles, dictionary, coefficient_codebook, args.residual_bits,
        residual_scale_group_size=getattr(args, "residual_scale_group_size", None),
    )
    compressed = zlib.compress(stream, level=9)
    report = {
        "schema": "neurocore.subatom_factorized_worker.v1",
        "status": "SUBATOM_SAMPLE_ENCODED",
        "worker_id": int(manifest["worker_id"]),
        "worker_count": int(manifest["worker_count"]),
        "model_id": manifest["model_id"],
        "revision": manifest["revision"],
        "plan_sha256": manifest["plan_sha256"],
        "global_codebook_sha256": metadata["global_codebook_sha256"],
        "sample_task_count": int(manifest["task_count"]),
        "source_mxfp4_bytes": int(manifest["source_bytes_fetched"]),
        "decoded_fp32_bytes": int(manifest["decoded_fp32_bytes"]),
        "raw_stream_bytes": len(stream),
        "compressed_stream_bytes": len(compressed),
        "relative_rmse": metrics["relative_rmse"],
        "squared_error_sum": metrics["squared_error_sum"],
        "signal_energy_sum": metrics["signal_energy_sum"],
        "metrics": metrics,
        "model_metadata": metadata,
        "scope": "sampled routed-expert W1/W2/W3 MXFP4 tiles only; lossy factorization experiment",
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        archive.writestr("subatom-stream.ncsb.zlib", compressed)
        archive.writestr("report.json", json.dumps(report, sort_keys=True, indent=2) + "\n")
    report["artifact_bytes"] = output.stat().st_size
    return report


def merge_command(args) -> dict:
    paths = sorted(Path(args.shards_dir).rglob("subatom-worker-*.zip"))
    if len(paths) != args.expected_workers:
        raise SubAtomCodecError(
            f"expected {args.expected_workers} sub-atom worker archives, found {len(paths)}"
        )
    reports = []
    identities = set()
    for path in paths:
        try:
            with zipfile.ZipFile(path, "r") as archive:
                report = json.loads(archive.read("report.json").decode("utf-8"))
                payload = zlib.decompress(archive.read("subatom-stream.ncsb.zlib"))
        except (OSError, KeyError, zipfile.BadZipFile, zlib.error, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise SubAtomCodecError(f"invalid sub-atom worker output: {path}") from exc
        if report.get("schema") != "neurocore.subatom_factorized_worker.v1":
            raise SubAtomCodecError("unsupported sub-atom worker report")
        if report.get("status") != "SUBATOM_SAMPLE_ENCODED":
            raise SubAtomCodecError("sub-atom worker did not complete encoding")
        if len(payload) != int(report["raw_stream_bytes"]):
            raise SubAtomCodecError("worker encoded stream size does not match report")
        decoded = decode_subatom_tiles(payload)
        if decoded.shape[0] != int(report["metrics"]["tile_count"]):
            raise SubAtomCodecError("worker stream tile count does not match its report")
        if decoded.shape[1] != int(report["metrics"]["tile_dimension"]):
            raise SubAtomCodecError("worker stream tile dimension does not match its report")
        identities.add((
            report["model_id"], report["revision"], report["plan_sha256"],
            report.get("global_codebook_sha256"),
        ))
        reports.append(report)
    worker_ids = [int(report["worker_id"]) for report in reports]
    if sorted(worker_ids) != list(range(args.expected_workers)) or len(set(worker_ids)) != args.expected_workers:
        raise SubAtomCodecError("sub-atom worker IDs are missing or duplicated")
    if len(identities) != 1:
        raise SubAtomCodecError("sub-atom workers used different models or global codebooks")

    total_source = sum(int(r["source_mxfp4_bytes"]) for r in reports)
    total_fp32 = sum(int(r["decoded_fp32_bytes"]) for r in reports)
    total_raw = sum(int(r["raw_stream_bytes"]) for r in reports)
    total_compressed = sum(int(r["compressed_stream_bytes"]) for r in reports)
    error_energy = sum(float(r["squared_error_sum"]) for r in reports)
    signal_energy = sum(float(r["signal_energy_sum"]) for r in reports)
    relative_rmse = math.sqrt(error_energy / max(signal_energy, 1e-30))
    model_id, revision, plan_sha, codebook_digest = next(iter(identities))
    if not codebook_digest or any(r.get("global_codebook_sha256") != codebook_digest for r in reports):
        raise SubAtomCodecError("workers did not use one identical global sub-atom codebook")
    report = {
        "schema": "neurocore.subatom_factorized_global_report.v1",
        "status": "VALID_GLOBAL_SUBATOM_FACTORING_REPORT",
        "model_id": model_id,
        "revision": revision,
        "plan_sha256": plan_sha,
        "global_codebook_sha256": codebook_digest,
        "worker_count": len(reports),
        "worker_ids": sorted(worker_ids),
        "sample_task_count": sum(int(r["sample_task_count"]) for r in reports),
        "source_mxfp4_bytes": total_source,
        "decoded_fp32_bytes": total_fp32,
        "raw_factorized_stream_bytes": total_raw,
        "zlib_factorized_stream_bytes": total_compressed,
        "relative_rmse": relative_rmse,
        "compression_ratio_vs_source_mxfp4": total_source / max(1, total_compressed),
        "compression_ratio_vs_decoded_fp32": total_fp32 / max(1, total_compressed),
        "full_model_archive_built": False,
        "full_model_weight_compression_proven": False,
        "ten_thousand_x_goal_proven": False,
        "worker_reports": sorted(reports, key=lambda item: int(item["worker_id"])),
        "scope": "20-way stratified routed-expert W1/W2/W3 sample only; global sub-atom basis and coefficient-vector codebooks; lossy residual quantization",
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("fit", help="fit one global sub-atom model from all worker samples")
    fit.add_argument("--samples-dir", type=Path, required=True)
    fit.add_argument("--output", type=Path, required=True)
    fit.add_argument("--training-tiles", type=int, default=100_000)
    fit.add_argument("--subatom-dim", type=int, default=8)
    fit.add_argument("--dictionary-size", type=int, default=64)
    fit.add_argument("--coefficient-codebook-size", type=int, default=64)
    fit.add_argument("--iterations", type=int, default=8)
    fit.add_argument("--seed", type=int, default=20261226)

    encode = commands.add_parser("encode", help="encode one worker sample shard with global sub-atoms")
    encode.add_argument("--input-zip", type=Path, required=True)
    encode.add_argument("--model", type=Path, required=True)
    encode.add_argument("--output", type=Path, required=True)
    encode.add_argument("--residual-bits", type=int, choices=_SUPPORTED_RESIDUAL_BITS, default=4)
    encode.add_argument("--residual-scale-group-size", type=int, default=None)

    merge = commands.add_parser("merge", help="merge worker metrics and audit coverage")
    merge.add_argument("--shards-dir", type=Path, required=True)
    merge.add_argument("--output", type=Path, required=True)
    merge.add_argument("--expected-workers", type=int, default=20)

    args = parser.parse_args()
    if args.command == "fit":
        result = fit_command(args)
    elif args.command == "encode":
        result = encode_command(args)
    else:
        result = merge_command(args)
    print(json.dumps(result, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
