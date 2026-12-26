#!/usr/bin/env python3
"""Stratified hold-out benchmark for the selected Kimi decoded expert atlas.

Requires NumPy. Reads only the supplied artifact ZIP; never writes or modifies
model weights. Reports lossy shared-vector-atom results and an exact scalar
symbol entropy/Huffman lower-bound estimate separately.
"""
from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import math
import zlib
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np


def huffman_average_bits(counts: Counter[int]) -> tuple[float, int]:
    heap = []
    serial = 0
    for symbol, count in sorted(counts.items()):
        heapq.heappush(heap, (int(count), serial, ("leaf", symbol)))
        serial += 1
    if not heap:
        raise ValueError("empty symbol inventory")
    if len(heap) == 1:
        total = next(iter(counts.values()))
        return 1.0, (total + 7) // 8
    lengths = {}
    while len(heap) > 1:
        left_count, _, left = heapq.heappop(heap)
        right_count, _, right = heapq.heappop(heap)
        node = ("node", left, right)
        heapq.heappush(heap, (left_count + right_count, serial, node))
        serial += 1
    root = heap[0][2]
    stack = [(root, 0)]
    while stack:
        node, depth = stack.pop()
        if node[0] == "leaf":
            lengths[node[1]] = max(1, depth)
        else:
            stack.append((node[1], depth + 1))
            stack.append((node[2], depth + 1))
    total_values = sum(counts.values())
    total_bits = sum(counts[symbol] * lengths[symbol] for symbol in counts)
    return total_bits / total_values, (total_bits + 7) // 8


def fit_spherical_kmeans(samples: np.ndarray, atom_count: int = 128,
                         iterations: int = 6, seed: int = 20261225) -> np.ndarray:
    norms = np.linalg.norm(samples, axis=1)
    normalized = samples / np.maximum(norms[:, None], 1e-12)
    rng = np.random.default_rng(seed)
    centers = [normalized[int(rng.integers(len(normalized)))]]
    min_distance = 1.0 - normalized @ centers[0]
    chosen = {0}
    for _ in range(1, atom_count):
        probabilities = np.maximum(min_distance, 0.0)
        total = float(probabilities.sum())
        index = (int(rng.choice(len(normalized), p=probabilities / total))
                 if total > 0 else int(rng.integers(len(normalized))))
        centers.append(normalized[index])
        min_distance = np.minimum(min_distance, 1.0 - normalized @ centers[-1])
    centers = np.asarray(centers, dtype=np.float32)
    for _ in range(iterations):
        sums = np.zeros_like(centers)
        counts = np.zeros(atom_count, dtype=np.int64)
        for start in range(0, len(normalized), 4096):
            block = normalized[start:start + 4096]
            labels = np.argmax(block @ centers.T, axis=1)
            counts += np.bincount(labels, minlength=atom_count)
            np.add.at(sums, labels, block)
        for index in range(atom_count):
            if counts[index]:
                norm = float(np.linalg.norm(sums[index]))
                if norm > 1e-12:
                    centers[index] = sums[index] / norm
    return centers


def extract_atom_assignments(tiles: np.ndarray, centers: np.ndarray, terms: int):
    """Return greedy atom IDs and their ordered scalar coefficient vectors."""
    values = np.asarray(tiles, dtype=np.float32)
    atoms = np.asarray(centers, dtype=np.float32)
    if values.ndim != 2 or atoms.ndim != 2 or values.shape[1] != atoms.shape[1]:
        raise ValueError("tiles and atoms must be rank-2 with matching dimensions")
    if not len(values) or not len(atoms) or type(terms) is not int or terms < 1 or terms > 64:
        raise ValueError("tiles, atoms, and terms must be non-empty and valid")
    if not np.isfinite(values).all() or not np.isfinite(atoms).all():
        raise ValueError("tiles and atoms must be finite")
    norms = np.sum(atoms.astype(np.float64) ** 2, axis=1).astype(np.float32)
    if np.any(norms <= 1e-20):
        raise ValueError("dictionary contains zero or near-zero atoms")
    ids = np.empty((len(values), terms), dtype=np.uint8)
    coefficients = np.empty((len(values), terms), dtype=np.float32)
    for start in range(0, len(values), 4096):
        block = values[start:start + 4096]
        residual = block.copy()
        stop = start + len(block)
        for term in range(terms):
            similarities = residual @ atoms.T
            selected = np.argmax(np.abs(similarities) / np.sqrt(norms)[None, :], axis=1)
            coefficient = similarities[np.arange(len(block)), selected] / norms[selected]
            ids[start:stop, term] = selected.astype(np.uint8)
            coefficients[start:stop, term] = coefficient
            residual -= coefficient[:, None] * atoms[selected]
    return ids, coefficients


def extract_atom_coefficients(tiles: np.ndarray, centers: np.ndarray, terms: int) -> np.ndarray:
    """Extract coefficients for fitting a shared vector codebook on training tiles."""
    return extract_atom_assignments(tiles, centers, terms)[1]


def evaluate_vector_codec(
    test: np.ndarray,
    centers: np.ndarray,
    terms: int,
    residual_keep: int,
    *,
    coefficient_precision: str = "fp16",
    dictionary_payload: bytes | None = None,
    atom_id_sequence_lengths: Sequence[tuple[str, int]] | None = None,
    residual_encoding: str = "sparse_topk_int8",
    residual_bits: int = 4,
    coefficient_vector_codebook: np.ndarray | None = None,
) -> dict:
    """Measure a fully accounted shared-dictionary vector stream on holdout tiles.

    When dictionary_payload is supplied it is the exact encoded FP16/INT8/INT6/
    INT4 dictionary section used by the tested decoder. Coefficients are encoded
    with their requested precision before residual selection, so reconstruction
    error matches the bytes represented by the stream.
    """
    from canonical_atom_quantization import encode_coefficients, pack_signed

    test = np.asarray(test, dtype=np.float32)
    atoms = np.asarray(centers, dtype=np.float32)
    if test.ndim != 2 or atoms.ndim != 2 or test.shape[1] != atoms.shape[1]:
        raise ValueError("test tiles and dictionary atoms must be rank-2 with matching dimensions")
    if not len(test) or not len(atoms):
        raise ValueError("test tiles and dictionary must be non-empty")
    if type(terms) is not int or terms < 1 or terms > 64:
        raise ValueError("terms must be an integer in 1..64")
    if type(residual_keep) is not int or residual_keep < 0 or residual_keep > test.shape[1]:
        raise ValueError("residual_keep must be within the tile dimension")
    if residual_encoding not in ("sparse_topk_int8", "dense_block_quantized"):
        raise ValueError("unsupported residual encoding")
    if residual_encoding == "dense_block_quantized":
        if residual_keep != 0:
            raise ValueError("dense block residuals require residual_keep=0")
        if type(residual_bits) is not int or residual_bits not in (2, 3, 4, 6, 8):
            raise ValueError("dense residual_bits must be one of 2, 3, 4, 6, or 8")
    if not np.isfinite(test).all() or not np.isfinite(atoms).all():
        raise ValueError("test tiles and dictionary atoms must be finite")
    if len(atoms) > 256:
        raise ValueError("this sample stream uses 8-bit IDs and supports at most 256 atoms")

    # Keep the dictionary values exactly as the dictionary decoder returns them.
    # Legacy callers without an encoded section retain the FP16 dictionary path.
    if dictionary_payload is None:
        atoms = atoms.astype(np.float16).astype(np.float32)
        dictionary_section = atoms.astype("<f2").tobytes()
    else:
        if not isinstance(dictionary_payload, bytes) or not dictionary_payload:
            raise ValueError("dictionary_payload must be non-empty bytes")
        dictionary_section = dictionary_payload

    atom_norms = np.sum(atoms.astype(np.float64) ** 2, axis=1).astype(np.float32)
    if np.any(atom_norms <= 1e-20):
        raise ValueError("dictionary contains zero or near-zero atoms")

    tile_count, dim = test.shape
    ids, raw_coefficients = extract_atom_assignments(test, atoms, terms)
    coefficient_codebook_meta = None
    if coefficient_vector_codebook is not None:
        from canonical_coefficient_vector_codebook import encode_coefficient_vectors
        coefficient_code_raw, decoded_coefficients, coefficient_codebook_meta = encode_coefficient_vectors(
            raw_coefficients, coefficient_vector_codebook
        )
        coefficient_scale_raw = b""
    else:
        coefficient_scale_raw, coefficient_code_raw, decoded_coefficients = encode_coefficients(
            raw_coefficients.reshape(-1).tolist(), terms, coefficient_precision
        )
        decoded_coefficients = np.asarray(decoded_coefficients, dtype=np.float32).reshape(tile_count, terms)

    reconstructed = np.empty_like(test, dtype=np.float32)
    all_scales, all_counts, all_positions, all_values = [], [], [], []
    dense_code_parts = []
    for start in range(0, tile_count, 4096):
        block = test[start:start + 4096]
        stop = start + len(block)
        block_ids = ids[start:stop]
        block_coefficients = decoded_coefficients[start:stop]
        residual = block.copy()
        output = np.zeros_like(block)
        for term in range(terms):
            selected = block_ids[:, term].astype(np.int64)
            coefficient = block_coefficients[:, term]
            contribution = coefficient[:, None] * atoms[selected]
            output += contribution
            residual -= contribution

        if residual_encoding == "sparse_topk_int8" and residual_keep:
            positions = np.argsort(np.abs(residual), axis=1)[:, -residual_keep:]
            selected_values = np.take_along_axis(residual, positions, axis=1)
            max_abs = np.max(np.abs(selected_values), axis=1)
            scales = (max_abs / 127.0).astype(np.float16).astype(np.float32)
            underflow = (max_abs > 0.0) & (scales == 0.0)
            scales[underflow] = 5.960464477539063e-08
            quantized = np.zeros_like(selected_values, dtype=np.int8)
            nonzero = scales > 0.0
            quantized[nonzero] = np.clip(
                np.rint(selected_values[nonzero] / scales[nonzero, None]),
                -127, 127
            ).astype(np.int8)
            rows = np.arange(len(block))[:, None]
            output[rows, positions] += quantized.astype(np.float32) * scales[:, None]
            for row in range(len(block)):
                present = quantized[row] != 0
                all_positions.append(positions[row, present].astype(np.uint8))
                all_values.append(quantized[row, present].view(np.uint8))
            all_counts.append(np.count_nonzero(quantized, axis=1).astype(np.uint8))
        elif residual_encoding == "dense_block_quantized":
            # One FP16 scale per 32-value tile plus a fixed-width packed stream.
            qmax = (1 << (residual_bits - 1)) - 1
            max_abs = np.max(np.abs(residual), axis=1)
            scales = (max_abs / float(qmax)).astype(np.float16).astype(np.float32)
            underflow = (max_abs > 0.0) & (scales == 0.0)
            scales[underflow] = 5.960464477539063e-08
            quantized = np.zeros_like(residual, dtype=np.int8)
            nonzero = scales > 0.0
            quantized[nonzero] = np.clip(
                np.rint(residual[nonzero] / scales[nonzero, None]),
                -qmax, qmax
            ).astype(np.int8)
            output += quantized.astype(np.float32) * scales[:, None]
            dense_code_parts.append(quantized.reshape(-1))
        else:
            scales = np.zeros(len(block), dtype=np.float32)
            all_counts.append(np.zeros(len(block), dtype=np.uint8))

        all_scales.append(scales.astype("<f2").tobytes())
        reconstructed[start:stop] = output

    error = test.astype(np.float64) - reconstructed.astype(np.float64)
    mse = float(np.mean(error * error))
    signal_rms = float(np.sqrt(np.mean(test.astype(np.float64) ** 2)))
    maximum_error = float(np.max(np.abs(error)))

    id_raw = ids.tobytes()
    id_section = id_raw
    bitpacked_direct_id_section = id_raw
    id_archive_report = None
    hierarchical_id_selected = False
    if atom_id_sequence_lengths is not None:
        from benchmark_hierarchical_atom_ids import encode_atom_id_archive

        sequence_lengths = list(atom_id_sequence_lengths)
        if sum(int(count) for _, count in sequence_lengths) != tile_count:
            raise ValueError("atom-ID sequence lengths must sum to the holdout tile count")
        id_sequences = {}
        cursor = 0
        for name, count in sequence_lengths:
            if not isinstance(name, str) or not name or name in id_sequences:
                raise ValueError("atom-ID sequence names must be unique non-empty strings")
            if type(count) is not int or count < 1:
                raise ValueError("atom-ID sequence tile counts must be positive integers")
            end = cursor + count
            id_sequences[name] = tuple(int(value) for value in ids[cursor:end].reshape(-1))
            cursor = end
        id_archive_report = encode_atom_id_archive(id_sequences, len(atoms))
        bitpacked_direct_id_section = id_archive_report["serialized_baseline_section"]
        id_section = id_archive_report["serialized_selected_section"]
        hierarchical_id_selected = bool(id_archive_report["hierarchical_selected"])

    residual_scale_raw = b"".join(all_scales)
    if residual_encoding == "dense_block_quantized":
        residual_count_raw = b""
        residual_position_raw = b""
        dense_codes = np.concatenate(dense_code_parts).astype(int).tolist()
        residual_value_raw = pack_signed(dense_codes, residual_bits)
    else:
        residual_count_raw = np.concatenate(all_counts).tobytes()
        residual_position_raw = b"".join(all_positions)
        residual_value_raw = b"".join(all_values)
    selected_payload = (
        dictionary_section + id_section + coefficient_scale_raw + coefficient_code_raw
        + residual_scale_raw + residual_count_raw
        + residual_position_raw + residual_value_raw
    )
    bitpacked_direct_payload = (
        dictionary_section + bitpacked_direct_id_section + coefficient_scale_raw + coefficient_code_raw
        + residual_scale_raw + residual_count_raw
        + residual_position_raw + residual_value_raw
    )
    uint8_direct_payload = (
        dictionary_section + id_raw + coefficient_scale_raw + coefficient_code_raw
        + residual_scale_raw + residual_count_raw
        + residual_position_raw + residual_value_raw
    )
    bitpacked_direct_compressed_size = len(zlib.compress(bitpacked_direct_payload, 9))
    candidate_compressed_size = len(zlib.compress(selected_payload, 9))
    uint8_direct_compressed_size = len(zlib.compress(uint8_direct_payload, 9))
    # Compare the entire combined archive, not just the isolated ID section.
    # A raw-section win that worsens the complete zlib archive is rejected.
    if hierarchical_id_selected and candidate_compressed_size < bitpacked_direct_compressed_size:
        payload = selected_payload
    else:
        payload = bitpacked_direct_payload
        hierarchical_id_selected = False
    compressed_size = len(zlib.compress(payload, 9))
    value_count = int(test.size)
    return {
        "atom_dim": dim,
        "atom_count": int(len(atoms)),
        "terms_per_tile": terms,
        "residual_keep": residual_keep,
        "residual_encoding": residual_encoding,
        "residual_bits": residual_bits if residual_encoding == "dense_block_quantized" else 8,
        "coefficient_precision": coefficient_precision,
        "coefficient_encoding": "shared_vector_codebook" if coefficient_codebook_meta is not None else coefficient_precision,
        "coefficient_codebook_bytes": int(coefficient_codebook_meta["codebook_bytes"]) if coefficient_codebook_meta else 0,
        "coefficient_codebook_id_bytes": int(coefficient_codebook_meta["id_bytes"]) if coefficient_codebook_meta else 0,
        "coefficient_codebook_size": int(coefficient_codebook_meta["codebook_size"]) if coefficient_codebook_meta else 0,
        "coefficient_codebook_id_bits": int(coefficient_codebook_meta["id_bits"]) if coefficient_codebook_meta else 0,
        "test_weight_values": value_count,
        "mse": mse,
        "rmse": math.sqrt(mse),
        "relative_rmse": math.sqrt(mse) / max(signal_rms, 1e-30),
        "max_abs_error": maximum_error,
        "dictionary_section_bytes": len(dictionary_section),
        "atom_id_bytes": len(id_raw),
        "atom_id_archive_section_bytes": len(payload) - len(dictionary_section)
            - len(coefficient_scale_raw) - len(coefficient_code_raw)
            - len(residual_scale_raw) - len(residual_count_raw)
            - len(residual_position_raw) - len(residual_value_raw),
        "atom_id_archive": None if id_archive_report is None else {
            "codec_selected": "hierarchical" if hierarchical_id_selected else "direct-bitpacked-fallback",
            "hierarchical_selected": hierarchical_id_selected,
            "baseline_serialized_bytes": id_archive_report["baseline"]["serialized_section_bytes"],
            "selected_serialized_bytes": (
                len(id_section) if hierarchical_id_selected
                else len(bitpacked_direct_id_section)
            ),
            "serialized_savings_bytes": (
                len(bitpacked_direct_id_section) - len(id_section) if hierarchical_id_selected else 0
            ),
            "baseline_zlib_bytes": id_archive_report["baseline"]["zlib_section_bytes"],
            "candidate_zlib_bytes": id_archive_report["hierarchical_candidate"]["zlib_section_bytes"],
            "levels": id_archive_report["hierarchical_candidate"]["levels"] if hierarchical_id_selected else 0,
            "pattern_group_widths": id_archive_report["hierarchical_candidate"]["group_widths"] if hierarchical_id_selected else [],
        },
        "direct_id_uncompressed_stream_bytes": len(uint8_direct_payload),
        "direct_id_zlib_archive_bytes": uint8_direct_compressed_size,
        "bitpacked_direct_id_uncompressed_stream_bytes": len(bitpacked_direct_payload),
        "bitpacked_direct_id_zlib_archive_bytes": bitpacked_direct_compressed_size,
        "zlib_savings_vs_direct_atom_ids_bytes": uint8_direct_compressed_size - compressed_size,
        "zlib_savings_vs_bitpacked_direct_atom_ids_bytes": bitpacked_direct_compressed_size - compressed_size,
        "coefficient_scale_bytes": len(coefficient_scale_raw),
        "coefficient_value_bytes": len(coefficient_code_raw),
        "residual_scale_bytes": len(residual_scale_raw),
        "residual_count_bytes": len(residual_count_raw),
        "residual_position_bytes": len(residual_position_raw),
        "residual_value_bytes": len(residual_value_raw),
        "uncompressed_stream_bytes": len(payload),
        "complete_archive_baseline_selection": "hierarchical only when full combined zlib bytes beat bitpacked direct-ID baseline",
        "zlib_archive_bytes": compressed_size,
        "zlib_bits_per_weight": compressed_size * 8.0 / value_count,
        "archive_framing_and_tensor_metadata_included": False,
    }


def run(artifact: Path, output: Path, samples_per_expert: int) -> dict:
    with ZipFile(artifact) as archive:
        summary = json.loads(archive.read("neurocore-kimi-20-expert-summary.json"))
        experts = summary["experts"]
        expected_count = int(summary["total_decoded_values"])
        if len(experts) != 20 or summary["projection"] != "w1":
            raise ValueError("artifact is not the expected 20-expert W1 atlas")
        rng = np.random.default_rng(20261225)
        train_parts, test_parts = [], []
        exact_counts: Counter[int] = Counter()
        verified = []
        packed_weight_bytes = 0
        group_scale_count = 0
        total_values = 0
        for expert in experts:
            atom_id = expert["atom_id"]
            blob_name = f"neurocore-kimi-20-expert-atlas/blobs/{atom_id}.f32"
            raw = archive.read(blob_name)
            digest = hashlib.sha256(raw).hexdigest()
            verified.append(digest == expert["decoded_sha256"])
            if not verified[-1]:
                raise ValueError(f"decoded tensor SHA-256 mismatch for expert {expert['expert']}")
            values = np.frombuffer(raw, dtype="<f4")
            shape = tuple(expert["decoded_shape"])
            if int(np.prod(shape)) != len(values):
                raise ValueError("decoded shape mismatch")
            if not np.isfinite(values).all():
                raise ValueError("non-finite decoded weight found")
            tiles = values.reshape(-1, 32)
            if samples_per_expert * 2 > len(tiles):
                raise ValueError("requested sample is larger than expert tensor")
            permutation = rng.permutation(len(tiles))
            train_parts.append(tiles[permutation[:samples_per_expert]].copy())
            test_parts.append(
                tiles[permutation[samples_per_expert:2 * samples_per_expert]].copy()
            )
            bit_patterns, frequencies = np.unique(values.view("<u4"), return_counts=True)
            exact_counts.update({int(symbol): int(count)
                                 for symbol, count in zip(bit_patterns, frequencies)})
            total_values += len(values)
            stored_shape = tuple(expert["stored_shape"])
            packed_weight_bytes += int(np.prod(stored_shape))  # U8 stores two FP4 nibbles/byte.
            group_scale_count += len(values) // int(
                next(record["group_size"] for record in
                     [json.loads(archive.read(
                         f"neurocore-kimi-20-expert-atlas/records/{atom_id}.json"
                     ))])
            )
        if not all(verified) or total_values != expected_count:
            raise ValueError("expert inventory/hash validation failed")

    train = np.concatenate(train_parts).astype(np.float32, copy=False)
    test = np.concatenate(test_parts).astype(np.float32, copy=False)
    centers = fit_spherical_kmeans(train, atom_count=128, iterations=6, seed=20261225)
    vector_results = []
    for terms, residual_keep in (
        (1, 0), (2, 0), (3, 0), (4, 0), (1, 2), (2, 2), (2, 4)
    ):
        vector_results.append(
            evaluate_vector_codec(test, centers, terms, residual_keep)
        )

    total_symbol_values = sum(exact_counts.values())
    probabilities = np.asarray(list(exact_counts.values()), dtype=np.float64) / total_symbol_values
    entropy = float(-(probabilities * np.log2(probabilities)).sum())
    huffman_bits, huffman_bytes = huffman_average_bits(exact_counts)
    scale_bytes_assuming_u8_per_group = group_scale_count
    estimated_source_bytes = packed_weight_bytes + scale_bytes_assuming_u8_per_group

    result = {
        "status": "COMPLETED_EXPERIMENTAL_HOLDOUT_BENCHMARK",
        "source_model": summary["source_model"],
        "source_revision": summary["source_revision"],
        "layer": summary["layer"],
        "projection": summary["projection"],
        "expert_count": len(experts),
        "tensor_sha256_verified": sum(verified),
        "tensor_sha256_total": len(verified),
        "weight_values": total_values,
        "decoded_fp32_bytes": total_values * 4,
        "global_exact_float32_patterns": len(exact_counts),
        "exact_scalar_shannon_entropy_bits_per_weight": entropy,
        "exact_scalar_huffman_average_bits_per_weight": huffman_bits,
        "exact_scalar_huffman_stream_bytes_estimate": huffman_bytes,
        "original_packed_nibble_payload_bytes": packed_weight_bytes,
        "scale_bytes_if_one_u8_per_group": scale_bytes_assuming_u8_per_group,
        "estimated_mxfp4_source_bytes_if_u8_scales": estimated_source_bytes,
        "estimated_exact_huffman_savings_vs_that_source_percent":
            100.0 * (1.0 - huffman_bytes / estimated_source_bytes),
        "lossy_vector_holdout": {
            "atom_training_tiles": int(len(train)),
            "holdout_tiles": int(len(test)),
            "tile_dimension": 32,
            "shared_atom_count": 128,
            "results": vector_results,
        },
        "caveats": [
            "Only layer 1 W1 tensors for 20 experts were available; this is not a full Kimi checkpoint.",
            "Vector atom results are lossy tensor reconstruction measurements, not model inference benchmarks.",
            "Scalar Huffman bytes are an optimal-code-length estimate; a production bitstream/decoder is not implemented here.",
            "The source scale tensor dtype/shape is not present in the atlas record; source total assumes one U8 scale per group of 32.",
            "No NeuroCore weights were changed and no distillation/training was run.",
        ],
    }
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("kimi_atom_benchmark.json"))
    parser.add_argument("--samples-per-expert", type=int, default=1500)
    args = parser.parse_args()
    result = run(args.artifact, args.output, args.samples_per_expert)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
