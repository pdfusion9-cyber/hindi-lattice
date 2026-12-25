#!/usr/bin/env python3
"""Real Kimi expert holdout benchmark for NCBAF3 lazy global atom storage.

The source artifact contains decoded FP32 values for 20 Layer-1 W1 experts.
This benchmark trains a single dictionary on disjoint tiles, encodes holdout
tiles with the repository's ModelAtomPack/NCBAF3 writer, and decodes them
through LazyModelAtomArchive. It is explicitly a sample benchmark, not a full
checkpoint conversion or inference-quality test.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import time
import zlib
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from benchmark_kimi_canonical_atoms import fit_spherical_kmeans
from canonical_basis_factorization import (
    TensorCodes,
    canonicalize_atoms,
    ModelAtomPack,
)
from canonical_atom_lazy_runtime import (
    BoundedTensorBuffer,
    LazyModelAtomArchive,
    write_lazy_archive,
)
from canonical_atom_sharing import TensorPayload, encode_tensors, decode_tensors


CONFIGS = ((1, 0), (1, 2), (1, 4), (2, 2), (2, 4), (3, 4))


def _activation_projection_probe_metrics(
    originals: list[np.ndarray],
    reconstructions: list[np.ndarray],
    probe_count: int,
    seed: int,
    input_dim: int = 3584,
) -> dict:
    """Compare sampled Kimi W1 matrix projections under synthetic activations.

    Each input item contains contiguous 32-value tiles sampled as complete
    source matrix rows. Reassembling yields [sampled_output_rows, 3584] W1
    submatrices. Activations are synthetic, not captured Kimi hidden states.
    """
    tile_dim = 32
    if probe_count < 1 or probe_count > 128:
        raise ValueError("projection probe count must be between 1 and 128")
    if input_dim < 1 or input_dim % tile_dim:
        raise ValueError("W1 projection input_dim must be a positive multiple of 32")
    if len(originals) != len(reconstructions) or not originals:
        raise ValueError("W1 projection probe requires matching non-empty expert lists")

    tiles_per_row = input_dim // tile_dim
    original_matrices = []
    reconstructed_matrices = []
    total_rows = 0
    for original_tiles, reconstructed_tiles in zip(originals, reconstructions):
        original_tiles = np.asarray(original_tiles, dtype=np.float32)
        reconstructed_tiles = np.asarray(reconstructed_tiles, dtype=np.float32)
        if original_tiles.shape != reconstructed_tiles.shape:
            raise ValueError("original and reconstructed W1 tile arrays do not match")
        if original_tiles.ndim != 2 or original_tiles.shape[1] != tile_dim:
            raise ValueError("W1 probe tiles must have shape [tile_count, 32]")
        if len(original_tiles) == 0 or len(original_tiles) % tiles_per_row:
            raise ValueError("W1 tiles must preserve complete contiguous matrix rows")
        original_matrix = original_tiles.reshape(-1, input_dim)
        reconstructed_matrix = reconstructed_tiles.reshape(-1, input_dim)
        original_matrices.append(original_matrix)
        reconstructed_matrices.append(reconstructed_matrix)
        total_rows += original_matrix.shape[0]

    rng = np.random.default_rng(seed)
    distributions = {
        "isotropic_gaussian": rng.standard_normal((probe_count, input_dim)),
        "relu_positive": np.maximum(rng.standard_normal((probe_count, input_dim)), 0.0),
        "student_t3_clipped": np.clip(rng.standard_t(3, (probe_count, input_dim)), -8.0, 8.0),
        "sparse_25_percent": (
            rng.standard_normal((probe_count, input_dim))
            * (rng.random((probe_count, input_dim)) < 0.25)
        ),
    }
    results = {}
    for name, probes in distributions.items():
        probes = np.asarray(probes, dtype=np.float32)
        rms = np.sqrt(np.mean(probes.astype(np.float64) ** 2, axis=1, keepdims=True))
        probes = probes / np.maximum(rms, 1e-12).astype(np.float32)

        error_sse = 0.0
        reference_sse = 0.0
        reconstructed_sse = 0.0
        cross_sum = 0.0
        for original_matrix, reconstructed_matrix in zip(original_matrices, reconstructed_matrices):
            reference_outputs = probes @ original_matrix.T
            reconstructed_outputs = probes @ reconstructed_matrix.T
            ref64 = reference_outputs.astype(np.float64)
            rec64 = reconstructed_outputs.astype(np.float64)
            diff = ref64 - rec64
            error_sse += float(np.sum(diff * diff))
            reference_sse += float(np.sum(ref64 * ref64))
            reconstructed_sse += float(np.sum(rec64 * rec64))
            cross_sum += float(np.sum(ref64 * rec64))

        rel_rmse = math.sqrt(error_sse / max(reference_sse, 1e-30))
        denominator = math.sqrt(
            max(reference_sse, 1e-30) * max(reconstructed_sse, 1e-30)
        )
        results[name] = {
            "relative_projection_rmse": rel_rmse,
            "projection_cosine_similarity": cross_sum / denominator,
            "probe_count": probe_count,
            "sampled_w1_output_rows": total_rows,
            "w1_input_dim": input_dim,
            "tiles_per_w1_row": tiles_per_row,
        }
    return {
        "scope": "sampled_kimi_w1_matrix_projection_operator",
        "probe_source": "seeded_synthetic_activations_not_model_hidden_states",
        "expert_matrices": len(original_matrices),
        "distributions": results,
    }


def _encode_numpy(values: np.ndarray, atoms: np.ndarray, terms: int,
                  residual_keep: int | None,
                  residual_mode: str = "sparse_int8") -> TensorCodes:
    """Encode tiles with either sparse signed INT8 or dense signed INT4 residuals."""
    rows, atom_dim = values.shape
    if residual_mode not in ("sparse_int8", "dense_int4", "adaptive_int4"):
        raise ValueError(f"unsupported residual mode: {residual_mode}")
    if residual_mode == "sparse_int8":
        if residual_keep is None or not 0 <= residual_keep <= atom_dim:
            raise ValueError("sparse residual_keep must be between 0 and atom_dim")
    elif residual_keep is not None:
        raise ValueError(f"{residual_mode} does not use a sparse residual_keep budget")

    atom_norms = np.sum(atoms * atoms, axis=1)
    ids_parts, coefficient_parts = [], []
    scale_parts, count_parts = [], []
    position_parts, residual_parts, dense_parts = [], [], []

    for start in range(0, rows, 4096):
        block = values[start:start + 4096]
        residual = block.copy()
        ids = []
        coefficients = []
        for _ in range(terms):
            dots = residual @ atoms.T
            selected = np.argmax(np.abs(dots), axis=1)
            coefficient = dots[np.arange(len(block)), selected] / atom_norms[selected]
            coefficient = coefficient.astype(np.float16).astype(np.float32)
            residual -= coefficient[:, None] * atoms[selected]
            # Dictionary IDs require 16 bits once the shared bank exceeds 256 atoms.
            ids.append(selected.astype(np.uint16))
            coefficients.append(coefficient.astype(np.float16))

        if residual_mode == "sparse_int8":
            if residual_keep:
                positions = np.argsort(np.abs(residual), axis=1)[:, -residual_keep:]
                selected_values = np.take_along_axis(residual, positions, axis=1)
                max_abs = np.max(np.abs(selected_values), axis=1)
            else:
                positions = np.empty((len(block), 0), dtype=np.int64)
                selected_values = np.empty((len(block), 0), dtype=np.float32)
                max_abs = np.zeros(len(block), dtype=np.float32)
            scales = (max_abs / 127.0).astype(np.float16).astype(np.float32)
            scales[(max_abs > 0) & (scales == 0)] = np.float32(5.960464477539063e-08)
            quantized = np.zeros_like(selected_values, dtype=np.int8)
            nonzero = scales > 0
            if selected_values.shape[1]:
                quantized[nonzero] = np.clip(
                    np.rint(selected_values[nonzero] / scales[nonzero, None]),
                    -127, 127
                ).astype(np.int8)
            for row in range(len(block)):
                present = quantized[row] != 0
                position_parts.append(positions[row, present].astype(np.uint8))
                residual_parts.append(quantized[row, present].view(np.uint8))
            counts = np.count_nonzero(quantized, axis=1).astype(np.uint8)
        elif residual_mode == "dense_int4":
            max_abs = np.max(np.abs(residual), axis=1)
            scales = (max_abs / 7.0).astype(np.float16).astype(np.float32)
            scales[(max_abs > 0) & (scales == 0)] = np.float32(5.960464477539063e-08)
            quantized = np.zeros_like(residual, dtype=np.int8)
            nonzero = scales > 0
            quantized[nonzero] = np.clip(
                np.rint(residual[nonzero] / scales[nonzero, None]), -7, 7
            ).astype(np.int8)
            padded = np.pad(quantized.astype(np.int16), ((0, 0), (0, atom_dim % 2)))
            nib = np.bitwise_and(padded, 0x0F).astype(np.uint8)
            packed = (nib[:, 0::2] | (nib[:, 1::2] << 4)).astype(np.uint8)
            dense_parts.append(packed.reshape(-1))
            counts = np.zeros(len(block), dtype=np.uint8)
        else:
            for row_index, row_residual in enumerate(residual):
                signal = float(np.sum(block[row_index].astype(np.float64) ** 2))
                candidates = []
                for k in range(atom_dim + 1):
                    selected = np.argsort(np.abs(row_residual))[-k:] if k else np.empty(0,dtype=np.int64)
                    q = np.zeros(atom_dim,dtype=np.int8)
                    scale = float(np.max(np.abs(row_residual[selected])) / 7.0) if k else 0.0
                    scale = float(np.float16(scale))
                    if scale and selected.size:
                        q[selected] = np.clip(np.rint(row_residual[selected] / scale),-7,7).astype(np.int8)
                    rel = math.sqrt(float(np.sum((row_residual.astype(np.float64)-q.astype(np.float64)*scale)**2))/max(signal,1e-30))
                    if rel <= adaptive_target_rmse:
                        cost = 1 + k + (k+1)//2 + 2
                        candidates.append((cost,"sparse",k,scale,q,rel))
                    if k == atom_dim and rel <= adaptive_target_rmse:
                        candidates.append(((atom_dim+1)//2+2,"dense",k,scale,q,rel))
                if not candidates:
                    # Choose the minimum-error quantized candidate, never a fake zero-error fallback.
                    for k in range(atom_dim + 1):
                        selected = np.argsort(np.abs(row_residual))[-k:] if k else np.empty(0,dtype=np.int64)
                        q = np.zeros(atom_dim,dtype=np.int8)
                        scale = float(np.float16(float(np.max(np.abs(row_residual[selected])))/7.0)) if k else 0.0
                        if scale and selected.size:
                            q[selected] = np.clip(np.rint(row_residual[selected]/scale),-7,7).astype(np.int8)
                        rel = math.sqrt(float(np.sum((row_residual.astype(np.float64)-q.astype(np.float64)*scale)**2))/max(signal,1e-30))
                        candidates.append((1+k+(k+1)//2+2,"sparse",k,scale,q,rel))
                    k=atom_dim
                    scale=float(np.float16(float(np.max(np.abs(row_residual)))/7.0))
                    q=np.clip(np.rint(row_residual/max(scale,1e-30)),-7,7).astype(np.int8)
                    rel=math.sqrt(float(np.sum((row_residual.astype(np.float64)-q.astype(np.float64)*scale)**2))/max(signal,1e-30))
                    candidates.append(((atom_dim+1)//2+2,"dense",k,scale,q,rel))
                _,kind,k,scale,q,_=min(candidates,key=lambda item:(item[0],item[5]))
                scales[row_index]=np.float32(scale)
                if kind=="dense":
                    padded=np.pad(q.astype(np.int16),(0,atom_dim%2))
                    nib=np.bitwise_and(padded,0x0F).astype(np.uint8)
                    dense_parts.append((nib[0::2] | (nib[1::2]<<4)).astype(np.uint8))
                    counts[row_index]=255
                else:
                    selected=np.flatnonzero(q)
                    counts[row_index]=len(selected)
                    position_parts.append(selected.astype(np.uint8))
                    residual_parts.append(q[selected].astype(np.int8))


        ids_parts.append(np.stack(ids, axis=1))
        coefficient_parts.append(np.stack(coefficients, axis=1))
        scale_parts.append(scales.astype(np.float16))
        count_parts.append(counts)

    ids_array = np.concatenate(ids_parts).reshape(-1)
    coefficient_array = np.concatenate(coefficient_parts).reshape(-1)
    scale_array = np.concatenate(scale_parts)
    count_array = np.concatenate(count_parts)
    position_array = (
        np.concatenate(position_parts) if position_parts else np.empty(0, dtype=np.uint8)
    )
    if residual_mode == "adaptive_int4":
        flat = np.concatenate(residual_parts).astype(np.int8) if residual_parts else np.empty(0,dtype=np.int8)
        nibbles = np.bitwise_and(flat.astype(np.int16),0x0F).astype(np.uint8)
        if len(nibbles) % 2:
            nibbles = np.append(nibbles, np.uint8(0))
        residual_array = (nibbles[0::2] | (nibbles[1::2] << 4)).astype(np.uint8)
    else:
        residual_array = (
            np.concatenate(residual_parts) if residual_parts else np.empty(0, dtype=np.uint8)
        )
    dense_array = (
        np.concatenate([np.asarray(part,dtype=np.uint8).reshape(-1) for part in dense_parts]).tobytes()
        if dense_parts else b""
    )

    return TensorCodes(
        shape=(rows, atom_dim),
        terms=terms,
        atom_ids=tuple(int(v) for v in ids_array),
        coefficients=tuple(float(v) for v in coefficient_array),
        residual_scales=tuple(float(v) for v in scale_array),
        residual_counts=tuple(int(v) for v in count_array),
        residual_positions=tuple(int(v) for v in position_array),
        residual_values=residual_array.tobytes(),
        residual_mode=residual_mode,
        dense_residual_values=dense_array,
    )

def _encode_adaptive_int4(values: np.ndarray, atoms: np.ndarray, terms: int,
                           target_rmse: float = 0.06) -> TensorCodes:
    """Vectorized per-tile sparse/dense signed-INT4 choice under an error target."""
    rows, atom_dim = values.shape
    if atom_dim >= 255:
        raise ValueError("adaptive INT4 currently reserves count 255 for dense tiles; atom_dim must be <255")
    if not 0.0 < target_rmse < 1.0:
        raise ValueError("target_rmse must be between 0 and 1")

    residual = values.astype(np.float32, copy=True)
    atom_norms = np.sum(atoms * atoms, axis=1)
    row_ids = np.arange(rows)
    ids_columns = []
    coefficient_columns = []
    for _ in range(terms):
        dots = residual @ atoms.T
        selected = np.argmax(np.abs(dots), axis=1)
        denominators = np.maximum(atom_norms[selected], np.float32(1e-30))
        coefficients = (dots[row_ids, selected] / denominators).astype(np.float16).astype(np.float32)
        residual -= coefficients[:, None] * atoms[selected]
        ids_columns.append(selected.astype(np.uint16))
        coefficient_columns.append(coefficients.astype(np.float16))

    signal = np.sum(values.astype(np.float64) ** 2, axis=1)
    max_abs = np.max(np.abs(residual), axis=1)
    scales = (max_abs / 7.0).astype(np.float16).astype(np.float32)
    scales[(max_abs > 0) & (scales == 0)] = np.float32(5.960464477539063e-08)
    q_all = np.zeros_like(residual, dtype=np.int8)
    nonzero_scales = scales > 0
    q_all[nonzero_scales] = np.clip(
        np.rint(residual[nonzero_scales] / scales[nonzero_scales, None]),
        -7, 7
    ).astype(np.int8)

    order = np.argsort(-np.abs(residual), axis=1)
    best_feasible_cost = np.full(rows, np.inf, dtype=np.float64)
    best_feasible_error = np.full(rows, np.inf, dtype=np.float64)
    best_feasible_k = np.zeros(rows, dtype=np.int16)
    best_feasible_dense = np.zeros(rows, dtype=bool)
    best_fallback_error = np.full(rows, np.inf, dtype=np.float64)
    best_fallback_cost = np.full(rows, np.inf, dtype=np.float64)
    best_fallback_k = np.zeros(rows, dtype=np.int16)
    best_fallback_dense = np.zeros(rows, dtype=bool)

    def consider(cost, error, k, dense):
        nonlocal best_feasible_cost, best_feasible_error, best_feasible_k, best_feasible_dense
        nonlocal best_fallback_error, best_fallback_cost, best_fallback_k, best_fallback_dense
        fallback_better = (
            (error < best_fallback_error - 1e-15)
            | ((np.abs(error - best_fallback_error) <= 1e-15) & (cost < best_fallback_cost))
        )
        best_fallback_error[fallback_better] = error[fallback_better]
        best_fallback_cost[fallback_better] = cost[fallback_better]
        best_fallback_k[fallback_better] = k[fallback_better]
        best_fallback_dense[fallback_better] = dense
        feasible = error <= target_rmse
        feasible_better = feasible & (
            (cost < best_feasible_cost)
            | ((cost == best_feasible_cost) & (error < best_feasible_error))
        )
        best_feasible_cost[feasible_better] = cost[feasible_better]
        best_feasible_error[feasible_better] = error[feasible_better]
        best_feasible_k[feasible_better] = k[feasible_better]
        best_feasible_dense[feasible_better] = dense

    # Sparse candidates: k largest-magnitude residual coordinates.
    position_width = 1 if atom_dim <= 256 else 2 if atom_dim <= 65536 else 4
    for k in range(atom_dim + 1):
        selected_mask = np.zeros((rows, atom_dim), dtype=bool)
        if k:
            selected_mask[row_ids[:, None], order[:, :k]] = True
        q_sparse = np.where(selected_mask, q_all, 0).astype(np.int8)
        nonzero_count = np.count_nonzero(q_sparse, axis=1)
        reconstructed = q_sparse.astype(np.float64) * scales[:, None].astype(np.float64)
        error_sse = np.sum((residual.astype(np.float64) - reconstructed) ** 2, axis=1)
        relative_error = np.sqrt(error_sse / np.maximum(signal, 1e-30))
        payload_cost = (
            nonzero_count * position_width + (nonzero_count + 1) // 2
        ).astype(np.float64)
        consider(
            payload_cost, relative_error,
            np.full(rows, k, dtype=np.int16), False
        )

    # Dense candidate competes with the same error target, not with an arbitrary preference.
    dense_reconstructed = q_all.astype(np.float64) * scales[:, None].astype(np.float64)
    dense_sse = np.sum((residual.astype(np.float64) - dense_reconstructed) ** 2, axis=1)
    dense_error = np.sqrt(dense_sse / np.maximum(signal, 1e-30))
    dense_cost = np.full(rows, (atom_dim + 1) // 2, dtype=np.float64)
    consider(
        dense_cost, dense_error,
        np.full(rows, atom_dim, dtype=np.int16), True
    )

    has_feasible = np.isfinite(best_feasible_cost)
    chosen_k = np.where(has_feasible, best_feasible_k, best_fallback_k)
    chosen_dense = np.where(has_feasible, best_feasible_dense, best_fallback_dense)

    sparse_rows = ~chosen_dense
    sparse_mask = np.zeros((rows, atom_dim), dtype=bool)
    if np.any(sparse_rows):
        selected_rows = np.flatnonzero(sparse_rows)
        selected_order = order[sparse_rows]
        selected_counts = chosen_k[sparse_rows]
        rank_mask = np.arange(atom_dim)[None, :] < selected_counts[:, None]
        row_grid = np.broadcast_to(selected_rows[:, None], selected_order.shape)
        sparse_mask[row_grid[rank_mask], selected_order[rank_mask]] = True
    sparse_quantized = np.where(sparse_mask, q_all, 0).astype(np.int8)
    dense_quantized = q_all[chosen_dense].astype(np.int16)
    packed_dense = b""
    if dense_quantized.size:
        padded = np.pad(dense_quantized, ((0, 0), (0, atom_dim % 2)))
        nibbles = np.bitwise_and(padded, 0x0F).astype(np.uint8)
        packed_dense = (
            nibbles[:, 0::2] | (nibbles[:, 1::2] << 4)
        ).astype(np.uint8).tobytes()

    position_grid = np.broadcast_to(
        np.arange(atom_dim, dtype=np.uint8), (rows, atom_dim)
    )
    actual_sparse = sparse_quantized != 0
    sparse_positions = position_grid[sparse_rows][actual_sparse[sparse_rows]]
    sparse_codes = sparse_quantized[sparse_rows][actual_sparse[sparse_rows]]
    counts = np.count_nonzero(actual_sparse, axis=1).astype(np.uint8)
    counts[chosen_dense] = 255

    packed_sparse_nibbles = np.bitwise_and(
        sparse_codes.astype(np.int16), 0x0F
    ).astype(np.uint8)
    if packed_sparse_nibbles.size % 2:
        packed_sparse_nibbles = np.append(packed_sparse_nibbles, np.uint8(0))
    packed_sparse = (
        packed_sparse_nibbles[0::2] | (packed_sparse_nibbles[1::2] << 4)
    ).astype(np.uint8).tobytes()

    return TensorCodes(
        shape=(rows, atom_dim),
        terms=terms,
        atom_ids=tuple(int(value) for value in np.stack(ids_columns, axis=1).reshape(-1)),
        coefficients=tuple(float(value) for value in np.stack(coefficient_columns, axis=1).reshape(-1)),
        residual_scales=tuple(float(value) for value in scales.astype(np.float16)),
        residual_counts=tuple(int(value) for value in counts),
        residual_positions=tuple(int(value) for value in sparse_positions),
        residual_values=packed_sparse,
        residual_mode="adaptive_int4",
        dense_residual_values=packed_dense,
    )


def _load_holdout(artifact: Path, samples_per_expert: int, seed: int,
                  sample_rows_per_expert: int | None = None):
    """Read either the original ZIP or an extracted GitHub Actions artifact directory."""
    rng = np.random.default_rng(seed)
    train_parts, test_parts, names = [], [], []
    verified = []
    sample_records = []
    archive = None
    data_root = None

    if artifact.is_dir():
        summary_name = "neurocore-kimi-20-expert-summary.json"
        direct_summary = artifact / summary_name
        if direct_summary.is_file():
            data_root = artifact
        else:
            candidates = list(artifact.rglob(summary_name))
            if len(candidates) != 1:
                raise ValueError(
                    "extracted atlas directory must contain exactly one "
                    "neurocore-kimi-20-expert-summary.json"
                )
            data_root = candidates[0].parent

        def read_entry(name: str) -> bytes:
            path = data_root / name
            try:
                return path.read_bytes()
            except OSError as exc:
                raise ValueError(f"source atlas file is missing: {name}") from exc
    elif artifact.is_file():
        archive = ZipFile(artifact)

        def read_entry(name: str) -> bytes:
            try:
                return archive.read(name)
            except KeyError as exc:
                raise ValueError(f"source atlas ZIP entry is missing: {name}") from exc
    else:
        raise FileNotFoundError(f"atlas input does not exist: {artifact}")

    try:
        summary = json.loads(read_entry("neurocore-kimi-20-expert-summary.json"))
        if (summary.get("status") != "VERIFIED_MULTI_EXPERT_KIMI_TENSOR_ATLAS"
                or summary.get("registered_expert_count") != 20
                or summary.get("layer") != 1 or summary.get("projection") != "w1"):
            raise ValueError("source artifact is not the verified 20-expert Layer-1 W1 atlas")
        if len(summary.get("experts", [])) != 20:
            raise ValueError("source atlas must enumerate exactly 20 experts")

        for expert in summary["experts"]:
            record_name = (
                "neurocore-kimi-20-expert-atlas/records/"
                + expert["atom_id"] + ".json"
            )
            record = json.loads(read_entry(record_name))
            blob_name = (
                "neurocore-kimi-20-expert-atlas/"
                + record["blob_relative_path"]
            )
            raw = read_entry(blob_name)
            digest = hashlib.sha256(raw).hexdigest()
            if digest != record["decoded_tensor_sha256"]:
                raise ValueError(
                    f"decoded tensor SHA-256 mismatch for expert {expert['expert']}"
                )
            values = np.frombuffer(raw, dtype="<f4")
            if (values.size != record["value_count"]
                    or not np.isfinite(values).all()
                    or record["group_size"] != 32):
                raise ValueError(
                    f"decoded tensor inventory/shape invalid for expert {expert['expert']}"
                )
            if sample_rows_per_expert is not None:
                # Source Kimi Layer-1 W1 tensors have input width 3584.
                # Preserve complete rows (112 adjacent 32-value tiles) to
                # reconstruct sampled W1 matrices for operator-level probes.
                w1_input_dim = 3584
                if values.size % w1_input_dim:
                    raise ValueError(
                        f"W1 expert {expert['expert']} value count is not divisible by input_dim={w1_input_dim}"
                    )
                matrix = values.reshape(-1, w1_input_dim)
                if sample_rows_per_expert < 1 or sample_rows_per_expert * 2 > matrix.shape[0]:
                    raise ValueError("requested train/holdout rows exceed expert tensor dimensions")
                permutation = rng.permutation(matrix.shape[0])
                train_rows = matrix[permutation[:sample_rows_per_expert]].copy()
                holdout_rows = matrix[
                    permutation[sample_rows_per_expert:2 * sample_rows_per_expert]
                ].copy()
                train_parts.append(train_rows.reshape(-1, 32))
                test_parts.append(holdout_rows.reshape(-1, 32))
            else:
                tiles = values.reshape(-1, 32)
                if samples_per_expert * 2 > len(tiles):
                    raise ValueError("requested train/holdout sample exceeds expert tensor size")
                permutation = rng.permutation(len(tiles))
                train_parts.append(tiles[permutation[:samples_per_expert]].copy())
                test_parts.append(tiles[
                    permutation[samples_per_expert:2 * samples_per_expert]
                ].copy())
            names.append(
                "language_model.model.layers.1.block_sparse_moe.experts."
                + str(expert["expert"]) + ".w1"
            )
            verified.append(digest)
            sample_records.append({
                "expert": expert["expert"],
                "tensor_key": record["source_tensor_key"],
                "decoded_values_full_tensor": int(values.size),
                "decoded_sha256": digest,
                "sample_train_tiles": int(len(train_parts[-1])),
                "sample_holdout_tiles": int(len(test_parts[-1])),
                "sample_rows_per_expert": sample_rows_per_expert,
                "w1_input_dim": 3584 if sample_rows_per_expert is not None else None,
                "complete_w1_rows_preserved": sample_rows_per_expert is not None,
            })
    finally:
        if archive is not None:
            archive.close()

    train = np.concatenate(train_parts).astype(np.float32, copy=False)
    tests = [part.astype(np.float32, copy=False) for part in test_parts]
    return summary, train, tests, names, verified, sample_records

def _lossless_exact_tile_baseline(test_parts, names):
    payloads = []
    combined = []
    for name, values in zip(names, test_parts):
        raw = np.ascontiguousarray(values, dtype="<f4").tobytes()
        payloads.append(TensorPayload(name, "F32", tuple(values.shape), raw, 4))
        combined.append(values)
    encoded = encode_tensors(payloads, atom_bytes=128, compression_level=6)
    restored = decode_tensors(encoded.data)
    for item in payloads:
        if restored[item.name].raw != item.raw:
            raise ValueError(f"lossless exact atom roundtrip failed for {item.name}")
    total_values = sum(values.size for values in combined)
    return {
        "archive_bytes": len(encoded.data),
        "unique_exact_tile_atoms": encoded.stats["unique_atoms"],
        "tile_references": encoded.stats["references"],
        "exact_roundtrip": True,
        "source_float32_bytes": total_values * 4,
        "compression_ratio_vs_fp32": encoded.stats["compression_ratio"],
    }


def _assert_wide_atom_id_roundtrip() -> dict:
    """Prove IDs above 255 survive NCBAF3 write/open/decode without truncation."""
    import tempfile

    atoms = tuple(
        (float(index + 1),) + (0.0,) * 31
        for index in range(1024)
    )
    codes = TensorCodes(
        shape=(32,),
        terms=1,
        atom_ids=(1023,),
        coefficients=(0.5,),
        residual_scales=(0.0,),
        residual_counts=(0,),
        residual_positions=(),
        residual_values=b"",
    )
    with tempfile.TemporaryDirectory(prefix="ncaf3-idwidth-") as temp:
        archive_path = Path(temp) / "atom-id-width.ncaf3"
        write_lazy_archive(
            ModelAtomPack(atom_dim=32, atoms=atoms, tensors={"wide-id-test": codes}),
            archive_path,
            compression_level=1,
        )
        reader = LazyModelAtomArchive.open(archive_path)
        decoded = reader.decode("wide-id-test")
        if reader.header["atom_id_width"] != 2:
            raise ValueError("NCBAF3 did not choose a 16-bit atom ID width")
        if decoded[0] != 512.0 or any(value != 0.0 for value in decoded[1:]):
            raise ValueError("atom ID 1023 did not roundtrip exactly")
    return {
        "passed": True,
        "dictionary_atoms": 1024,
        "max_atom_id": 1023,
        "id_width_bytes": 2,
        "decoded_first_value": 512.0,
    }


def run(artifact: Path, output: Path, archive_dir: Path,
        samples_per_expert: int = 1500, atom_count: int = 128,
        seed: int = 20261225, atom_counts: tuple[int, ...] | None = None,
        terms_values: tuple[int, ...] | None = None,
        residual_keeps: tuple[int, ...] | None = None,
        residual_modes: tuple[str, ...] | None = None,
        adaptive_target_rmse: float = 0.06,
        adaptive_target_rmses: tuple[float, ...] | None = None,
        projection_probes: int = 0,
        sample_rows_per_expert: int | None = None) -> dict:
    summary, train, tests, names, verified, sample_records = _load_holdout(
        artifact, samples_per_expert, seed, sample_rows_per_expert
    )
    if len(tests) != 20 or len(verified) != 20:
        raise ValueError("expected exactly 20 verified expert tensors")

    wide_id_test = _assert_wide_atom_id_roundtrip()
    if atom_counts is None:
        requested_atom_counts = (atom_count,)
    else:
        requested_atom_counts = tuple(atom_counts)
        if not requested_atom_counts or any(value < 1 for value in requested_atom_counts):
            raise ValueError("atom_counts must contain positive integers")

    target_values = tuple(adaptive_target_rmses or (adaptive_target_rmse,))
    if (not target_values or any(not 0.0 < value < 1.0 for value in target_values)
            or len(set(target_values)) != len(target_values)):
        raise ValueError("adaptive target RMSE values must be unique numbers between 0 and 1")
    requested_modes = tuple(residual_modes or ("sparse_int8",))
    if (not requested_modes
            or any(mode not in ("sparse_int8", "dense_int4", "adaptive_int4") for mode in requested_modes)
            or len(set(requested_modes)) != len(requested_modes)):
        raise ValueError("residual_modes must be unique values from sparse_int8,dense_int4")

    legacy_default = (
        atom_counts is None and terms_values is None and residual_keeps is None
    )
    if legacy_default:
        sparse_pairs = CONFIGS
        requested_terms = tuple(sorted({terms for terms, _ in CONFIGS}))
        requested_keeps = tuple(sorted({keep for _, keep in CONFIGS}))
    else:
        requested_terms = tuple(terms_values or (1, 2, 3))
        requested_keeps = tuple(residual_keeps or (8, 16, 24, 32))
        if not requested_terms or any(value < 1 for value in requested_terms):
            raise ValueError("terms must contain positive integers")
        if not requested_keeps or any(value < 0 or value > 32 for value in requested_keeps):
            raise ValueError("residual_keeps must be between 0 and atom_dim=32")
        sparse_pairs = tuple(
            (terms, residual_keep)
            for terms in requested_terms
            for residual_keep in requested_keeps
        )

    config_specs = []
    for mode in requested_modes:
        if mode == "sparse_int8":
            config_specs.extend(
                (mode, terms, residual_keep, None) for terms, residual_keep in sparse_pairs
            )
        elif mode == "dense_int4":
            config_specs.extend((mode, terms, None, None) for terms in requested_terms)
        else:
            config_specs.extend(
                (mode, terms, None, target)
                for target in target_values
                for terms in requested_terms
            )

    all_test = np.concatenate(tests, axis=0)
    sample_tiles = int(len(all_test))
    sample_values = int(all_test.size)
    source_fp32_bytes = sample_values * 4
    fp32_compressed_bytes = len(zlib.compress(
        np.ascontiguousarray(all_test, dtype="<f4").tobytes(), 6
    ))
    # Kimi atlas records show one 32-value MXFP4 group per tile. Packed nibbles
    # use 16 bytes; one U8 scale byte per group remains an estimate.
    mxfp4_packed_bytes = sample_values // 2
    mxfp4_scale_bytes_u8_estimate = sample_values // 32
    mxfp4_total_bytes_estimate = mxfp4_packed_bytes + mxfp4_scale_bytes_u8_estimate

    exact_baseline = _lossless_exact_tile_baseline(tests, names)
    archive_dir.mkdir(parents=True, exist_ok=True)
    configurations = []
    dictionary_results = []

    for requested_atoms in requested_atom_counts:
        fit_started = time.perf_counter()
        centers = fit_spherical_kmeans(
            train, atom_count=requested_atoms, iterations=6, seed=seed
        )
        atom_bank_tuple, _ = canonicalize_atoms(centers)
        fit_seconds = time.perf_counter() - fit_started
        atom_bank = np.asarray(atom_bank_tuple, dtype=np.float32)
        if len(atom_bank) != requested_atoms or atom_bank.shape[1] != 32:
            raise ValueError(
                f"requested {requested_atoms} atoms but obtained "
                f"{len(atom_bank)} unique FP16 canonical atoms"
            )
        dictionary_results.append({
            "requested_atoms": requested_atoms,
            "unique_canonical_atoms": len(atom_bank_tuple),
            "fit_seconds": fit_seconds,
            "id_width_bytes": 1 if len(atom_bank_tuple) <= 256 else 2,
        })

        for residual_mode, terms, residual_keep, adaptive_target in config_specs:
            tensor_codes = {}
            max_atom_id = 0
            for name, values in zip(names, tests):
                codes = (
                    _encode_adaptive_int4(values, atom_bank, terms, adaptive_target)
                    if residual_mode == "adaptive_int4"
                    else _encode_numpy(values, atom_bank, terms, residual_keep, residual_mode)
                )
                if codes.atom_ids:
                    max_atom_id = max(max_atom_id, max(codes.atom_ids))
                tensor_codes[name] = codes

            model_pack = ModelAtomPack(
                atom_dim=32,
                atoms=atom_bank_tuple,
                tensors=tensor_codes,
            )
            archive_suffix = (
                f"r{residual_keep}" if residual_mode == "sparse_int8"
                else ("dense_int4" if residual_mode == "dense_int4"
                      else f"adaptive_int4_e{adaptive_target:.3f}")
            )
            archive_path = archive_dir / (
                f"ncaf3_a{requested_atoms}_t{terms}_{archive_suffix}.ncaf3"
            )
            # Run all dictionary/coefficient precision combinations through the
            # actual NCBAF3 writer and lazy decoder; report whole archive bytes.
            precision_pairs = (
                ("fp16", "fp16"), ("int8", "int8"),
                ("int6", "int6"), ("int4", "int4"),
                ("int4", "fp16"), ("fp16", "int4"),
            )
            quantized_archive_summaries = []
            for dict_precision, coeff_precision in precision_pairs:
                qpath = archive_dir / (
                    f"ncaf3_a{requested_atoms}_t{terms}_{archive_suffix}_"
                    f"d{dict_precision}_c{coeff_precision}.ncaf3"
                )
                qsummary = write_lazy_archive(
                    model_pack, qpath, compression_level=6,
                    dictionary_precision=dict_precision,
                    coefficient_precision=coeff_precision,
                )
                qreader = LazyModelAtomArchive.open(qpath)
                q_sse = 0.0
                q_signal = 0.0
                for tensor_name, original in zip(names, tests):
                    qdecoded = np.asarray(qreader.decode(tensor_name), dtype=np.float32).reshape(original.shape)
                    qerr = original.astype(np.float64) - qdecoded.astype(np.float64)
                    q_sse += float(np.sum(qerr * qerr))
                    q_signal += float(np.sum(original.astype(np.float64) ** 2))
                qsummary["relative_rmse_holdout"] = math.sqrt(q_sse / max(q_signal, 1e-30))
                qsummary["archive_bytes_actual"] = qpath.stat().st_size
                qsummary["ratio_vs_decoded_fp32"] = source_fp32_bytes / qpath.stat().st_size
                qsummary["dictionary_precision"] = dict_precision
                qsummary["coefficient_precision"] = coeff_precision
                quantized_archive_summaries.append(qsummary)
            write_summary = write_lazy_archive(
                model_pack, archive_path, compression_level=6
            )

            open_started = time.perf_counter()
            reader = LazyModelAtomArchive.open(archive_path)
            open_seconds = time.perf_counter() - open_started
            if reader.header["atom_id_width"] != (1 if requested_atoms <= 256 else 2):
                raise ValueError("NCBAF3 archive atom ID width does not match dictionary size")
            if max_atom_id >= requested_atoms:
                raise ValueError("encoder produced an atom ID outside the dictionary")

            reconstruction_sse = 0.0
            signal_sse = 0.0
            maximum_error = 0.0
            adaptive_tile_relative_errors = []
            reconstructed_parts = [] if projection_probes else None
            decode_started = time.perf_counter()
            for name, original in zip(names, tests):
                reconstructed = np.asarray(
                    reader.decode(name), dtype=np.float32
                ).reshape(original.shape)
                if reconstructed_parts is not None:
                    reconstructed_parts.append(reconstructed)
                error = original.astype(np.float64) - reconstructed.astype(np.float64)
                reconstruction_sse += float(np.sum(error * error))
                signal_sse += float(np.sum(original.astype(np.float64) ** 2))
                maximum_error = max(maximum_error, float(np.max(np.abs(error))))
                if residual_mode == "adaptive_int4":
                    tile_signal = np.sum(original.astype(np.float64) ** 2, axis=1)
                    tile_sse = np.sum(error ** 2, axis=1)
                    adaptive_tile_relative_errors.extend(
                        np.sqrt(tile_sse / np.maximum(tile_signal, 1e-30)).tolist()
                    )
            decode_all_seconds = time.perf_counter() - decode_started
            relative_rmse = math.sqrt(
                reconstruction_sse / max(signal_sse, 1e-30)
            )
            projection_metrics = (
                _activation_projection_probe_metrics(tests, reconstructed_parts, projection_probes, seed, input_dim=3584)
                if reconstructed_parts is not None else None
            )

            selected = names[:3]
            selected_started = time.perf_counter()
            selected_decompressed = 0
            for name in selected:
                reader.decode(name)
                selected_decompressed += reader.records[name]["raw_bytes"]
            selected_decode_seconds = time.perf_counter() - selected_started
            selected_compressed_bytes = (
                reader.header["dictionary_compressed_bytes"]
                + sum(reader.records[name]["compressed_bytes"] for name in selected)
            )

            cache = BoundedTensorBuffer(64 * 1024 * 1024)
            cache_started = time.perf_counter()
            first = reader.load_tensor(selected[0], cache)
            reads_after_first = reader.tensor_chunk_reads
            second = reader.load_tensor(selected[0], cache)
            cache_seconds = time.perf_counter() - cache_started
            if first != second or reader.tensor_chunk_reads != reads_after_first:
                raise ValueError("LRU cache did not reuse the reconstructed tensor")

            archive_bytes = archive_path.stat().st_size
            adaptive_counts = [
                count
                for codes in tensor_codes.values()
                for count in codes.residual_counts
            ] if residual_mode == "adaptive_int4" else []
            adaptive_dense_tiles = sum(count == 255 for count in adaptive_counts)
            adaptive_sparse_tiles = sum(count != 255 for count in adaptive_counts)
            adaptive_sparse_positions = sum(
                count for count in adaptive_counts if count != 255
            )
            adaptive_target_met_tiles = sum(
                value <= adaptive_target for value in adaptive_tile_relative_errors
            ) if residual_mode == "adaptive_int4" else None
            configurations.append({
                "requested_dictionary_atoms": requested_atoms,
                "global_dictionary_atoms": len(reader.atoms),
                "atom_id_width_bytes": reader.header["atom_id_width"],
                "max_atom_id_used": max_atom_id,
                "terms_per_tile": terms,
                "residual_mode": residual_mode,
                "adaptive_target_rmse": adaptive_target if residual_mode == "adaptive_int4" else None,
                "adaptive_sparse_tiles": adaptive_sparse_tiles if residual_mode == "adaptive_int4" else None,
                "adaptive_dense_tiles": adaptive_dense_tiles if residual_mode == "adaptive_int4" else None,
                "adaptive_sparse_positions": adaptive_sparse_positions if residual_mode == "adaptive_int4" else None,
                "adaptive_target_met_tiles": adaptive_target_met_tiles,
                "adaptive_target_missed_tiles": (
                    len(adaptive_tile_relative_errors) - adaptive_target_met_tiles
                    if residual_mode == "adaptive_int4" else None
                ),
                "adaptive_worst_tile_relative_rmse": (
                    max(adaptive_tile_relative_errors) if adaptive_tile_relative_errors else None
                ),
                "residual_keep": residual_keep,
                "activation_projection_probe_metrics": projection_metrics,
                "archive_bytes": archive_bytes,
                "bits_per_weight": archive_bytes * 8.0 / sample_values,
                "ratio_vs_decoded_fp32": source_fp32_bytes / archive_bytes,
                "ratio_vs_estimated_mxfp4": mxfp4_total_bytes_estimate / archive_bytes,
                "relative_rmse": relative_rmse,
                "max_abs_error": maximum_error,
                "open_dictionary_seconds": open_seconds,
                "decode_all_20_tensor_seconds": decode_all_seconds,
                "decode_selected_3_tensor_seconds": selected_decode_seconds,
                "selected_3_compressed_bytes_read_including_dictionary": selected_compressed_bytes,
                "selected_3_decompressed_chunk_bytes": selected_decompressed,
                "selected_tensor_chunks_read": len(selected),
                "cache_repeat_seconds": cache_seconds,
                "cache_stats": cache.stats(),
                "writer_summary": write_summary,
                "quantized_archive_precision_sweep": quantized_archive_summaries,
                "archive_path": str(archive_path),
            })

    report = {
        "status": "COMPLETED_REAL_KIMI_EXPERT_HOLDOUT_NCAF3_BENCHMARK",
        "source_model": summary["source_model"],
        "source_revision": summary["source_revision"],
        "layer": summary["layer"],
        "projection": summary["projection"],
        "verified_source_tensor_sha256": len(verified),
        "source_tensor_count": len(verified),
        "source_full_weights_values_20_experts": int(summary["total_decoded_values"]),
        "source_full_weights_bytes_fp32_20_experts": int(summary["total_decoded_bytes"]),
        "sample_train_tiles": int(len(train)),
        "sample_holdout_tiles": sample_tiles,
        "sample_holdout_values": sample_values,
        "sample_holdout_float32_bytes": source_fp32_bytes,
        "sample_holdout_float32_zlib_bytes": fp32_compressed_bytes,
        "sample_holdout_exact_lossless_atom": exact_baseline,
        "sample_holdout_mxfp4_packed_bytes": mxfp4_packed_bytes,
        "sample_holdout_mxfp4_scale_bytes_u8_estimate": mxfp4_scale_bytes_u8_estimate,
        "sample_holdout_mxfp4_total_bytes_estimate": mxfp4_total_bytes_estimate,
        "dictionary_training_tiles": int(len(train)),
        "dictionary_results": dictionary_results,
        "wide_atom_id_roundtrip_test": wide_id_test,
        "requested_atom_counts": list(requested_atom_counts),
        "terms_tested": sorted({terms for _, terms, _, _ in config_specs}),
        "residual_modes_tested": list(requested_modes),
        "residual_keeps_tested": sorted({
            residual for mode, _, residual, _ in config_specs
            if mode == "sparse_int8" and residual is not None
        }),
        "adaptive_target_rmses_tested": list(target_values) if "adaptive_int4" in requested_modes else [],
        "sample_split_seed": seed,
        "samples_per_expert_for_train_and_holdout": samples_per_expert,
        "sample_rows_per_expert_for_train_and_holdout": sample_rows_per_expert,
        "w1_projection_input_dim": 3584 if sample_rows_per_expert is not None else None,
        "projection_probe_scope": "sampled complete Kimi W1 rows with seeded synthetic activations" if projection_probes and sample_rows_per_expert is not None else ("32-value tile operator only" if projection_probes else None),
        "source_records": sample_records,
        "ncaf3_configurations": configurations,
        "caveats": [
            "Only the requested sample count of training and holdout tiles per expert was sampled from Layer 1 W1 experts 0-19.",
            "The 20 expert tensors are not the complete Kimi checkpoint.",
            "MXFP4 comparison estimates one U8 scale byte per 32-value group; packed nibble bytes are exact from the format.",
            "Relative RMSE measures tensor weights, not model logits, perplexity, or task quality.",
            "Activation projection probes reassemble complete sampled Kimi W1 rows and apply seeded synthetic activations at the full 3584-value input width; they are not captured model hidden states or end-to-end transformer inference.",
            "Dense INT4 uses symmetric signed residual codes in [-7, +7]; -8 is reserved.",
            "Adaptive INT4 reports per-tile sparse/dense selection counts and target-hit coverage for each tested threshold.",
            "No Kimi inference, model-level quality test, NeuroCore parameter update, or distillation was run.",
            "No 10,000x or lossless compression guarantee is implied by this sample experiment.",
        ],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return report


def _parse_csv_ints(value: str) -> tuple[int, ...]:
    try:
        values = tuple(int(part.strip()) for part in value.split(",") if part.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected comma-separated integers") from exc
    if not values:
        raise argparse.ArgumentTypeError("at least one integer is required")
    return values


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts/kimi-ncaf3-benchmark.json"))
    parser.add_argument("--archive-dir", type=Path, default=Path("artifacts/kimi-ncaf3-holdout"))
    parser.add_argument("--samples-per-expert", type=int, default=1500)
    parser.add_argument("--atom-count", type=int, default=128,
                        help="legacy single dictionary size when --atom-counts is omitted")
    parser.add_argument("--atom-counts", type=_parse_csv_ints, default=None,
                        help="comma-separated global dictionary sizes")
    parser.add_argument("--terms", type=_parse_csv_ints, default=None,
                        help="comma-separated atom terms per tile")
    parser.add_argument("--residual-keeps", type=_parse_csv_ints, default=None,
                        help="comma-separated sparse residual budgets (0..32)")
    parser.add_argument("--residual-modes", type=lambda value: tuple(
        part.strip() for part in value.split(",") if part.strip()
    ), default=None, help="comma-separated residual modes: sparse_int8,dense_int4,adaptive_int4")
    parser.add_argument("--adaptive-target-rmse", type=float, default=0.06,
                        help="single adaptive INT4 per-tile relative error target")
    parser.add_argument("--adaptive-target-rmses", type=lambda value: tuple(
        float(part.strip()) for part in value.split(",") if part.strip()
    ), default=None, help="comma-separated adaptive INT4 per-tile relative error targets")
    parser.add_argument("--projection-probes", type=int, default=0,
                        help="per-distribution synthetic full-W1-input activation probes; 0 disables projection sensitivity checks")
    parser.add_argument("--sample-rows-per-expert", type=int, default=None,
                        help="sample complete 3584-wide W1 rows per expert for matrix-level projection probes")
    parser.add_argument("--seed", type=int, default=20261225)
    args = parser.parse_args()
    result = run(
        args.artifact, args.output, args.archive_dir,
        args.samples_per_expert, args.atom_count, args.seed,
        atom_counts=args.atom_counts,
        terms_values=args.terms,
        residual_keeps=args.residual_keeps,
        residual_modes=args.residual_modes,
        adaptive_target_rmse=args.adaptive_target_rmse,
        adaptive_target_rmses=args.adaptive_target_rmses,
        projection_probes=args.projection_probes,
        sample_rows_per_expert=args.sample_rows_per_expert,
    )
    print(json.dumps({
        "status": result["status"],
        "sample_holdout_values": result["sample_holdout_values"],
        "sample_holdout_mxfp4_total_bytes_estimate": result["sample_holdout_mxfp4_total_bytes_estimate"],
        "dictionary_results": result["dictionary_results"],
        "wide_atom_id_roundtrip_test": result["wide_atom_id_roundtrip_test"],
        "ncaf3_configurations": result["ncaf3_configurations"],
        "report": str(args.output),
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
