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


def _encode_numpy(values: np.ndarray, atoms: np.ndarray, terms: int,
                  residual_keep: int) -> TensorCodes:
    rows, atom_dim = values.shape
    atom_norms = np.sum(atoms * atoms, axis=1)
    ids_parts, coefficient_parts = [], []
    scale_parts, count_parts = [], []
    position_parts, residual_parts = [], []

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

        if residual_keep:
            positions = np.argsort(np.abs(residual), axis=1)[:, -residual_keep:]
            selected_values = np.take_along_axis(residual, positions, axis=1)
            max_abs = np.max(np.abs(selected_values), axis=1)
            scales = (max_abs / 127.0).astype(np.float16).astype(np.float32)
            scales[(max_abs > 0) & (scales == 0)] = np.float32(5.960464477539063e-08)
            quantized = np.zeros_like(selected_values, dtype=np.int8)
            nonzero = scales > 0
            quantized[nonzero] = np.clip(
                np.rint(selected_values[nonzero] / scales[nonzero, None]),
                -127, 127
            ).astype(np.int8)
            for row in range(len(block)):
                present = quantized[row] != 0
                position_parts.append(positions[row, present].astype(np.uint8))
                residual_parts.append(quantized[row, present].view(np.uint8))
            counts = np.count_nonzero(quantized, axis=1).astype(np.uint8)
        else:
            scales = np.zeros(len(block), dtype=np.float32)
            counts = np.zeros(len(block), dtype=np.uint8)

        ids_parts.append(np.stack(ids, axis=1))
        coefficient_parts.append(np.stack(coefficients, axis=1))
        scale_parts.append(scales.astype(np.float16))
        count_parts.append(counts)

    ids_array = np.concatenate(ids_parts).reshape(-1)
    coefficient_array = np.concatenate(coefficient_parts).reshape(-1)
    scale_array = np.concatenate(scale_parts)
    count_array = np.concatenate(count_parts)
    position_array = np.concatenate(position_parts) if position_parts else np.empty(0, dtype=np.uint8)
    residual_array = np.concatenate(residual_parts) if residual_parts else np.empty(0, dtype=np.uint8)

    return TensorCodes(
        shape=(rows, atom_dim),
        terms=terms,
        atom_ids=tuple(int(v) for v in ids_array),
        coefficients=tuple(float(v) for v in coefficient_array),
        residual_scales=tuple(float(v) for v in scale_array),
        residual_counts=tuple(int(v) for v in count_array),
        residual_positions=tuple(int(v) for v in position_array),
        residual_values=position_array.tobytes()[:0] + residual_array.tobytes(),
    )


def _load_holdout(artifact: Path, samples_per_expert: int, seed: int):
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
                "sample_train_tiles": samples_per_expert,
                "sample_holdout_tiles": samples_per_expert,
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
        residual_keeps: tuple[int, ...] | None = None) -> dict:
    summary, train, tests, names, verified, sample_records = _load_holdout(
        artifact, samples_per_expert, seed
    )
    if len(tests) != 20 or len(verified) != 20:
        raise ValueError("expected exactly 20 verified expert tensors")

    wide_id_test = _assert_wide_atom_id_roundtrip()
    if atom_counts is None:
        requested_atom_counts = (atom_count,)
        config_pairs = CONFIGS
    else:
        requested_atom_counts = tuple(atom_counts)
        terms_values = tuple(terms_values or (1, 2, 3))
        residual_keeps = tuple(residual_keeps or (8, 16, 24, 32))
        if not requested_atom_counts or any(value < 1 for value in requested_atom_counts):
            raise ValueError("atom_counts must contain positive integers")
        if not terms_values or any(value < 1 for value in terms_values):
            raise ValueError("terms must contain positive integers")
        if not residual_keeps or any(value < 0 or value > 32 for value in residual_keeps):
            raise ValueError("residual_keeps must be between 0 and atom_dim=32")
        config_pairs = tuple(
            (terms, residual_keep)
            for terms in terms_values
            for residual_keep in residual_keeps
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

        for terms, residual_keep in config_pairs:
            tensor_codes = {}
            max_atom_id = 0
            for name, values in zip(names, tests):
                codes = _encode_numpy(values, atom_bank, terms, residual_keep)
                if codes.atom_ids:
                    max_atom_id = max(max_atom_id, max(codes.atom_ids))
                tensor_codes[name] = codes

            model_pack = ModelAtomPack(
                atom_dim=32,
                atoms=atom_bank_tuple,
                tensors=tensor_codes,
            )
            archive_path = archive_dir / (
                f"ncaf3_a{requested_atoms}_t{terms}_r{residual_keep}.ncaf3"
            )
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
            decode_started = time.perf_counter()
            for name, original in zip(names, tests):
                reconstructed = np.asarray(
                    reader.decode(name), dtype=np.float32
                ).reshape(original.shape)
                error = original.astype(np.float64) - reconstructed.astype(np.float64)
                reconstruction_sse += float(np.sum(error * error))
                signal_sse += float(np.sum(original.astype(np.float64) ** 2))
                maximum_error = max(maximum_error, float(np.max(np.abs(error))))
            decode_all_seconds = time.perf_counter() - decode_started
            relative_rmse = math.sqrt(
                reconstruction_sse / max(signal_sse, 1e-30)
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
            configurations.append({
                "requested_dictionary_atoms": requested_atoms,
                "global_dictionary_atoms": len(reader.atoms),
                "atom_id_width_bytes": reader.header["atom_id_width"],
                "max_atom_id_used": max_atom_id,
                "terms_per_tile": terms,
                "residual_keep": residual_keep,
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
        "terms_tested": sorted({terms for terms, _ in config_pairs}),
        "residual_keeps_tested": sorted({residual for _, residual in config_pairs}),
        "sample_split_seed": seed,
        "samples_per_expert_for_train_and_holdout": samples_per_expert,
        "source_records": sample_records,
        "ncaf3_configurations": configurations,
        "caveats": [
            "Only the requested sample count of training and holdout tiles per expert was sampled from Layer 1 W1 experts 0-19.",
            "The 20 expert tensors are not the complete Kimi checkpoint.",
            "MXFP4 comparison estimates one U8 scale byte per 32-value group; packed nibble bytes are exact from the format.",
            "Relative RMSE measures tensor weights, not model logits, perplexity, or task quality.",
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
    parser.add_argument("--seed", type=int, default=20261225)
    args = parser.parse_args()
    result = run(
        args.artifact, args.output, args.archive_dir,
        args.samples_per_expert, args.atom_count, args.seed,
        atom_counts=args.atom_counts,
        terms_values=args.terms,
        residual_keeps=args.residual_keeps,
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
