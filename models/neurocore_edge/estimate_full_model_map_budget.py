#!/usr/bin/env python3
"""Budget arithmetic for NeuroCore full-model canonical atom archives.

This is an accounting tool, not a compression claim. It quantifies the
reference-stream pressure before coefficients, residuals and tensor metadata.
All byte targets use decimal GB, with the GiB equivalent reported separately.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def estimate_budget(
    parameter_count: int,
    source_payload_bytes: int,
    tensor_count: int,
    *,
    atom_dim: int = 32,
    atom_count: int = 256,
    terms: int = 1,
    manifest_bytes: int = 0,
    hard_cap_bytes: int = 1_000_000_000,
    compression_target: int = 10_000,
) -> dict:
    values = {
        "parameter_count": parameter_count,
        "source_payload_bytes": source_payload_bytes,
        "tensor_count": tensor_count,
        "atom_dim": atom_dim,
        "atom_count": atom_count,
        "terms": terms,
        "manifest_bytes": manifest_bytes,
        "hard_cap_bytes": hard_cap_bytes,
        "compression_target": compression_target,
    }
    for key, value in values.items():
        if type(value) is not int or value < 0:
            raise ValueError(f"{key} must be a nonnegative integer")
    if parameter_count < 1 or source_payload_bytes < 1 or tensor_count < 1:
        raise ValueError("model inventory counts and source bytes must be positive")
    if atom_dim < 1 or atom_count < 1 or terms < 1 or compression_target < 1:
        raise ValueError("atom_dim, atom_count, terms and compression_target must be positive")
    if hard_cap_bytes < 1:
        raise ValueError("hard_cap_bytes must be positive")

    tile_count = math.ceil(parameter_count / atom_dim)
    id_width = 1 if atom_count <= 256 else 2 if atom_count <= 65_536 else 4
    id_reference_bytes = tile_count * terms * id_width
    target_bytes = math.ceil(source_payload_bytes / compression_target)
    manifest_remaining_target = target_bytes - manifest_bytes
    manifest_remaining_cap = hard_cap_bytes - manifest_bytes

    def ratio(numerator: int, denominator: int) -> float:
        return numerator / denominator if denominator else 0.0

    target_bytes_per_tile = target_bytes / tile_count
    cap_bytes_per_tile = hard_cap_bytes / tile_count
    return {
        "status": "BUDGET_ESTIMATE_NOT_COMPRESSION_RESULT",
        "inventory": {
            "parameter_values": parameter_count,
            "tensor_count": tensor_count,
            "source_indexed_payload_bytes": source_payload_bytes,
            "source_indexed_payload_GB_decimal": source_payload_bytes / 1e9,
            "source_indexed_payload_GiB": source_payload_bytes / (1024 ** 3),
            "manifest_compressed_bytes": manifest_bytes,
        },
        "targets": {
            "compression_ratio_target": compression_target,
            "target_archive_bytes": target_bytes,
            "target_archive_MB_decimal": target_bytes / 1e6,
            "hard_cap_bytes": hard_cap_bytes,
            "hard_cap_GB_decimal": hard_cap_bytes / 1e9,
            "hard_cap_GiB": hard_cap_bytes / (1024 ** 3),
            "effective_ratio_at_hard_cap": ratio(source_payload_bytes, hard_cap_bytes),
            "manifest_share_of_target_percent": ratio(manifest_bytes, target_bytes) * 100,
            "bytes_left_after_manifest_for_10k_target": manifest_remaining_target,
            "bytes_left_after_manifest_for_hard_cap": manifest_remaining_cap,
            "target_infeasible_for_manifest_alone": manifest_remaining_target < 0,
        },
        "tile_reference_pressure": {
            "atom_dim_values_per_tile": atom_dim,
            "tile_count": tile_count,
            "dictionary_atom_count": atom_count,
            "atom_id_width_bytes": id_width,
            "terms_per_tile": terms,
            "atom_id_stream_bytes_before_secondary_compression": id_reference_bytes,
            "atom_id_stream_GB_decimal": id_reference_bytes / 1e9,
            "id_stream_to_10k_target_factor": ratio(id_reference_bytes, target_bytes),
            "id_stream_to_1GB_cap_factor": ratio(id_reference_bytes, hard_cap_bytes),
            "10k_target_bytes_per_tile": target_bytes_per_tile,
            "1GB_cap_bytes_per_tile": cap_bytes_per_tile,
            "10k_target_bits_per_tile": target_bytes_per_tile * 8,
            "1GB_cap_bits_per_tile": cap_bytes_per_tile * 8,
            "note": (
                "ID stream excludes dictionary, coefficients, residuals, metadata and "
                "runtime indexes. It is a pressure estimate before secondary entropy or "
                "block-pattern coding, not a lower bound on a separately compressed stream."
            ),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parameters", type=int, required=True)
    parser.add_argument("--source-bytes", type=int, required=True)
    parser.add_argument("--tensor-count", type=int, required=True)
    parser.add_argument("--atom-dim", type=int, default=32)
    parser.add_argument("--atom-count", type=int, default=256)
    parser.add_argument("--terms", type=int, default=1)
    parser.add_argument("--manifest-bytes", type=int, default=0)
    parser.add_argument("--hard-cap-bytes", type=int, default=1_000_000_000)
    parser.add_argument("--compression-target", type=int, default=10_000)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    report = estimate_budget(
        args.parameters,
        args.source_bytes,
        args.tensor_count,
        atom_dim=args.atom_dim,
        atom_count=args.atom_count,
        terms=args.terms,
        manifest_bytes=args.manifest_bytes,
        hard_cap_bytes=args.hard_cap_bytes,
        compression_target=args.compression_target,
    )
    serialized = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized, encoding="utf-8")
    print(serialized, end="")


if __name__ == "__main__":
    main()
