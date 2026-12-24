#!/usr/bin/env python3
"""Decode one explicitly selected Kimi MXFP4 routed-expert tensor from Safetensors.

The decoder follows compressed-tensors MXFP4 packing: two E2M1 values per U8
byte (low nibble first), plus one E8M0 U8 scale per group of 32 values.
It streams one matrix row at a time and never loads the complete tensor.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import struct
from pathlib import Path
from typing import Any

from open_model_weight_reader import _parse_safetensors_header, _shape_numel

E2M1_MAGNITUDES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
PACKED_SUFFIX = ".weight_packed"
SCALE_SUFFIX = ".weight_scale"
EXPECTED_FORMAT = "mxfp4-pack-quantized"
GROUP_SIZE = 32
MAX_F32 = 3.4028234663852886e38


def decode_e2m1_nibble(code: int) -> float:
    if isinstance(code, bool) or not isinstance(code, int) or not 0 <= code <= 15:
        raise ValueError("E2M1 code must be a 4-bit integer")
    value = E2M1_MAGNITUDES[code & 0x07]
    return -value if code & 0x08 else value


def decode_e8m0_scale(code: int) -> float:
    if isinstance(code, bool) or not isinstance(code, int) or not 0 <= code <= 255:
        raise ValueError("E8M0 scale must be a U8 value")
    if code == 255:
        raise ValueError("E8M0 code 255 is reserved for NaN; refusing silent corruption")
    return math.ldexp(1.0, code - 127)


def decode_mxfp4_group(packed_16_bytes: bytes, scale_code: int) -> tuple[float, ...]:
    """Decode exactly 32 values from 16 packed bytes and one E8M0 scale."""
    if len(packed_16_bytes) != 16:
        raise ValueError("one MXFP4 group requires exactly 16 packed bytes")
    scale = decode_e8m0_scale(scale_code)
    values = []
    for byte in packed_16_bytes:
        values.append(decode_e2m1_nibble(byte & 0x0F) * scale)
        values.append(decode_e2m1_nibble((byte >> 4) & 0x0F) * scale)
    if any(not math.isfinite(value) or abs(value) > MAX_F32 for value in values):
        raise ValueError("decoded MXFP4 value cannot be represented as finite float32")
    return tuple(values)


def _read_tensor(path: Path, key: str) -> tuple[dict[str, Any], int, int, int]:
    path = Path(path)
    with path.open("rb") as stream:
        header, data_start, data_size = _parse_safetensors_header(stream, path)
    metadata = header.get(key)
    if not isinstance(metadata, dict):
        raise KeyError(f"{path.name}: tensor not found: {key}")
    dtype = metadata.get("dtype")
    if dtype != "U8":
        raise ValueError(f"{path.name}:{key}: expected U8 storage, got {dtype!r}")
    shape = metadata.get("shape")
    _shape_numel(shape, key)
    if not isinstance(shape, list) or len(shape) < 2 or any(dim < 1 for dim in shape):
        raise ValueError(f"{path.name}:{key}: expected rank >= 2 and positive dimensions")
    offsets = metadata.get("data_offsets")
    if not isinstance(offsets, list) or len(offsets) != 2:
        raise ValueError(f"{path.name}:{key}: invalid data_offsets")
    start, end = offsets
    if any(isinstance(v, bool) or not isinstance(v, int) for v in offsets):
        raise ValueError(f"{path.name}:{key}: non-integer data_offsets")
    if start < 0 or end < start or end > data_size or end - start != _shape_numel(shape, key):
        raise ValueError(f"{path.name}:{key}: tensor byte range does not match its U8 shape")
    return {"shape": shape, "dtype": dtype}, data_start, start, end


def validate_kimi_mxfp4_config(config_path: Path) -> dict[str, Any]:
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    text_config = config.get("text_config") or {}
    if not isinstance(text_config, dict):
        raise ValueError("config.json text_config must be an object")
    qconfig = config.get("quantization_config") or text_config.get("quantization_config")
    config_scope = "root" if config.get("quantization_config") else "text_config"
    if not isinstance(qconfig, dict):
        raise ValueError("config.json has no quantization_config object")
    if qconfig.get("quant_method") != "compressed-tensors":
        raise ValueError("Kimi source config does not declare compressed-tensors")
    if qconfig.get("format") != EXPECTED_FORMAT:
        raise ValueError(f"expected {EXPECTED_FORMAT!r}, got {qconfig.get('format')!r}")
    groups = qconfig.get("config_groups")
    if not isinstance(groups, dict) or not groups:
        raise ValueError("quantization_config has no config_groups")
    matching = []
    for name, group in groups.items():
        if not isinstance(group, dict) or group.get("format") != EXPECTED_FORMAT:
            continue
        weights = group.get("weights") or {}
        if weights.get("num_bits") != 4 or weights.get("group_size") != GROUP_SIZE:
            raise ValueError(f"{name}: MXFP4 must declare 4 bits and group_size 32")
        if weights.get("scale_dtype") != "torch.uint8":
            raise ValueError(f"{name}: expected uint8 E8M0 scales")
        matching.append(name)
    if not matching:
        raise ValueError("no validated MXFP4 weight group found in config.json")
    return {
        "format": EXPECTED_FORMAT,
        "quant_method": "compressed-tensors",
        "group_size": GROUP_SIZE,
        "num_bits": 4,
        "scale_dtype": "torch.uint8",
        "validated_groups": matching,
        "config_scope": config_scope,
        "model_type": config.get("model_type"),
        "text_model_type": text_config.get("model_type"),
    }


def decode_safetensors_module(
    packed_path: Path,
    scale_path: Path,
    *,
    packed_key: str,
    scale_key: str,
    config_path: Path,
    output_path: Path,
    max_output_bytes: int = 2 * 1024**3,
) -> dict[str, Any]:
    """Stream-decode a named .weight_packed/.weight_scale pair to little-endian F32."""
    config_report = validate_kimi_mxfp4_config(config_path)
    if not packed_key.endswith(PACKED_SUFFIX):
        raise ValueError("packed_key must end with .weight_packed")
    expected_scale_key = packed_key[:-len(PACKED_SUFFIX)] + SCALE_SUFFIX
    if scale_key != expected_scale_key:
        raise ValueError(f"scale key must be paired tensor {expected_scale_key!r}")
    module_name = packed_key[:-len(PACKED_SUFFIX)]
    lowered = module_name.casefold()
    if "shared_expert" in lowered or not (
        ".experts." in lowered or "routed_expert" in lowered
    ):
        raise ValueError("only an explicitly named routed-expert tensor may be MXFP4-decoded")

    packed_meta, packed_data_start, packed_start, packed_end = _read_tensor(
        Path(packed_path), packed_key
    )
    scale_meta, scale_data_start, scale_start, scale_end = _read_tensor(
        Path(scale_path), scale_key
    )
    packed_shape = packed_meta["shape"]
    scale_shape = scale_meta["shape"]
    logical_columns = packed_shape[-1] * 2
    if logical_columns % GROUP_SIZE:
        raise ValueError("logical input width must be divisible by MXFP4 group size 32")
    expected_scale_shape = packed_shape[:-1] + [logical_columns // GROUP_SIZE]
    if scale_shape != expected_scale_shape:
        raise ValueError(
            f"scale shape {scale_shape} does not match expected {expected_scale_shape}"
        )
    rows = math.prod(packed_shape[:-1])
    packed_row_bytes = packed_shape[-1]
    scale_row_bytes = scale_shape[-1]
    expected_packed_bytes = rows * packed_row_bytes
    expected_scale_bytes = rows * scale_row_bytes
    if packed_end - packed_start != expected_packed_bytes:
        raise ValueError("packed tensor byte count mismatch")
    if scale_end - scale_start != expected_scale_bytes:
        raise ValueError("scale tensor byte count mismatch")
    logical_shape = packed_shape[:-1] + [logical_columns]
    decoded_bytes = rows * logical_columns * 4
    if decoded_bytes > max_output_bytes:
        raise ValueError(
            f"decoded output would be {decoded_bytes} bytes, above limit {max_output_bytes}; "
            "select a smaller tensor or explicitly raise --max-output-gib"
        )

    packed_digest, scale_digest, output_digest = hashlib.sha256(), hashlib.sha256(), hashlib.sha256()
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    written = 0
    try:
        with Path(packed_path).open("rb") as packed_stream, Path(scale_path).open("rb") as scale_stream, temporary.open("wb") as out:
            for row in range(rows):
                packed_stream.seek(packed_data_start + packed_start + row * packed_row_bytes)
                packed_row = packed_stream.read(packed_row_bytes)
                scale_stream.seek(scale_data_start + scale_start + row * scale_row_bytes)
                scale_row = scale_stream.read(scale_row_bytes)
                if len(packed_row) != packed_row_bytes or len(scale_row) != scale_row_bytes:
                    raise ValueError(f"truncated source tensor at row {row}")
                packed_digest.update(packed_row)
                scale_digest.update(scale_row)
                for group_index, scale_code in enumerate(scale_row):
                    begin = group_index * 16
                    values = decode_mxfp4_group(packed_row[begin:begin + 16], scale_code)
                    encoded = struct.pack("<32f", *values)
                    out.write(encoded)
                    output_digest.update(encoded)
                    written += len(encoded)
            out.flush()
            os.fsync(out.fileno())
        if written != decoded_bytes or temporary.stat().st_size != decoded_bytes:
            raise ValueError("decoded output length mismatch")
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)

    return {
        "status": "MXFP4_TENSOR_DECODED",
        "source_format": config_report,
        "packed_tensor": packed_key,
        "scale_tensor": scale_key,
        "source_shape_packed": packed_shape,
        "source_shape_scale": scale_shape,
        "decoded_shape": logical_shape,
        "decoded_dtype": "little-endian-float32",
        "group_size": GROUP_SIZE,
        "nibble_order": "low_nibble_then_high_nibble",
        "scale_encoding": "E8M0; scale=2**(byte-127); 255 rejected",
        "rows_streamed": rows,
        "decoded_bytes": written,
        "packed_sha256": packed_digest.hexdigest(),
        "scale_sha256": scale_digest.hexdigest(),
        "decoded_sha256": output_digest.hexdigest(),
        "output_file": str(destination),
        "safety": {
            "whole_tensor_materialized_in_ram": False,
            "source_shards_modified": False,
            "neurocore_parameters_modified": False,
            "weight_transfer_performed": False,
            "training_started": False,
        },
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packed-shard", type=Path, required=True)
    parser.add_argument("--scale-shard", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--packed-key", required=True)
    parser.add_argument("--scale-key", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-output-gib", type=float, default=2.0)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if not math.isfinite(args.max_output_gib) or args.max_output_gib <= 0:
        raise ValueError("--max-output-gib must be positive and finite")
    report = decode_safetensors_module(
        args.packed_shard, args.scale_shard, packed_key=args.packed_key,
        scale_key=args.scale_key, config_path=args.config, output_path=args.output,
        max_output_bytes=int(args.max_output_gib * 1024**3),
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
