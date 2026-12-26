#!/usr/bin/env python3
"""Stream-decode one pinned Kimi MXFP4 packed/scale tensor pair on demand.

Reads only the selected tensor payload ranges from the verified NCMAP locator,
decodes one matrix row at a time, and atomically writes little-endian F32.
This is a tensor materializer, not a Kimi transformer forward-pass runtime.
"""
from __future__ import annotations

import hashlib
import math
import os
import struct
import tempfile
from pathlib import Path
from typing import Iterator

from neurocore_kimi_ondemand_loader import KimiOnDemandTensorLoader

E2M1_MAGNITUDES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
GROUP_SIZE = 32
PACKED_SUFFIX = ".weight_packed"
SCALE_SUFFIX = ".weight_scale"
MAX_F32 = 3.4028234663852886e38


class OnDemandMXFP4Error(ValueError):
    """Invalid MXFP4 tensor pair or incomplete decoded output."""


def decode_e2m1_nibble(code: int) -> float:
    if type(code) is not int or not 0 <= code <= 15:
        raise OnDemandMXFP4Error("E2M1 code must be a 4-bit integer")
    magnitude = E2M1_MAGNITUDES[code & 0x07]
    return -magnitude if code & 0x08 else magnitude


def decode_e8m0_scale(code: int) -> float:
    if type(code) is not int or not 0 <= code <= 255:
        raise OnDemandMXFP4Error("E8M0 scale must be a U8 value")
    if code == 255:
        raise OnDemandMXFP4Error("E8M0 code 255 is reserved; refusing silent corruption")
    return math.ldexp(1.0, code - 127)


def decode_mxfp4_group(packed: bytes, scale_code: int) -> tuple[float, ...]:
    if len(packed) != 16:
        raise OnDemandMXFP4Error("one MXFP4 group requires exactly 16 packed bytes")
    scale = decode_e8m0_scale(scale_code)
    values = []
    for value in packed:
        values.append(decode_e2m1_nibble(value & 0x0F) * scale)
        values.append(decode_e2m1_nibble((value >> 4) & 0x0F) * scale)
    if any(not math.isfinite(x) or abs(x) > MAX_F32 for x in values):
        raise OnDemandMXFP4Error("decoded value is not finite float32")
    return tuple(values)


class _ByteStreamReader:
    """Exact-size reads from a chunk iterator, retaining over-read bytes."""

    def __init__(self, chunks: Iterator[bytes]):
        self.chunks = iter(chunks)
        self.pending = bytearray()
        self.finished = False

    def read_exact(self, count: int) -> bytes:
        if count < 0:
            raise ValueError("count cannot be negative")
        while len(self.pending) < count and not self.finished:
            try:
                block = next(self.chunks)
            except StopIteration:
                self.finished = True
                break
            if block:
                self.pending.extend(block)
        if len(self.pending) < count:
            raise OnDemandMXFP4Error(
                f"truncated tensor stream: needed {count} bytes, got {len(self.pending)}"
            )
        result = bytes(self.pending[:count])
        del self.pending[:count]
        return result

    def assert_eof(self) -> None:
        if self.pending:
            raise OnDemandMXFP4Error("tensor stream has unexpected trailing bytes")
        if not self.finished:
            try:
                extra = next(self.chunks)
            except StopIteration:
                self.finished = True
            else:
                if extra:
                    raise OnDemandMXFP4Error("tensor stream has unexpected trailing bytes")


def decode_tensor_pair_to_file(
    loader: KimiOnDemandTensorLoader,
    packed_tensor_name: str,
    scale_tensor_name: str,
    output_path: Path,
    *,
    max_output_bytes: int = 8 * 1024**3,
) -> dict:
    """Decode an MXFP4 matrix pair with streaming range reads and bounded row memory."""
    if not isinstance(loader, KimiOnDemandTensorLoader):
        raise TypeError("loader must be a KimiOnDemandTensorLoader")
    if not isinstance(packed_tensor_name, str) or not packed_tensor_name.endswith(PACKED_SUFFIX):
        raise OnDemandMXFP4Error("packed tensor key must end with .weight_packed")
    expected_scale_name = packed_tensor_name[:-len(PACKED_SUFFIX)] + SCALE_SUFFIX
    if scale_tensor_name != expected_scale_name:
        raise OnDemandMXFP4Error(f"scale tensor must be paired key {expected_scale_name!r}")
    packed = loader.catalog["tensors"].get(packed_tensor_name)
    scale = loader.catalog["tensors"].get(scale_tensor_name)
    if not isinstance(packed, dict) or not isinstance(scale, dict):
        raise OnDemandMXFP4Error("packed tensor or paired scale tensor is absent from map")
    if packed.get("storage_kind") != "mxfp4_packed" or scale.get("storage_kind") != "mxfp4_e8m0_scale":
        raise OnDemandMXFP4Error("map does not identify a validated MXFP4 packed/scale pair")
    if packed.get("dtype") != "U8" or scale.get("dtype") != "U8":
        raise OnDemandMXFP4Error("MXFP4 packed and E8M0 scale tensors must be stored as U8")
    if not packed_tensor_name.endswith(PACKED_SUFFIX) or not scale_tensor_name.endswith(SCALE_SUFFIX):
        raise OnDemandMXFP4Error("invalid MXFP4 suffix pairing")

    packed_shape = packed.get("shape")
    scale_shape = scale.get("shape")
    if (not isinstance(packed_shape, list) or len(packed_shape) < 2
            or any(type(x) is not int or x <= 0 for x in packed_shape)):
        raise OnDemandMXFP4Error("packed matrix shape must have rank >= 2 and positive dimensions")
    if (not isinstance(scale_shape, list) or any(type(x) is not int or x <= 0 for x in scale_shape)):
        raise OnDemandMXFP4Error("scale tensor shape must be positive")
    logical_columns = packed_shape[-1] * 2
    if logical_columns % GROUP_SIZE:
        raise OnDemandMXFP4Error("logical input width must be divisible by MXFP4 group size 32")
    expected_scale_shape = packed_shape[:-1] + [logical_columns // GROUP_SIZE]
    if scale_shape != expected_scale_shape:
        raise OnDemandMXFP4Error(
            f"scale shape {scale_shape} does not match expected {expected_scale_shape}"
        )

    rows = math.prod(packed_shape[:-1])
    packed_row_bytes = packed_shape[-1]
    scale_row_bytes = scale_shape[-1]
    expected_packed_bytes = rows * packed_row_bytes
    expected_scale_bytes = rows * scale_row_bytes
    if int(packed["payload_bytes"]) != expected_packed_bytes:
        raise OnDemandMXFP4Error("packed payload byte count does not match tensor shape")
    if int(scale["payload_bytes"]) != expected_scale_bytes:
        raise OnDemandMXFP4Error("scale payload byte count does not match tensor shape")
    decoded_bytes = rows * logical_columns * 4
    if type(max_output_bytes) is not int or max_output_bytes < 0 or decoded_bytes > max_output_bytes:
        raise OnDemandMXFP4Error(
            f"decoded output {decoded_bytes} exceeds configured limit {max_output_bytes}"
        )

    packed_reader = _ByteStreamReader(loader.iter_tensor_bytes(packed_tensor_name))
    scale_reader = _ByteStreamReader(loader.iter_tensor_bytes(scale_tensor_name))
    packed_digest, scale_digest, output_digest = hashlib.sha256(), hashlib.sha256(), hashlib.sha256()
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(
        prefix=destination.name + ".", suffix=".part", dir=str(destination.parent)
    )
    written = 0
    try:
        with os.fdopen(fd, "wb") as stream:
            for row in range(rows):
                packed_row = packed_reader.read_exact(packed_row_bytes)
                scale_row = scale_reader.read_exact(scale_row_bytes)
                packed_digest.update(packed_row)
                scale_digest.update(scale_row)
                for group_index, scale_code in enumerate(scale_row):
                    start = group_index * 16
                    values = decode_mxfp4_group(packed_row[start:start + 16], scale_code)
                    encoded = struct.pack("<32f", *values)
                    stream.write(encoded)
                    output_digest.update(encoded)
                    written += len(encoded)
            packed_reader.assert_eof()
            scale_reader.assert_eof()
            stream.flush()
            os.fsync(stream.fileno())
        if written != decoded_bytes or Path(temp_name).stat().st_size != decoded_bytes:
            raise OnDemandMXFP4Error("decoded output byte count mismatch")
        os.replace(temp_name, destination)
    except Exception:
        try:
            os.unlink(temp_name)
        except FileNotFoundError:
            pass
        raise

    return {
        "status": "PASS_ON_DEMAND_MXFP4_TENSOR_DECODE",
        "packed_tensor": packed_tensor_name,
        "scale_tensor": scale_tensor_name,
        "packed_shape": packed_shape,
        "scale_shape": scale_shape,
        "logical_shape": packed_shape[:-1] + [logical_columns],
        "rows_decoded": rows,
        "decoded_bytes": written,
        "packed_source_sha256": packed_digest.hexdigest(),
        "scale_source_sha256": scale_digest.hexdigest(),
        "decoded_f32_sha256": output_digest.hexdigest(),
        "output_path": str(destination),
        "source_model": loader.catalog["model_id"],
        "source_revision": loader.catalog["revision"],
        "index_sha256": loader.catalog["index_sha256"],
        "runtime_note": "tensor materialized only; transformer forward pass not executed",
    }
