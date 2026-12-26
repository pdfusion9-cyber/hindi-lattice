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


def live_remote_mxfp4_decode_smoke(
    token: str | None = None,
    *,
    max_output_bytes: int = 512 * 1024 * 1024,
    max_source_tensor_bytes: int = 256 * 1024 * 1024,
    max_shard_headers: int = 24,
) -> dict:
    """Find and decode one real pinned routed-expert MXFP4 tensor pair.

    Only the index, config and Safetensors header ranges are scanned; only the
    selected packed/scale tensor byte ranges are fetched. No complete shard is
    downloaded and no remote model code is executed.
    """
    import json
    import tempfile
    from collections import OrderedDict
    from huggingface_hub import HfApi, hf_hub_download

    try:
        from kimi_checkpoint_inventory import (
            read_safetensors_header, validate_shard_header, sha256_bytes,
            MODEL_ID as SOURCE_MODEL, REVISION as SOURCE_REVISION,
        )
    except ImportError:
        from .kimi_checkpoint_inventory import (
            read_safetensors_header, validate_shard_header, sha256_bytes,
            MODEL_ID as SOURCE_MODEL, REVISION as SOURCE_REVISION,
        )
    from neurocore_kimi_ondemand_loader import (
        EXPECTED_INDEX_SHA256, MODEL_ID as PINNED_MODEL,
        REVISION as PINNED_REVISION, KimiOnDemandTensorLoader,
    )

    if SOURCE_MODEL != PINNED_MODEL or SOURCE_REVISION != PINNED_REVISION:
        raise OnDemandMXFP4Error("inventory and decoder source pins differ")
    if max_output_bytes <= 0 or max_source_tensor_bytes <= 0 or max_shard_headers <= 0:
        raise ValueError("smoke limits must all be positive")

    info = HfApi(token=token).model_info(PINNED_MODEL, revision=PINNED_REVISION)
    if info.sha != PINNED_REVISION:
        raise OnDemandMXFP4Error("Hub model revision differs from pinned decoder revision")

    index_path = Path(hf_hub_download(
        PINNED_MODEL, "model.safetensors.index.json",
        revision=PINNED_REVISION, token=token,
    ))
    index_raw = index_path.read_bytes()
    index_sha = sha256_bytes(index_raw)
    if index_sha != EXPECTED_INDEX_SHA256:
        raise OnDemandMXFP4Error("source index SHA-256 differs from pinned map")
    index_obj = json.loads(index_raw)
    weight_map = index_obj.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise OnDemandMXFP4Error("source index has no weight_map")

    config_path = Path(hf_hub_download(
        PINNED_MODEL, "config.json", revision=PINNED_REVISION, token=token,
    ))
    config = json.loads(config_path.read_text(encoding="utf-8"))
    text_config = config.get("text_config") or {}
    qconfig = config.get("quantization_config") or text_config.get("quantization_config")
    if not isinstance(qconfig, dict):
        raise OnDemandMXFP4Error("source config has no quantization_config")
    if qconfig.get("quant_method") != "compressed-tensors" or qconfig.get("format") != "mxfp4-pack-quantized":
        raise OnDemandMXFP4Error("source config does not declare compressed-tensors MXFP4")
    groups = qconfig.get("config_groups")
    if not isinstance(groups, dict) or not groups:
        raise OnDemandMXFP4Error("source MXFP4 config_groups are missing")
    valid_groups = []
    for name, group in groups.items():
        if not isinstance(group, dict) or group.get("format") != "mxfp4-pack-quantized":
            continue
        weights = group.get("weights") or {}
        if (weights.get("num_bits") == 4 and weights.get("group_size") == GROUP_SIZE
                and weights.get("scale_dtype") == "torch.uint8"):
            valid_groups.append(name)
    if not valid_groups:
        raise OnDemandMXFP4Error("source config has no validated E2M1/E8M0 group-size-32 MXFP4 group")
    config_report = {
        "quant_method": qconfig["quant_method"],
        "format": qconfig["format"],
        "group_size": GROUP_SIZE,
        "num_bits": 4,
        "scale_dtype": "torch.uint8",
        "validated_groups": valid_groups,
        "model_type": config.get("model_type"),
        "text_model_type": text_config.get("model_type"),
    }

    suffix_packed, suffix_scale = ".weight_packed", ".weight_scale"
    pairs = []
    for packed_name, packed_shard in weight_map.items():
        if not isinstance(packed_name, str) or not packed_name.endswith(suffix_packed):
            continue
        if not (".experts." in packed_name or "routed_expert" in packed_name):
            continue
        scale_name = packed_name[:-len(suffix_packed)] + suffix_scale
        scale_shard = weight_map.get(scale_name)
        if isinstance(scale_shard, str):
            pairs.append((packed_name, scale_name, packed_shard, scale_shard))
    if not pairs:
        raise OnDemandMXFP4Error("source index has no routed-expert packed/scale pairs")

    grouped: dict[str, set[str]] = {}
    for tensor_name, shard_name in weight_map.items():
        grouped.setdefault(shard_name, set()).add(tensor_name)

    header_cache: dict[str, tuple[dict, int, int, bytes, dict[str, dict]]] = {}
    scanned_shards: list[str] = []
    best = None

    for packed_name, scale_name, packed_shard, scale_shard in pairs:
        required_shards = sorted({packed_shard, scale_shard})
        can_scan = True
        for shard_name in required_shards:
            if shard_name in header_cache:
                continue
            if len(header_cache) >= max_shard_headers:
                can_scan = False
                break
            header, data_start, shard_size, raw_header = read_safetensors_header(
                PINNED_MODEL, PINNED_REVISION, shard_name, token
            )
            descriptors, summary = validate_shard_header(
                model_id=PINNED_MODEL,
                revision=PINNED_REVISION,
                index_sha256=index_sha,
                shard=shard_name,
                expected_keys=grouped[shard_name],
                header=header,
                data_start=data_start,
                shard_size=shard_size,
            )
            header_cache[shard_name] = (
                header, data_start, shard_size, raw_header,
                {row["tensor_key"]: row for row in descriptors},
            )
            scanned_shards.append(shard_name)
        if not can_scan:
            break

        packed_desc = header_cache[packed_shard][4].get(packed_name)
        scale_desc = header_cache[scale_shard][4].get(scale_name)
        if packed_desc is None or scale_desc is None:
            raise OnDemandMXFP4Error("validated source header is missing one indexed pair member")
        if packed_desc["stored_dtype"] != "U8" or scale_desc["stored_dtype"] != "U8":
            continue
        packed_shape, scale_shape = packed_desc["shape"], scale_desc["shape"]
        if len(packed_shape) < 2 or len(scale_shape) != len(packed_shape):
            continue
        logical_columns = int(packed_shape[-1]) * 2
        if logical_columns % GROUP_SIZE:
            continue
        expected_scale_shape = packed_shape[:-1] + [logical_columns // GROUP_SIZE]
        if scale_shape != expected_scale_shape:
            continue
        rows = math.prod(packed_shape[:-1])
        packed_bytes = int(packed_desc["stored_bytes"])
        scale_bytes = int(scale_desc["stored_bytes"])
        decoded_bytes = rows * logical_columns * 4
        if packed_bytes > max_source_tensor_bytes or scale_bytes > max_source_tensor_bytes:
            continue
        if decoded_bytes > max_output_bytes:
            continue
        candidate = {
            "packed_name": packed_name, "scale_name": scale_name,
            "packed_shard": packed_shard, "scale_shard": scale_shard,
            "packed_desc": packed_desc, "scale_desc": scale_desc,
            "decoded_bytes": decoded_bytes,
        }
        if best is None or candidate["decoded_bytes"] < best["decoded_bytes"]:
            best = candidate
        # A very small real matrix is preferred; stop when sub-32 MiB found.
        if decoded_bytes <= 32 * 1024 * 1024:
            break

    if best is None:
        raise OnDemandMXFP4Error(
            f"no routed-expert MXFP4 pair fit limits after validating "
            f"{len(header_cache)} shard headers"
        )

    shard_records = {}
    for shard_name in {best["packed_shard"], best["scale_shard"]}:
        header, data_start, shard_size, raw_header, descs = header_cache[shard_name]
        shard_records[shard_name] = {
            "data_start": data_start,
            "shard_size": shard_size,
            "tensor_count": len(descs),
            "payload_bytes": sum(int(row["stored_bytes"]) for row in descs.values()),
            "header_sha256": sha256_bytes(raw_header),
        }

    tensor_records = {}
    for tensor_name, shard_name, desc, kind in (
        (best["packed_name"], best["packed_shard"], best["packed_desc"], "mxfp4_packed"),
        (best["scale_name"], best["scale_shard"], best["scale_desc"], "mxfp4_e8m0_scale"),
    ):
        start, end = map(int, desc["data_offsets"])
        low = tensor_name.casefold()
        tensor_records[tensor_name] = {
            "name": tensor_name, "shard": shard_name,
            "data_offsets": [start, end],
            "payload_start": int(shard_records[shard_name]["data_start"]) + start,
            "payload_end": int(shard_records[shard_name]["data_start"]) + end,
            "payload_bytes": int(desc["stored_bytes"]),
            "dtype": desc["stored_dtype"], "shape": desc["shape"],
            "role": "routed_expert",
            "storage_kind": kind,
            "layer": desc["layer_index"], "expert": desc["expert_index"],
            "shared_expert": None,
        }

    catalog = {
        "schema": "neurocore.kimi.global_atom_fabric.tensor_map.v1",
        "model_id": PINNED_MODEL, "revision": PINNED_REVISION,
        "index_sha256": index_sha, "tensor_count": 2,
        "shard_count": len(shard_records),
        "shards": shard_records, "tensors": tensor_records,
    }
    loader = KimiOnDemandTensorLoader(
        catalog, token=token, cache_bytes=0,
        max_tensor_bytes=max_source_tensor_bytes,
    )
    with tempfile.TemporaryDirectory(prefix="neurocore-mxfp4-smoke-") as temp:
        output_path = Path(temp) / "decoded.f32"
        report = decode_tensor_pair_to_file(
            loader, best["packed_name"], best["scale_name"], output_path,
            max_output_bytes=max_output_bytes,
        )
        if output_path.stat().st_size != best["decoded_bytes"]:
            raise OnDemandMXFP4Error("decoded output file size does not reconcile")
        report.update({
            "status": "PASS_LIVE_PINNED_MXFP4_RANGE_FETCH_AND_DECODE",
            "config_validation": config_report,
            "scanned_header_shards": scanned_shards,
            "header_count": len(header_cache),
            "selected_expert": tensor_records[best["packed_name"]]["expert"],
            "full_shard_downloaded": False,
            "remote_model_code_executed": False,
            "decoded_output_persisted": False,
            "output_path": "temporary smoke output; removed after report",
        })
        return report


def main() -> int:
    import argparse
    import json
    import os
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live-source-smoke", action="store_true")
    parser.add_argument("--max-output-mib", type=int, default=512)
    parser.add_argument("--max-source-tensor-mib", type=int, default=256)
    parser.add_argument("--max-shard-headers", type=int, default=24)
    parser.add_argument("--token", default=os.environ.get("HF_TOKEN"))
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if not args.live_source_smoke:
        parser.error("use --live-source-smoke")
    report = live_remote_mxfp4_decode_smoke(
        args.token,
        max_output_bytes=args.max_output_mib * 1024 * 1024,
        max_source_tensor_bytes=args.max_source_tensor_mib * 1024 * 1024,
        max_shard_headers=args.max_shard_headers,
    )
    encoded = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True)
    print(encoded)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(encoded + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
