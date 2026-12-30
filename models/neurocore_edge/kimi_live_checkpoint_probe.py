#!/usr/bin/env python3
"""Read one real MXFP4 routed-expert group from a pinned Hugging Face checkpoint.

Only config/index JSON and tiny HTTP byte ranges are fetched. No full shard is
downloaded, no custom model code is executed, and no NeuroCore parameter changes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import struct
import time
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any

import requests
from huggingface_hub import HfApi, hf_hub_download, hf_hub_url

from kimi_mxfp4_decoder import decode_mxfp4_group

MODEL_ID = "moonshotai/Kimi-K3.1-Pro"
REVISION = "c51ef0766d2cef8b78c972f97710245f9866c939"
MAX_HEADER_BYTES = 64 * 1024 * 1024
CONTENT_RANGE_RE = re.compile(r"^bytes (\d+)-(\d+)/(\d+)$")


def validate_config(config: dict[str, Any]) -> dict[str, Any]:
    if config.get("model_type") != "kimi_k31":
        raise ValueError(f"unexpected root model_type: {config.get('model_type')!r}")
    architectures = config.get("architectures") or []
    if "KimiK31ForConditionalGeneration" not in architectures:
        raise ValueError(f"unexpected architectures: {architectures!r}")
    text = config.get("text_config")
    if not isinstance(text, dict) or text.get("model_type") != "kimi_linear":
        raise ValueError("official Kimi text_config/model_type mismatch")
    if int(text.get("num_hidden_layers", 0)) != 93:
        raise ValueError("official Kimi layer count mismatch")
    if int(text.get("num_experts", 0)) != 896:
        raise ValueError("official Kimi expert count mismatch")
    qconfig = text.get("quantization_config") or config.get("quantization_config")
    if not isinstance(qconfig, dict):
        raise ValueError("Kimi quantization_config missing")
    if qconfig.get("quant_method") != "compressed-tensors":
        raise ValueError("unexpected quantization method")
    if qconfig.get("format") != "mxfp4-pack-quantized":
        raise ValueError("unexpected model MXFP4 format")
    groups = qconfig.get("config_groups") or {}
    matched = []
    for name, group in groups.items():
        weights = (group or {}).get("weights") or {}
        if (group or {}).get("format") == "mxfp4-pack-quantized":
            if weights.get("num_bits") != 4 or weights.get("group_size") != 32:
                raise ValueError(f"{name}: invalid MXFP4 group size/bit-width")
            if weights.get("scale_dtype") != "torch.uint8":
                raise ValueError(f"{name}: expected U8 E8M0 scales")
            matched.append(name)
    if not matched:
        raise ValueError("no validated MXFP4 config group")
    return {
        "root_model_type": config["model_type"],
        "architecture": architectures[0],
        "text_model_type": text["model_type"],
        "layers": int(text["num_hidden_layers"]),
        "experts": int(text["num_experts"]),
        "vocab_size": int(text.get("vocab_size", 0)),
        "quantization": qconfig["format"],
        "group_size": 32,
        "bits": 4,
        "validated_config_groups": matched,
    }


def select_routed_pair(
    weight_map: dict[str, str],
    requested_packed_key: str | None = None,
) -> tuple[str, str, str]:
    """Select a deterministic routed pair, or validate one exact requested key."""
    if requested_packed_key is not None:
        if not requested_packed_key.endswith(".weight_packed"):
            raise ValueError("requested packed key must end with .weight_packed")
        lowered = requested_packed_key.casefold()
        if "shared_expert" in lowered or "shared_experts" in lowered:
            raise ValueError("shared-expert tensors are not accepted by the routed-expert probe")
        if "experts" not in lowered and "routed_expert" not in lowered:
            raise ValueError("requested tensor is not a routed-expert tensor")
        if requested_packed_key not in weight_map:
            raise ValueError(f"requested routed-expert tensor is absent from the pinned index: {requested_packed_key}")
        scale_key = requested_packed_key[:-len(".weight_packed")] + ".weight_scale"
        if scale_key not in weight_map:
            raise ValueError(f"requested routed-expert tensor has no paired scale tensor: {scale_key}")
        packed_shard = weight_map[requested_packed_key]
        scale_shard = weight_map[scale_key]
        shard_pair = packed_shard if packed_shard == scale_shard else packed_shard + "|" + scale_shard
        return requested_packed_key, scale_key, shard_pair

    candidates = []
    for packed_key, shard in weight_map.items():
        if not packed_key.endswith(".weight_packed"):
            continue
        lowered = packed_key.casefold()
        if "shared_expert" in lowered or "shared_experts" in lowered:
            continue
        if "experts" not in lowered and "routed_expert" not in lowered:
            continue
        scale_key = packed_key[:-len(".weight_packed")] + ".weight_scale"
        if scale_key in weight_map:
            # Gate projections are a useful deterministic first example.
            priority = 0 if "gate" in lowered else 1
            candidates.append((priority, packed_key, scale_key, shard))
    if not candidates:
        raise ValueError("index contains no non-shared routed-expert packed/scale pair")
    candidates.sort()
    _, packed_key, scale_key, packed_shard = candidates[0]
    scale_shard = weight_map[scale_key]
    return packed_key, scale_key, packed_shard if packed_shard == scale_shard else packed_shard + "|" + scale_shard


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _range_retry_delay(response: requests.Response, attempt: int, url: str, start: int, end: int) -> float:
    """Honor Retry-After, otherwise use bounded deterministic exponential backoff."""
    raw = response.headers.get("Retry-After")
    if raw:
        try:
            return min(120.0, max(0.0, float(raw)))
        except (TypeError, ValueError):
            try:
                return min(120.0, max(0.0, parsedate_to_datetime(raw).timestamp() - time.time()))
            except (TypeError, ValueError, OverflowError):
                pass
    seed = hashlib.sha256(f"{url}:{start}:{end}:{attempt}".encode("utf-8")).hexdigest()
    jitter = (int(seed[:4], 16) / 65535.0) * 0.75
    return min(120.0, float(2 ** attempt) + jitter)


def request_range(url: str, start: int, end: int, token: str | None) -> tuple[bytes, int]:
    if type(start) is not int or type(end) is not int or start < 0 or end < start:
        raise ValueError("byte range must be a non-negative inclusive interval")
    headers = {
        "Range": f"bytes={start}-{end}",
        "User-Agent": "NeuroCore-Real-Kimi-Tensor-Probe/1.0",
    }
    if token:
        headers["Authorization"] = "Bearer " + token
    retryable = {408, 425, 429, 500, 502, 503, 504}
    max_attempts = 10
    for attempt in range(max_attempts):
        response = requests.get(url, headers=headers, timeout=(15, 120), stream=True)
        if response.status_code in retryable:
            status = response.status_code
            delay = _range_retry_delay(response, attempt, url, start, end)
            response.close()
            if attempt + 1 >= max_attempts:
                raise RuntimeError(
                    f"Hub/CDN byte-range request exhausted {max_attempts} attempts "
                    f"after retryable HTTP {status}"
                )
            time.sleep(delay)
            continue
        try:
            if response.status_code != 206:
                raise RuntimeError(
                    f"Hub/CDN did not honor byte range: HTTP {response.status_code}; "
                    "refusing to stream a complete multi-GB shard"
                )
            raw_range = response.headers.get("Content-Range", "")
            match = CONTENT_RANGE_RE.fullmatch(raw_range)
            if not match:
                raise RuntimeError(f"missing/invalid Content-Range: {raw_range!r}")
            got_start, got_end, total = map(int, match.groups())
            if (got_start, got_end) != (start, end):
                raise RuntimeError(f"wrong Content-Range {raw_range!r}, expected {start}-{end}")
            data = response.raw.read(end - start + 1)
            if len(data) != end - start + 1:
                raise RuntimeError(f"short byte range: expected {end-start+1}, received {len(data)}")
            return data, total
        finally:
            response.close()
    raise RuntimeError("Hub/CDN byte-range request failed without a response")


def read_header(repo_id: str, filename: str, token: str | None) -> tuple[dict[str, Any], int, int]:
    url = hf_hub_url(repo_id, filename, revision=REVISION)
    prefix, total_size = request_range(url, 0, 7, token)
    header_len = int.from_bytes(prefix, "little")
    if not 2 <= header_len <= MAX_HEADER_BYTES:
        raise ValueError(f"unsafe Safetensors header length: {header_len}")
    raw, second_total = request_range(url, 8, 7 + header_len, token)
    if second_total != total_size:
        raise ValueError("shard size changed between range requests")
    header = json.loads(raw.decode("utf-8").rstrip(" "))
    if not isinstance(header, dict):
        raise ValueError("Safetensors header must be a JSON object")
    return header, 8 + header_len, total_size


def fetch_group(repo_id: str, filename: str, key: str, meta: dict[str, Any],
                token: str | None) -> dict[str, Any]:
    if meta.get("dtype") != "U8":
        raise ValueError(f"{key}: expected U8 packed storage, got {meta.get('dtype')!r}")
    shape, offsets = meta.get("shape"), meta.get("data_offsets")
    if not isinstance(shape, list) or len(shape) < 2 or not isinstance(offsets, list) or len(offsets) != 2:
        raise ValueError(f"{key}: invalid Safetensors shape/offset metadata")
    if any(isinstance(x, bool) or not isinstance(x, int) for x in shape + offsets):
        raise ValueError(f"{key}: non-integer shape/offset")
    if any(x <= 0 for x in shape) or offsets[1] - offsets[0] != __import__("math").prod(shape):
        raise ValueError(f"{key}: shape/offset length mismatch")
    header, data_start, shard_size = read_header(repo_id, filename, token)
    if key not in header:
        raise ValueError(f"{key}: not found in shard {filename}")
    real_meta = header[key]
    if real_meta.get("dtype") != "U8" or real_meta.get("shape") != shape or real_meta.get("data_offsets") != offsets:
        raise ValueError(f"{key}: index/header metadata mismatch")
    payload_start = data_start + offsets[0]
    first_group, total = request_range(
        hf_hub_url(repo_id, filename, revision=REVISION), payload_start, payload_start + 15, token
    )
    if total != shard_size:
        raise ValueError("shard size mismatch while reading packed payload")
    return {
        "shape": shape,
        "dtype": "U8",
        "data_offsets": offsets,
        "first_group_bytes": first_group,
        "first_group_sha256": hashlib.sha256(first_group).hexdigest(),
        "shard_size": shard_size,
    }


def decode_full_tensor_rows(
    packed: bytes,
    scales: bytes,
    packed_shape: list[int],
    scale_shape: list[int],
    *,
    decoded_output: str | Path | None = None,
) -> dict[str, Any]:
    """Decode row-by-row and optionally persist the exact little-endian FP32 bytes."""
    import math

    if not packed_shape or len(packed_shape) < 2 or not scale_shape:
        raise ValueError("packed/scale shapes must be non-empty and packed rank >= 2")
    if any(isinstance(x, bool) or not isinstance(x, int) or x <= 0 for x in packed_shape + scale_shape):
        raise ValueError("packed/scale shapes must contain positive integers")
    logical_columns = packed_shape[-1] * 2
    if logical_columns % 32:
        raise ValueError("logical tensor width is not divisible by MXFP4 group size 32")
    expected_scale_shape = packed_shape[:-1] + [logical_columns // 32]
    if scale_shape != expected_scale_shape:
        raise ValueError(f"packed/scale shapes disagree: {packed_shape}, {scale_shape}; expected {expected_scale_shape}")
    rows = math.prod(packed_shape[:-1])
    packed_row_bytes = packed_shape[-1]
    scale_row_bytes = scale_shape[-1]
    if len(packed) != rows * packed_row_bytes or len(scales) != rows * scale_row_bytes:
        raise ValueError("downloaded packed/scale byte counts do not match tensor shapes")

    packed_hash = hashlib.sha256(packed).hexdigest()
    scale_hash = hashlib.sha256(scales).hexdigest()
    decoded_hash = hashlib.sha256()
    value_count = 0
    minimum = float("inf")
    maximum = float("-inf")
    destination = Path(decoded_output).expanduser().resolve() if decoded_output is not None else None
    temporary = destination.with_name(destination.name + ".tmp") if destination is not None else None
    out = None
    if temporary is not None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        out = temporary.open("wb")
    try:
        for row in range(rows):
            packed_row = packed[row * packed_row_bytes:(row + 1) * packed_row_bytes]
            scale_row = scales[row * scale_row_bytes:(row + 1) * scale_row_bytes]
            for group_index, scale_code in enumerate(scale_row):
                offset = group_index * 16
                values = decode_mxfp4_group(packed_row[offset:offset + 16], scale_code)
                encoded = struct.pack("<32f", *values)
                decoded_hash.update(encoded)
                if out is not None:
                    out.write(encoded)
                value_count += len(values)
                minimum = min(minimum, min(values))
                maximum = max(maximum, max(values))
        expected_values = rows * logical_columns
        if value_count != expected_values:
            raise ValueError(f"decoded value count mismatch: {value_count} != {expected_values}")
        if out is not None and temporary is not None and destination is not None:
            out.flush()
            os.fsync(out.fileno())
            out.close()
            out = None
            if temporary.stat().st_size != value_count * 4:
                raise ValueError("persisted decoded tensor byte count mismatch")
            os.replace(temporary, destination)
    finally:
        if out is not None:
            out.close()
        if temporary is not None:
            temporary.unlink(missing_ok=True)

    return {
        "rows_decoded": rows,
        "groups_decoded": rows * scale_row_bytes,
        "values_decoded": value_count,
        "decoded_shape": packed_shape[:-1] + [logical_columns],
        "decoded_dtype": "little-endian-float32",
        "decoded_bytes": value_count * 4,
        "decoded_min": minimum,
        "decoded_max": maximum,
        "packed_payload_sha256": packed_hash,
        "scale_payload_sha256": scale_hash,
        "decoded_tensor_sha256": decoded_hash.hexdigest(),
        "decoded_tensor_file": str(destination) if destination is not None else None,
    }

def run(
    output: Path,
    token: str | None = None,
    decoded_output: Path | None = None,
    *,
    requested_packed_key: str | None = None,
    config_json: Path | None = None,
    index_json: Path | None = None,
    expected_index_sha256: str | None = None,
) -> dict[str, Any]:
    api = HfApi(token=token)
    info = api.model_info(MODEL_ID, revision=REVISION, files_metadata=True)
    if info.sha != REVISION:
        raise ValueError(f"Hub returned revision {info.sha}, expected pinned {REVISION}")
    config_path = (
        Path(config_json).expanduser().resolve()
        if config_json is not None
        else Path(hf_hub_download(MODEL_ID, "config.json", revision=REVISION, token=token))
    )
    index_path = (
        Path(index_json).expanduser().resolve()
        if index_json is not None
        else Path(hf_hub_download(MODEL_ID, "model.safetensors.index.json", revision=REVISION, token=token))
    )
    if not config_path.is_file() or not index_path.is_file():
        raise FileNotFoundError("pinned Kimi config/index metadata file is missing")
    actual_index_sha256 = sha256_file(index_path)
    if expected_index_sha256 is not None and actual_index_sha256 != expected_index_sha256:
        raise ValueError(
            f"preflight index SHA-256 mismatch: {actual_index_sha256} != {expected_index_sha256}"
        )
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config_report = validate_config(config)
    index = json.loads(index_path.read_text(encoding="utf-8"))
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError("Safetensors index has no weight_map")
    packed_key, scale_key, _ = select_routed_pair(weight_map, requested_packed_key)
    packed_shard = weight_map[packed_key]
    scale_shard = weight_map[scale_key]

    packed_header, packed_data_start, packed_file_size = read_header(MODEL_ID, packed_shard, token)
    scale_header, scale_data_start, scale_file_size = (
        (packed_header, packed_data_start, packed_file_size)
        if scale_shard == packed_shard
        else read_header(MODEL_ID, scale_shard, token)
    )
    packed_meta = packed_header.get(packed_key)
    scale_meta = scale_header.get(scale_key)
    if not isinstance(packed_meta, dict) or not isinstance(scale_meta, dict):
        raise ValueError("selected packed/scale tensor is absent from its actual shard header")
    packed_shape = packed_meta.get("shape")
    scale_shape = scale_meta.get("shape")
    if packed_meta.get("dtype") != "U8" or scale_meta.get("dtype") != "U8":
        raise ValueError("selected MXFP4 packed and scale tensors must both use U8 storage")
    if not isinstance(packed_shape, list) or not isinstance(scale_shape, list) or len(packed_shape) < 2:
        raise ValueError("selected tensor shapes are invalid")
    logical_cols = packed_shape[-1] * 2
    expected_scale_shape = packed_shape[:-1] + [logical_cols // 32]
    if logical_cols % 32 or scale_shape != expected_scale_shape:
        raise ValueError(f"packed/scale shapes disagree: packed={packed_shape}, scale={scale_shape}, expected_scale={expected_scale_shape}")

    packed_offsets = packed_meta["data_offsets"]
    scale_offsets = scale_meta["data_offsets"]
    packed_expected_bytes = __import__("math").prod(packed_shape)
    scale_expected_bytes = __import__("math").prod(scale_shape)
    if packed_offsets[1] - packed_offsets[0] != packed_expected_bytes:
        raise ValueError("packed tensor offsets do not match shape")
    if scale_offsets[1] - scale_offsets[0] != scale_expected_bytes:
        raise ValueError("scale tensor offsets do not match shape")
    max_tensor_bytes = 64 * 1024 * 1024
    if packed_expected_bytes + scale_expected_bytes > max_tensor_bytes:
        raise ValueError(
            f"selected tensor pair requires {packed_expected_bytes + scale_expected_bytes} bytes; "
            f"probe limit is {max_tensor_bytes}"
        )
    packed_byte, packed_total = request_range(
        hf_hub_url(MODEL_ID, packed_shard, revision=REVISION),
        packed_data_start + packed_offsets[0],
        packed_data_start + packed_offsets[1] - 1, token,
    )
    scale_byte, scale_total = request_range(
        hf_hub_url(MODEL_ID, scale_shard, revision=REVISION),
        scale_data_start + scale_offsets[0],
        scale_data_start + scale_offsets[1] - 1, token,
    )
    if packed_total != packed_file_size or scale_total != scale_file_size:
        raise ValueError("shard size changed during tensor read")
    full_decode = decode_full_tensor_rows(packed_byte, scale_byte, packed_shape, scale_shape, decoded_output=decoded_output)
    first_group = decode_mxfp4_group(packed_byte[:16], scale_byte[0])

    report = {
        "status": "REAL_KIMI_MXFP4_GROUP_READ_AND_DECODED",
        "source_model": MODEL_ID,
        "source_revision": REVISION,
        "hub_commit": info.sha,
        "index_sha256": actual_index_sha256,
        "config": config_report,
        "tensor_pair": {
            "packed_key": packed_key,
            "scale_key": scale_key,
            "packed_shard": packed_shard,
            "scale_shard": scale_shard,
            "packed_shape": packed_shape,
            "scale_shape": scale_shape,
            "stored_dtype": "U8",
            "group_size": 32,
            "first_group_packed_sha256": hashlib.sha256(packed_byte[:16]).hexdigest(),
            "first_group_scale_value": scale_byte[0],
            "decoded_first_32_values": list(first_group),
            "full_tensor_decode": full_decode,
        },
        "source_bytes_fetched": {
            "config_json": Path(config_path).stat().st_size,
            "index_json": Path(index_path).stat().st_size,
            "packed_tensor_payload_bytes": len(packed_byte),
            "scale_tensor_payload_bytes": len(scale_byte),
            "payload_model_bytes_total": len(packed_byte) + len(scale_byte),
        },
        "safety": {
            "full_shard_downloaded": False,
            "remote_model_code_executed": False,
            "neurocore_parameters_modified": False,
            "weight_transfer_performed": False,
            "training_started": False,
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("artifacts/kimi-real-tensor-probe.json"))
    parser.add_argument("--token", default=os.environ.get("HF_TOKEN"))
    parser.add_argument("--decoded-output", type=Path, default=None, help="persist decoded little-endian FP32 tensor bytes")
    parser.add_argument("--packed-key", default=None, help="decode this exact routed-expert .weight_packed key")
    parser.add_argument("--config-json", type=Path, default=None, help="use a preflight-pinned local config.json")
    parser.add_argument("--index-json", type=Path, default=None, help="use a preflight-pinned local Safetensors index")
    parser.add_argument("--expected-index-sha256", default=None, help="required digest for a shared preflight index")
    args = parser.parse_args()
    report = run(
        args.output,
        args.token,
        args.decoded_output,
        requested_packed_key=args.packed_key,
        config_json=args.config_json,
        index_json=args.index_json,
        expected_index_sha256=args.expected_index_sha256,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
