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


def select_routed_pair(weight_map: dict[str, str]) -> tuple[str, str, str]:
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


def request_range(url: str, start: int, end: int, token: str | None) -> tuple[bytes, int]:
    headers = {
        "Range": f"bytes={start}-{end}",
        "User-Agent": "NeuroCore-Real-Kimi-Tensor-Probe/1.0",
    }
    if token:
        headers["Authorization"] = "Bearer " + token
    response = requests.get(url, headers=headers, timeout=(15, 120), stream=True)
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


def run(output: Path, token: str | None = None) -> dict[str, Any]:
    api = HfApi(token=token)
    info = api.model_info(MODEL_ID, revision=REVISION, files_metadata=True)
    if info.sha != REVISION:
        raise ValueError(f"Hub returned revision {info.sha}, expected pinned {REVISION}")
    config_path = hf_hub_download(MODEL_ID, "config.json", revision=REVISION, token=token)
    index_path = hf_hub_download(MODEL_ID, "model.safetensors.index.json", revision=REVISION, token=token)
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    config_report = validate_config(config)
    index = json.loads(Path(index_path).read_text(encoding="utf-8"))
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError("Safetensors index has no weight_map")
    packed_key, scale_key, _ = select_routed_pair(weight_map)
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
    packed_byte, packed_total = request_range(
        hf_hub_url(MODEL_ID, packed_shard, revision=REVISION),
        packed_data_start + packed_offsets[0], packed_data_start + packed_offsets[0] + 15, token,
    )
    scale_byte, scale_total = request_range(
        hf_hub_url(MODEL_ID, scale_shard, revision=REVISION),
        scale_data_start + scale_offsets[0], scale_data_start + scale_offsets[0], token,
    )
    if packed_total != packed_file_size or scale_total != scale_file_size:
        raise ValueError("shard size changed during tensor read")
    scale_code = scale_byte[0]
    decoded = decode_mxfp4_group(packed_byte, scale_code)

    report = {
        "status": "REAL_KIMI_MXFP4_GROUP_READ_AND_DECODED",
        "source_model": MODEL_ID,
        "source_revision": REVISION,
        "hub_commit": info.sha,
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
            "packed_first_group_sha256": hashlib.sha256(packed_byte).hexdigest(),
            "scale_first_group_value": scale_code,
            "decoded_first_32_values": list(decoded),
        },
        "source_bytes_fetched": {
            "config_json": Path(config_path).stat().st_size,
            "index_json": Path(index_path).stat().st_size,
            "tensor_header_bytes": 0,
            "packed_group_bytes": len(packed_byte),
            "scale_group_bytes": len(scale_byte),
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
    args = parser.parse_args()
    report = run(args.output, args.token)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
