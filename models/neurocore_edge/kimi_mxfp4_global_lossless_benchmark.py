#!/usr/bin/env python3
"""Lossless entropy benchmark on pinned Kimi MXFP4 packed expert tensors.

Downloads only exact Safetensors byte ranges for selected routed-expert W1
packed payloads and E8M0 scales. Never fetches complete multi-GB shards or
executes remote model code. One global FP4-symbol codebook and one global
E8M0 scale codebook are estimated across all selected experts.
"""
from __future__ import annotations

import argparse
import bz2
import hashlib
import json
import lzma
import math
import zlib
from collections import Counter
from pathlib import Path
from typing import Iterable

import numpy as np
from huggingface_hub import HfApi, hf_hub_download, hf_hub_url

from kimi_live_checkpoint_probe import (
    MODEL_ID, REVISION, read_header, request_range, validate_config,
)

EXPECTED_INDEX_SHA256 = "6500b553254ae3955e19bbf93d8cf3eee17101df4430493b33ce44d8ea1e2925"
GROUP_SIZE = 32
EXPECTED_DECODED_SHA256 = {
    0: "7dfba7e5dec3cbaa24700e3e6faa6f72e013fb9b62ba6ca836a66bc957e5a483",
    1: "c49b368c518e19de02c0fdd6de74e51160af16382eb3dd36394d6ddc1e0cf942",
    2: "c0c0f9f3cafc3e5f68aa393b5d66cc3156fed2ae06a84266411ac3f4bc7b2764",
    3: "076b19932cd67874cd7914d55730e237c09369ca23c98ab9fcd191da367c93fe",
    4: "9feee2e2bd9b6256d18287155ef951aca3abfa09565f4ec4c66353b9810e54f8",
    5: "1f87c00df5b1075611cb997ff572632e1cec271411ebaebe04f8620ac6b5fcfd",
    6: "3bb2500766c8b7b238ab92cc56454b3953cf4aa7916f2e0ce6ae785b1dd00036",
    7: "922b9ed2fe46bd2e2c17fc49bcc07d64d0c9b9e67a33e31a35cdd7c79182ebf7",
    8: "59e86c4641b110f98ee70fd07f97346870f4373ad2d1d65652e84d753d0d01e7",
    9: "7688f2ead0af921d4f8be04a259531bef795837ba222b797c5a692492b38c9ab",
    10: "034f60f510d4e349269a5fb5ebb1fb29cc39d49993f89785f99c8b36bf580dd9",
    11: "9163639122a3e00cd698b1d9cac1eea120567681b85a2417de1ff79f2a43c5cd",
    12: "f5333d90ebcccdcb6af14806ef35283c45287cfff33f98152f57752bb6ef465d",
    13: "9892d7c1314f95d738942c467cb64c03d1daee5bc63a78134af3873247277541",
    14: "d5328a4fd52b6bc1ea0035902f2f4e419266a6451a169ddcae942e2de3ac89f2",
    15: "7543ef37c0d32063dee3ae6ee94f610513dce7e82c095cd4af204b74b39f9429",
    16: "550b7226bfb19310e79bc36d1cda6fc96cab5d643bc8aaca9a4c4d3ee83d0c30",
    17: "0c48b3390541f0ad77c04c256661f3a72d439cd0c07d871ccbe2af5790077504",
    18: "b60ff8bb11a28878a7a467ad4e76f79c0065532a8682c87ab250166f3b78ee30",
    19: "6569f0c34bf15444aea093db109ffb55c035f9ed07d13ff1dbccd3b6e2b46dc2",
}
E2M1 = np.asarray(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)


def build_canonical_code_lengths(frequencies: Iterable[int]) -> list[int]:
    """Return deterministic Huffman code lengths indexed by symbol ID."""
    import heapq

    counts = [int(value) for value in frequencies]
    if not counts or any(value < 0 for value in counts) or not any(counts):
        raise ValueError("Huffman frequencies must be a nonempty nonnegative inventory")
    heap = []
    serial = 0
    for symbol, count in enumerate(counts):
        if count:
            heapq.heappush(heap, (count, serial, ("leaf", symbol)))
            serial += 1
    if len(heap) == 1:
        lengths = [0] * len(counts)
        lengths[heap[0][2][1]] = 1
        return lengths

    while len(heap) > 1:
        left_count, _, left = heapq.heappop(heap)
        right_count, _, right = heapq.heappop(heap)
        heapq.heappush(
            heap, (left_count + right_count, serial, ("node", left, right))
        )
        serial += 1

    lengths = [0] * len(counts)
    stack = [(heap[0][2], 0)]
    while stack:
        node, depth = stack.pop()
        if node[0] == "leaf":
            lengths[node[1]] = max(1, depth)
        else:
            stack.append((node[1], depth + 1))
            stack.append((node[2], depth + 1))
    return lengths


def canonical_codes(lengths: Iterable[int]) -> dict[int, tuple[int, int]]:
    """Construct canonical Huffman codes as (integer code, bit length)."""
    normalized = [int(value) for value in lengths]
    if not normalized or any(value < 0 for value in normalized):
        raise ValueError("invalid Huffman code lengths")
    active = sorted(
        ((length, symbol) for symbol, length in enumerate(normalized) if length),
        key=lambda item: (item[0], item[1]),
    )
    if not active:
        raise ValueError("Huffman dictionary has no active symbols")
    result = {}
    code = 0
    previous_length = 0
    for length, symbol in active:
        code <<= length - previous_length
        if code >= (1 << length):
            raise ValueError("invalid/oversubscribed canonical Huffman lengths")
        result[symbol] = (code, length)
        code += 1
        previous_length = length
    return result


def huffman_encode(data: bytes, lengths: Iterable[int]) -> tuple[bytes, int]:
    codes = canonical_codes(lengths)
    accumulator = 0
    bit_count = 0
    total_bits = 0
    output = bytearray()
    for symbol in data:
        try:
            code, width = codes[symbol]
        except KeyError as exc:
            raise ValueError(f"symbol {symbol} absent from Huffman dictionary") from exc
        accumulator = (accumulator << width) | code
        bit_count += width
        total_bits += width
        while bit_count >= 8:
            bit_count -= 8
            output.append((accumulator >> bit_count) & 0xFF)
            accumulator &= (1 << bit_count) - 1 if bit_count else 0
    if bit_count:
        output.append((accumulator << (8 - bit_count)) & 0xFF)
    return bytes(output), total_bits


def huffman_decode(payload: bytes, bit_count: int, lengths: Iterable[int],
                   expected_symbols: int) -> bytes:
    codes = canonical_codes(lengths)
    if bit_count < 0 or bit_count > len(payload) * 8 or expected_symbols < 0:
        raise ValueError("invalid Huffman stream lengths")
    tree: dict = {}
    for symbol, (code, width) in codes.items():
        node = tree
        for shift in range(width - 1, -1, -1):
            bit = (code >> shift) & 1
            node = node.setdefault(bit, {})
        if "symbol" in node:
            raise ValueError("duplicate canonical Huffman code")
        node["symbol"] = symbol

    output = bytearray()
    node = tree
    for bit_index in range(bit_count):
        byte = payload[bit_index >> 3]
        bit = (byte >> (7 - (bit_index & 7))) & 1
        if bit not in node:
            raise ValueError("invalid Huffman bitstream")
        node = node[bit]
        if "symbol" in node:
            output.append(node["symbol"])
            if len(output) > expected_symbols:
                raise ValueError("Huffman stream decodes to too many symbols")
            node = tree
    if node is not tree or len(output) != expected_symbols:
        raise ValueError("Huffman stream ended at an invalid code boundary")
    return bytes(output)


def pack_nibbles(nibbles: bytes) -> bytes:
    if len(nibbles) % 2 or any(value > 15 for value in nibbles):
        raise ValueError("FP4 nibble stream must have an even count of values 0..15")
    return bytes(nibbles[index] | (nibbles[index + 1] << 4)
                 for index in range(0, len(nibbles), 2))


def decoded_tensor_sha256(packed: bytes, scales: bytes,
                          packed_shape: list[int], scale_shape: list[int]) -> str:
    if len(packed_shape) < 2 or len(scale_shape) != len(packed_shape):
        raise ValueError("invalid MXFP4 packed/scale tensor ranks")
    rows = math.prod(packed_shape[:-1])
    packed_row_bytes = packed_shape[-1]
    scale_row_bytes = scale_shape[-1]
    if (packed_row_bytes * 2 != scale_row_bytes * GROUP_SIZE
            or len(packed) != rows * packed_row_bytes
            or len(scales) != rows * scale_row_bytes):
        raise ValueError("MXFP4 packed/scale tensor byte counts or group geometry mismatch")
    packed_np = np.frombuffer(packed, dtype=np.uint8).reshape(rows, packed_row_bytes)
    scale_np = np.frombuffer(scales, dtype=np.uint8).reshape(rows, scale_row_bytes)
    digest = hashlib.sha256()
    for row in range(rows):
        nibbles = np.empty(packed_row_bytes * 2, dtype=np.uint8)
        nibbles[0::2] = packed_np[row] & 0x0F
        nibbles[1::2] = packed_np[row] >> 4
        values = E2M1[nibbles].reshape(scale_row_bytes, GROUP_SIZE)
        scale_codes = scale_np[row].astype(np.int16)
        if np.any(scale_codes == 255):
            raise ValueError("reserved E8M0 scale code 255 found")
        scale_values = np.ldexp(np.float32(1.0), scale_codes - 127)
        decoded = values * scale_values[:, None]
        digest.update(decoded.astype("<f4", copy=False).tobytes(order="C"))
    return digest.hexdigest()


def _fetch_tensor_pair(expert: int, token: str | None, index: dict,
                       header_cache: dict) -> tuple[bytes, bytes, list[int], list[int], str, str]:
    prefix = f"language_model.model.layers.1.block_sparse_moe.experts.{expert}.w1"
    packed_key = prefix + ".weight_packed"
    scale_key = prefix + ".weight_scale"
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict) or packed_key not in weight_map or scale_key not in weight_map:
        raise ValueError(f"expert {expert}: packed/scale tensor pair missing from pinned index")
    packed_shard = weight_map[packed_key]
    scale_shard = weight_map[scale_key]

    def header_for(shard):
        if shard not in header_cache:
            header_cache[shard] = read_header(MODEL_ID, shard, token)
        return header_cache[shard]

    packed_header, packed_start, packed_total = header_for(packed_shard)
    scale_header, scale_start, scale_total = (
        (packed_header, packed_start, packed_total)
        if scale_shard == packed_shard else header_for(scale_shard)
    )
    packed_meta = packed_header.get(packed_key)
    scale_meta = scale_header.get(scale_key)
    if not isinstance(packed_meta, dict) or not isinstance(scale_meta, dict):
        raise ValueError(f"expert {expert}: tensor absent from Safetensors shard header")
    if packed_meta.get("dtype") != "U8" or scale_meta.get("dtype") != "U8":
        raise ValueError(f"expert {expert}: MXFP4 data and scales must both be U8")
    packed_shape = packed_meta.get("shape")
    scale_shape = scale_meta.get("shape")
    if (not isinstance(packed_shape, list) or not isinstance(scale_shape, list)
            or len(packed_shape) < 2):
        raise ValueError(f"expert {expert}: invalid tensor shapes")
    expected_scale_shape = packed_shape[:-1] + [packed_shape[-1] * 2 // GROUP_SIZE]
    if packed_shape[-1] * 2 % GROUP_SIZE or scale_shape != expected_scale_shape:
        raise ValueError(f"expert {expert}: packed/scale shape mismatch")

    packed_offsets = packed_meta.get("data_offsets")
    scale_offsets = scale_meta.get("data_offsets")
    if (not isinstance(packed_offsets, list) or len(packed_offsets) != 2
            or not isinstance(scale_offsets, list) or len(scale_offsets) != 2):
        raise ValueError(f"expert {expert}: invalid Safetensors data offsets")
    packed_size = math.prod(packed_shape)
    scale_size = math.prod(scale_shape)
    if (packed_offsets[1] - packed_offsets[0] != packed_size
            or scale_offsets[1] - scale_offsets[0] != scale_size
            or packed_size + scale_size > 64 * 1024 * 1024):
        raise ValueError(f"expert {expert}: tensor payload geometry exceeds safety checks")
    packed_url = hf_hub_url(MODEL_ID, packed_shard, revision=REVISION)
    scale_url = hf_hub_url(MODEL_ID, scale_shard, revision=REVISION)
    packed, total_a = request_range(
        packed_url, packed_start + packed_offsets[0],
        packed_start + packed_offsets[1] - 1, token
    )
    scales, total_b = request_range(
        scale_url, scale_start + scale_offsets[0],
        scale_start + scale_offsets[1] - 1, token
    )
    if total_a != packed_total or total_b != scale_total:
        raise ValueError(f"expert {expert}: source shard changed while reading")
    if len(packed) != packed_size or len(scales) != scale_size:
        raise ValueError(f"expert {expert}: truncated exact tensor range")
    return packed, scales, packed_shape, scale_shape, packed_key, scale_key


def _huffman_length_summary(counts: list[int]) -> dict:
    lengths = build_canonical_code_lengths(counts)
    codes = canonical_codes(lengths)
    total = sum(counts)
    bits = sum(count * lengths[symbol] for symbol, count in enumerate(counts))
    entropy = -sum((count / total) * math.log2(count / total)
                   for count in counts if count)
    return {
        "symbol_count": total,
        "symbols_used": sum(count > 0 for count in counts),
        "shannon_entropy_bits_per_symbol": entropy,
        "canonical_huffman_bits": bits,
        "canonical_huffman_payload_bytes": (bits + 7) // 8,
        "average_code_length_bits": bits / total,
        "code_lengths": lengths,
    }


def run(output_path: Path, experts: list[int], token: str | None = None) -> dict:
    if not experts or len(set(experts)) != len(experts) or any(x < 0 or x >= 896 for x in experts):
        raise ValueError("expert IDs must be a nonempty unique list from 0..895")
    info = HfApi(token=token).model_info(MODEL_ID, revision=REVISION)
    if info.sha != REVISION:
        raise ValueError(f"Hub revision mismatch: {info.sha} != {REVISION}")
    config_path = Path(hf_hub_download(MODEL_ID, "config.json", revision=REVISION, token=token))
    index_path = Path(hf_hub_download(MODEL_ID, "model.safetensors.index.json",
                                      revision=REVISION, token=token))
    index_sha = hashlib.sha256(index_path.read_bytes()).hexdigest()
    if index_sha != EXPECTED_INDEX_SHA256:
        raise ValueError(f"pinned index hash mismatch: {index_sha}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config_report = validate_config(config)
    if config_report["group_size"] != GROUP_SIZE or config_report["bits"] != 4:
        raise ValueError("checkpoint config is not the expected MXFP4 group format")
    index = json.loads(index_path.read_text(encoding="utf-8"))

    nibble_counts = np.zeros(16, dtype=np.int64)
    scale_counts = np.zeros(256, dtype=np.int64)
    z_stream = zlib.compressobj(level=9)
    bz_stream = bz2.BZ2Compressor(compresslevel=9)
    lz_stream = lzma.LZMACompressor(preset=6)
    zlib_bytes = 0
    bz2_bytes = 0
    lzma_bytes = 0
    expert_reports = []
    source_packed_bytes = 0
    source_scale_bytes = 0
    total_weights = 0
    header_cache = {}

    for expert in experts:
        packed, scales, packed_shape, scale_shape, packed_key, scale_key = (
            _fetch_tensor_pair(expert, token, index, header_cache)
        )
        actual_decoded_sha = decoded_tensor_sha256(packed, scales, packed_shape, scale_shape)
        expected_decoded_sha = EXPECTED_DECODED_SHA256.get(expert)
        if expected_decoded_sha is not None and actual_decoded_sha != expected_decoded_sha:
            raise ValueError(
                f"expert {expert}: decoded SHA mismatch against verified atlas "
                f"{actual_decoded_sha} != {expected_decoded_sha}"
            )

        raw = np.frombuffer(packed, dtype=np.uint8)
        nibble_counts += np.bincount(raw & 0x0F, minlength=16)
        nibble_counts += np.bincount(raw >> 4, minlength=16)
        scale_counts += np.bincount(np.frombuffer(scales, dtype=np.uint8), minlength=256)
        zlib_bytes += len(z_stream.compress(packed))
        zlib_bytes += len(z_stream.compress(scales))
        bz2_bytes += len(bz_stream.compress(packed))
        bz2_bytes += len(bz_stream.compress(scales))
        lzma_bytes += len(lz_stream.compress(packed))
        lzma_bytes += len(lz_stream.compress(scales))

        weight_count = math.prod(packed_shape[:-1]) * packed_shape[-1] * 2
        source_packed_bytes += len(packed)
        source_scale_bytes += len(scales)
        total_weights += weight_count
        expert_reports.append({
            "expert": expert,
            "packed_key": packed_key,
            "scale_key": scale_key,
            "packed_shape": packed_shape,
            "scale_shape": scale_shape,
            "packed_bytes": len(packed),
            "scale_bytes": len(scales),
            "packed_sha256": hashlib.sha256(packed).hexdigest(),
            "scale_sha256": hashlib.sha256(scales).hexdigest(),
            "decoded_sha256": actual_decoded_sha,
            "decoded_sha_matches_prior_verified_atlas": (
                actual_decoded_sha == expected_decoded_sha if expected_decoded_sha else None
            ),
        })

    zlib_bytes += len(z_stream.flush())
    bz2_bytes += len(bz_stream.flush())
    lzma_bytes += len(lz_stream.flush())
    nibble_summary = _huffman_length_summary(nibble_counts.tolist())
    scale_summary = _huffman_length_summary(scale_counts.tolist())
    huffman_payload_bytes = (
        nibble_summary["canonical_huffman_payload_bytes"]
        + scale_summary["canonical_huffman_payload_bytes"]
    )
    dictionary_bytes = len(nibble_summary["code_lengths"]) + len(scale_summary["code_lengths"])
    baseline_bytes = source_packed_bytes + source_scale_bytes
    archive_estimate = huffman_payload_bytes + dictionary_bytes + 512
    result = {
        "status": "REAL_MXFP4_GLOBAL_LOSSLESS_ENTROPY_BENCHMARK",
        "source_model": MODEL_ID,
        "source_revision": REVISION,
        "index_sha256": index_sha,
        "config": config_report,
        "layer": 1,
        "projection": "w1",
        "expert_ids": experts,
        "expert_count": len(experts),
        "decoded_tensor_hashes_matching_prior_atlas": sum(
            item["decoded_sha_matches_prior_verified_atlas"] is True for item in expert_reports
        ),
        "decoded_tensor_hashes_checked_against_prior_atlas": sum(
            item["decoded_sha_matches_prior_verified_atlas"] is not None for item in expert_reports
        ),
        "weight_values": total_weights,
        "original_packed_mxfp4_bytes": source_packed_bytes,
        "original_e8m0_scale_bytes": source_scale_bytes,
        "original_source_payload_bytes": baseline_bytes,
        "original_source_bits_per_weight": baseline_bytes * 8.0 / total_weights,
        "global_canonical_dictionary": {
            "fp4_nibble_symbols": nibble_summary,
            "e8m0_scale_symbols": scale_summary,
            "dictionary_header_bytes_estimate": dictionary_bytes,
            "note": "One shared canonical code-length table per symbol alphabet across every selected expert; no per-expert dictionaries.",
        },
        "exact_huffman_estimate": {
            "payload_bytes_without_header": huffman_payload_bytes,
            "archive_bytes_including_fixed_512_byte_header_and_code_lengths": archive_estimate,
            "bits_per_weight_including_header_estimate": archive_estimate * 8.0 / total_weights,
            "saving_percent_vs_source_payload": 100.0 * (1.0 - archive_estimate / baseline_bytes),
            "note": "Exact Huffman code-length bit count; header estimate includes 16+256 code-length bytes and a fixed 512-byte metadata allowance.",
        },
        "actual_general_purpose_compressors": {
            "zlib_level_9_bytes": zlib_bytes,
            "zlib_saving_percent": 100.0 * (1.0 - zlib_bytes / baseline_bytes),
            "bz2_level_9_bytes": bz2_bytes,
            "bz2_saving_percent": 100.0 * (1.0 - bz2_bytes / baseline_bytes),
            "lzma_preset_6_bytes": lzma_bytes,
            "lzma_saving_percent": 100.0 * (1.0 - lzma_bytes / baseline_bytes),
            "note": "Actual compressor outputs over the original packed+scale byte streams; no decoded FP32 conversion.",
        },
        "experts": expert_reports,
        "safety": {
            "full_model_shards_downloaded": False,
            "remote_model_code_executed": False,
            "original_kimi_weights_modified": False,
            "neurocore_parameters_modified": False,
            "weight_transfer_performed": False,
            "training_started": False,
        },
        "limitations": [
            "This benchmark covers only layer 1 W1 tensors for the selected routed experts, not the whole Kimi checkpoint.",
            "Canonical Huffman size is an exact code-length estimate; an end-to-end Huffman archive encoder/decoder is unit-tested separately.",
            "All selected tensor decode hashes are checked against the previously verified expert atlas where a reference hash exists.",
            "No model inference or quality evaluation is part of this lossless storage benchmark.",
        ],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n",
                           encoding="utf-8")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=Path("artifacts/kimi-mxfp4-global-lossless-report.json"))
    parser.add_argument("--experts", type=int, nargs="+", default=list(range(20)))
    parser.add_argument("--token", default=None)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    report = run(args.output, args.experts, args.token)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
