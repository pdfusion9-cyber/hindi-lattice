#!/usr/bin/env python3
"""Bounded-memory, per-tensor, byte-exact lossless Safetensors archiver.

The original 8-byte length prefix and JSON header bytes are preserved verbatim.
Tensor payloads (and any gaps) are streamed through zlib one at a time. Restore
reconstructs the original shard byte-for-byte and verifies SHA-256 at tensor
and whole-file level. No quantization, dtype conversion, pruning or rounding.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import tempfile
import zlib
from pathlib import Path
from typing import Any, BinaryIO

FORMAT_VERSION = 2
DTYPE_BYTES = {
    "BOOL": 1, "U8": 1, "I8": 1,
    "F8_E4M3": 1, "F8_E5M2": 1, "F8_E8M0": 1,
    "U16": 2, "I16": 2, "F16": 2, "BF16": 2,
    "U32": 4, "I32": 4, "F32": 4,
    "U64": 8, "I64": 8, "F64": 8,
}
DEFAULT_CHUNK_BYTES = 4 * 1024 * 1024


def _sha256_file(path: Path, chunk_bytes: int = DEFAULT_CHUNK_BYTES) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(chunk_bytes), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_header(path: Path) -> tuple[bytes, dict[str, Any], int, int]:
    size = path.stat().st_size
    with Path(path).open("rb") as stream:
        length_bytes = stream.read(8)
        if len(length_bytes) != 8:
            raise ValueError("truncated safetensors length prefix")
        header_length = struct.unpack("<Q", length_bytes)[0]
        if header_length <= 0 or header_length > size - 8:
            raise ValueError("invalid safetensors header length")
        header_bytes = stream.read(header_length)
        if len(header_bytes) != header_length:
            raise ValueError("truncated safetensors header")
    try:
        header = json.loads(header_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("invalid UTF-8 JSON safetensors header") from exc
    if not isinstance(header, dict):
        raise ValueError("safetensors header must be a JSON object")
    return length_bytes + header_bytes, header, 8 + header_length, size - (8 + header_length)


def _tensor_nbytes(dtype: str, shape: list[Any], name: str) -> int:
    if dtype not in DTYPE_BYTES:
        raise ValueError(f"unsupported safetensors dtype {dtype!r} for {name}; refuse unsafe size assumptions")
    count = 1
    for dim in shape:
        if isinstance(dim, bool) or not isinstance(dim, int) or dim < 0:
            raise ValueError(f"invalid tensor dimension for {name}")
        count *= dim
    return count * DTYPE_BYTES[dtype]


def _compress_range(
    source: Path,
    archive_file: Path,
    *,
    absolute_offset: int,
    length: int,
    chunk_bytes: int,
    level: int,
) -> dict[str, Any]:
    if chunk_bytes < 64 * 1024:
        raise ValueError("chunk_bytes must be at least 64 KiB")
    digest = hashlib.sha256()
    compressor = zlib.compressobj(level)
    remaining = length
    archive_file.parent.mkdir(parents=True, exist_ok=True)
    with Path(source).open("rb") as src, archive_file.open("wb") as dst:
        src.seek(absolute_offset)
        while remaining:
            block = src.read(min(chunk_bytes, remaining))
            if not block:
                raise ValueError("source file ended while reading tensor payload")
            remaining -= len(block)
            digest.update(block)
            packed = compressor.compress(block)
            if packed:
                dst.write(packed)
        tail = compressor.flush()
        if tail:
            dst.write(tail)
        dst.flush()
        os.fsync(dst.fileno())
    return {
        "raw_bytes": length,
        "compressed_bytes": archive_file.stat().st_size,
        "sha256": digest.hexdigest(),
        "archive_file": archive_file.name,
    }


def compress_shard(
    source: str | Path,
    archive_dir: str | Path,
    *,
    chunk_bytes: int = DEFAULT_CHUNK_BYTES,
    level: int = 6,
) -> dict[str, Any]:
    source = Path(source).expanduser().resolve()
    archive = Path(archive_dir).expanduser().resolve()
    if not source.is_file() or source.suffix != ".safetensors":
        raise FileNotFoundError(f"expected a .safetensors shard: {source}")
    if not 1 <= level <= 9:
        raise ValueError("zlib level must be in [1, 9]")
    if archive.exists() and any(archive.iterdir()):
        raise FileExistsError(f"archive directory is not empty: {archive}")
    archive.mkdir(parents=True, exist_ok=True)

    prefix, header, payload_offset, payload_bytes = _read_header(source)
    (archive / "header-prefix.bin").write_bytes(prefix)
    tensor_rows: list[dict[str, Any]] = []
    ordered: list[tuple[int, int, str, dict[str, Any]]] = []
    for name, meta in header.items():
        if name == "__metadata__":
            if not isinstance(meta, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in meta.items()):
                raise ValueError("invalid safetensors __metadata__ object")
            continue
        if not isinstance(meta, dict):
            raise ValueError(f"invalid tensor metadata: {name}")
        dtype, shape, offsets = meta.get("dtype"), meta.get("shape"), meta.get("data_offsets")
        if not isinstance(dtype, str) or not isinstance(shape, list) or not isinstance(offsets, list) or len(offsets) != 2:
            raise ValueError(f"invalid tensor metadata fields: {name}")
        start, end = offsets
        if any(isinstance(x, bool) or not isinstance(x, int) for x in (start, end)):
            raise ValueError(f"invalid tensor offsets: {name}")
        if start < 0 or end < start or end > payload_bytes:
            raise ValueError(f"tensor offsets out of range: {name}")
        expected = _tensor_nbytes(dtype, shape, name)
        if end - start != expected:
            raise ValueError(f"tensor shape/dtype size mismatch: {name}")
        ordered.append((start, end, name, meta))

    ordered.sort(key=lambda row: (row[0], row[1], row[2]))
    cursor = 0
    segments: list[dict[str, Any]] = []
    tensor_index = 0

    def save_segment(kind: str, name: str, start: int, end: int) -> dict[str, Any]:
        nonlocal tensor_index
        file_name = f"segment-{tensor_index:07d}.zlib"
        tensor_index += 1
        info = _compress_range(
            source, archive / file_name,
            absolute_offset=payload_offset + start,
            length=end - start,
            chunk_bytes=chunk_bytes,
            level=level,
        )
        return {
            "kind": kind, "name": name, "offset": start, "length": end - start,
            **info,
        }

    for start, end, name, meta in ordered:
        if start > cursor:
            segments.append(save_segment("padding", f"padding-{cursor}-{start}", cursor, start))
            cursor = start
        if start < cursor and end > start:
            raise ValueError(f"overlapping tensor payload offsets at {name}")
        item = save_segment("tensor", name, start, end)
        segments.append(item)
        tensor_rows.append({
            "name": name, "dtype": meta["dtype"], "shape": meta["shape"],
            "offset": start, "length": end - start,
            "sha256": item["sha256"], "archive_file": item["archive_file"],
        })
        cursor = max(cursor, end)

    if cursor < payload_bytes:
        segments.append(save_segment("padding", f"padding-{cursor}-{payload_bytes}", cursor, payload_bytes))
        cursor = payload_bytes
    if cursor != payload_bytes:
        raise RuntimeError("payload coverage mismatch")

    source_sha = _sha256_file(source, chunk_bytes)
    archive_bytes = sum((archive / row["archive_file"]).stat().st_size for row in segments)
    manifest = {
        "format_version": FORMAT_VERSION,
        "codec": "zlib-streamed-lossless",
        "source_name": source.name,
        "source_size_bytes": source.stat().st_size,
        "source_sha256": source_sha,
        "header_prefix_file": "header-prefix.bin",
        "header_prefix_sha256": hashlib.sha256(prefix).hexdigest(),
        "payload_size_bytes": payload_bytes,
        "tensor_count": len(tensor_rows),
        "segment_count": len(segments),
        "chunk_bytes": chunk_bytes,
        "zlib_level": level,
        "compressed_payload_bytes": archive_bytes,
        "tensors": tensor_rows,
        "segments": segments,
        "quality": {
            "lossless": True,
            "numeric_values_changed": False,
            "dtype_conversion": False,
            "quantization": False,
            "whole_shard_byte_identity_required_on_restore": True,
        },
    }
    (archive / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return {
        "status": "LOSSLESS_ARCHIVE_CREATED",
        "source": source.name,
        "source_bytes": manifest["source_size_bytes"],
        "compressed_tensor_and_padding_bytes": archive_bytes,
        "header_bytes": len(prefix),
        "tensor_count": len(tensor_rows),
        "archive_ratio": round(archive_bytes / max(1, payload_bytes), 6),
        "archive_dir": str(archive),
    }


def _decompress_segment(
    archive: Path,
    row: dict[str, Any],
    output: BinaryIO | None,
    *,
    chunk_bytes: int,
) -> dict[str, Any]:
    """Decompress one segment with a hard output bound.

    The manifest's raw_bytes is treated as an untrusted upper bound. Each zlib
    call is limited to at most chunk_bytes (plus a one-byte overflow probe),
    so a tiny compression bomb cannot allocate an arbitrarily large buffer.
    """
    if isinstance(chunk_bytes, bool) or not isinstance(chunk_bytes, int) or chunk_bytes <= 0:
        raise ValueError("chunk_bytes must be a positive integer")
    expected = row.get("raw_bytes")
    if isinstance(expected, bool) or not isinstance(expected, int) or expected < 0:
        raise ValueError("invalid declared raw segment size")
    name = row.get("archive_file")
    if not isinstance(name, str) or Path(name).name != name:
        raise ValueError("invalid compressed segment filename")
    src_path = archive / name
    if not src_path.is_file():
        raise FileNotFoundError(src_path)

    digest = hashlib.sha256()
    total = 0
    decompressor = zlib.decompressobj()
    with src_path.open("rb") as src:
        while True:
            pending = src.read(chunk_bytes)
            if not pending:
                break
            while pending:
                # Ask for at most one byte beyond the declared remaining size:
                # that byte proves an expansion/manifest-size violation.
                allowance = max(1, min(chunk_bytes, expected - total + 1))
                raw = decompressor.decompress(pending, allowance)
                next_pending = decompressor.unconsumed_tail
                if raw:
                    if total + len(raw) > expected:
                        raise ValueError(f"decompressed segment exceeds declared raw size: {row.get('name')}")
                    total += len(raw)
                    digest.update(raw)
                    if output is not None:
                        output.write(raw)
                if decompressor.eof:
                    if decompressor.unused_data or next_pending or src.read(1):
                        raise ValueError(f"invalid/trailing zlib stream: {name}")
                    pending = b""
                    break
                if next_pending == pending and not raw:
                    raise ValueError(f"zlib decompression made no progress: {name}")
                pending = next_pending

    # No unbounded flush(): a complete zlib stream reaches eof through the
    # bounded decompress calls above. Missing eof means the archive is truncated.
    if not decompressor.eof:
        raise ValueError(f"truncated zlib stream: {name}")
    if total != expected or digest.hexdigest() != row.get("sha256"):
        raise ValueError(f"segment integrity mismatch: {row.get('name')}")
    return {"raw_bytes": total, "sha256": digest.hexdigest()}

def restore_shard(
    archive_dir: str | Path,
    output_file: str | Path,
    *,
    chunk_bytes: int = DEFAULT_CHUNK_BYTES,
) -> dict[str, Any]:
    archive = Path(archive_dir).expanduser().resolve()
    output_path = Path(output_file).expanduser().resolve()
    manifest = json.loads((archive / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("format_version") != FORMAT_VERSION or manifest.get("codec") != "zlib-streamed-lossless":
        raise ValueError("unsupported lossless archive format")
    prefix_name = manifest.get("header_prefix_file")
    if not isinstance(prefix_name, str) or Path(prefix_name).name != prefix_name:
        raise ValueError("invalid original header-prefix filename")
    prefix = (archive / prefix_name).read_bytes()
    if hashlib.sha256(prefix).hexdigest() != manifest.get("header_prefix_sha256"):
        raise ValueError("safetensors header prefix integrity mismatch")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp = output_path.with_name(output_path.name + ".restore-tmp")
    cursor = 0
    try:
        with temp.open("wb") as dst:
            dst.write(prefix)
            for row in manifest.get("segments", []):
                offset = row.get("offset")
                length = row.get("length")
                if not isinstance(offset, int) or not isinstance(length, int) or length < 0:
                    raise ValueError("invalid segment offset/length")
                if length == 0:
                    if offset < cursor or offset > manifest["payload_size_bytes"]:
                        raise ValueError("invalid zero-sized tensor offset")
                else:
                    if offset != cursor:
                        raise ValueError("archive payload segment order/gap mismatch")
                    _decompress_segment(archive, row, dst, chunk_bytes=chunk_bytes)
                    cursor += length
            if cursor != manifest.get("payload_size_bytes"):
                raise ValueError("restored payload size mismatch")
            dst.flush()
            os.fsync(dst.fileno())
        restored_sha = _sha256_file(temp, chunk_bytes)
        if restored_sha != manifest.get("source_sha256"):
            raise ValueError("restored shard SHA-256 differs from original; refusing output")
        os.replace(temp, output_path)
    finally:
        if temp.exists():
            temp.unlink()
    return {
        "status": "LOSSLESS_RESTORED",
        "source_name": manifest["source_name"],
        "tensor_count": manifest["tensor_count"],
        "restored_bytes": output_path.stat().st_size,
        "source_sha256": manifest["source_sha256"],
        "restored_sha256": restored_sha,
        "byte_identical_shard": True,
    }


def compress_directory(
    source_dir: str | Path,
    output_dir: str | Path,
    *,
    chunk_bytes: int = DEFAULT_CHUNK_BYTES,
    level: int = 6,
) -> dict[str, Any]:
    source_root = Path(source_dir).expanduser().resolve()
    output_root = Path(output_dir).expanduser().resolve()
    shards = sorted(source_root.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"no top-level .safetensors shards found in {source_root}")
    output_root.mkdir(parents=True, exist_ok=True)
    reports = []
    for index, shard in enumerate(shards, 1):
        archive = output_root / (shard.name + ".lossless")
        report = compress_shard(shard, archive, chunk_bytes=chunk_bytes, level=level)
        report["shard_index"] = index
        report["shard_total"] = len(shards)
        reports.append(report)
        print(json.dumps({
            "event": "shard_complete", "index": index, "total": len(shards),
            "name": shard.name, "source_bytes": report["source_bytes"],
            "archive_bytes": report["compressed_tensor_and_padding_bytes"],
            "ratio": report["archive_ratio"],
        }, ensure_ascii=False), flush=True)
    summary = {
        "status": "ALL_SHARDS_ARCHIVED_LOSSLESSLY",
        "source_directory": str(source_root),
        "output_directory": str(output_root),
        "shards": len(reports),
        "source_bytes": sum(r["source_bytes"] for r in reports),
        "compressed_payload_bytes": sum(r["compressed_tensor_and_padding_bytes"] for r in reports),
        "reports": reports,
    }
    (output_root / "checkpoint_manifest.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    compress = sub.add_parser("compress")
    compress.add_argument("source", type=Path)
    compress.add_argument("archive", type=Path)
    compress.add_argument("--chunk-mib", type=int, default=4)
    compress.add_argument("--level", type=int, choices=range(1, 10), default=6)
    directory = sub.add_parser("compress-directory")
    directory.add_argument("source_dir", type=Path)
    directory.add_argument("output_dir", type=Path)
    directory.add_argument("--chunk-mib", type=int, default=4)
    directory.add_argument("--level", type=int, choices=range(1, 10), default=6)
    restore = sub.add_parser("restore")
    restore.add_argument("archive", type=Path)
    restore.add_argument("output", type=Path)
    restore.add_argument("--chunk-mib", type=int, default=4)
    args = parser.parse_args()
    if args.command == "compress":
        report = compress_shard(args.source, args.archive, chunk_bytes=args.chunk_mib * 1024 * 1024, level=args.level)
    elif args.command == "compress-directory":
        report = compress_directory(args.source_dir, args.output_dir, chunk_bytes=args.chunk_mib * 1024 * 1024, level=args.level)
    else:
        report = restore_shard(args.archive, args.output, chunk_bytes=args.chunk_mib * 1024 * 1024)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
