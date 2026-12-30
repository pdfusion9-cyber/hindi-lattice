#!/usr/bin/env python3
"""Offline, standard-library-only reader for self-contained NCPAY2 archives."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys
import zlib
from pathlib import Path
from typing import Any, Iterator

MAGIC = b"NCPAY2\0\0"
SCHEMA = "neurocore.kimi.self_contained_weight_payload.v2"
MAX_MANIFEST_BYTES = 512 * 1024 * 1024
MAX_HEADER_BYTES = 1024 * 1024
MAX_COMPRESSED_CHUNK_BYTES = 256 * 1024 * 1024
MAX_RAW_CHUNK_BYTES = 256 * 1024 * 1024


class NCPAY2Error(RuntimeError):
    """Malformed, incomplete, or corrupted NCPAY2 archive."""


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class NCPAY2Reader:
    """Random-access archive reader. No network, requests, or third-party modules."""

    def __init__(self, archive: Path):
        self.path = Path(archive)
        self.stream = self.path.open("rb")
        self._closed = False
        try:
            if self.stream.read(len(MAGIC)) != MAGIC:
                raise NCPAY2Error("invalid NCPAY2 magic")
            raw_length = self.stream.read(8)
            if len(raw_length) != 8:
                raise NCPAY2Error("truncated manifest length")
            manifest_bytes = struct.unpack("<Q", raw_length)[0]
            if manifest_bytes < 2 or manifest_bytes > MAX_MANIFEST_BYTES:
                raise NCPAY2Error("manifest length outside safety bounds")
            raw_manifest = self.stream.read(manifest_bytes)
            if len(raw_manifest) != manifest_bytes:
                raise NCPAY2Error("truncated manifest")
            try:
                manifest = json.loads(raw_manifest)
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise NCPAY2Error("manifest JSON is invalid") from exc
            if not isinstance(manifest, dict) or manifest.get("schema") != SCHEMA:
                raise NCPAY2Error("unsupported NCPAY2 schema")
            if manifest.get("status") != "PASS_SELF_CONTAINED_FULL_WEIGHT_PAYLOAD_ARCHIVE":
                raise NCPAY2Error("archive manifest is not marked complete")
            self.manifest = manifest
            self.data_start = len(MAGIC) + 8 + manifest_bytes
            self.file_size = self.path.stat().st_size
            parts = manifest.get("worker_parts")
            tensors = manifest.get("tensor_records")
            if not isinstance(parts, list) or not isinstance(tensors, list):
                raise NCPAY2Error("manifest has no worker/tensor indexes")
            self.parts = {}
            for row in parts:
                worker_id = self._uint(row, "worker_id")
                if worker_id in self.parts or worker_id < 0 or worker_id >= 20:
                    raise NCPAY2Error("duplicate or invalid worker ID")
                self.parts[worker_id] = row
            if len(self.parts) != 20:
                raise NCPAY2Error("worker part index must contain IDs 0..19")
            expected_tensors = self._uint(manifest, "tensor_count")
            self.tensors = {}
            for row in tensors:
                name = row.get("tensor") if isinstance(row, dict) else None
                if not isinstance(name, str) or not name or name in self.tensors:
                    raise NCPAY2Error("invalid or duplicate tensor name")
                worker_id = self._uint(row, "worker_id")
                if worker_id not in self.parts:
                    raise NCPAY2Error(f"{name}: worker index missing")
                self.tensors[name] = row
            if len(self.tensors) != expected_tensors:
                raise NCPAY2Error("tensor count does not match manifest")
            ranges = []
            for row in self.parts.values():
                offset = self._uint(row, "data_offset")
                size = self._uint(row, "bytes")
                if size <= len(MAGIC):
                    raise NCPAY2Error("empty or truncated worker part")
                ranges.append((offset, offset + size))
            ranges.sort()
            cursor = 0
            for start, end in ranges:
                if start != cursor or end <= start:
                    raise NCPAY2Error("worker data ranges overlap or contain gaps")
                cursor = end
            if self.data_start + cursor != self.file_size:
                raise NCPAY2Error("archive data section size mismatch")
        except Exception:
            self.close()
            raise

    @staticmethod
    def _uint(obj: dict[str, Any], key: str) -> int:
        value = obj.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise NCPAY2Error(f"invalid nonnegative integer: {key}")
        return value

    def list_tensors(self) -> list[str]:
        return sorted(self.tensors)

    def iter_tensor(self, tensor_name: str) -> Iterator[bytes]:
        tensor = self.tensors.get(tensor_name)
        if tensor is None:
            raise KeyError(f"tensor not found: {tensor_name}")
        worker_id = self._uint(tensor, "worker_id")
        part = self.parts[worker_id]
        part_start = self.data_start + self._uint(part, "data_offset")
        part_end = part_start + self._uint(part, "bytes")
        chunks = tensor.get("chunks")
        if not isinstance(chunks, list) or not chunks:
            raise NCPAY2Error(f"{tensor_name}: no chunk index")
        source_start = self._uint(tensor, "source_payload_start")
        source_size = self._uint(tensor, "source_payload_bytes")
        expected_tensor_hash = tensor.get("source_payload_sha256")
        if not isinstance(expected_tensor_hash, str) or len(expected_tensor_hash) != 64:
            raise NCPAY2Error(f"{tensor_name}: invalid tensor SHA-256")
        digest = hashlib.sha256()
        received = 0
        for index, chunk in enumerate(chunks):
            if self._uint(chunk, "chunk_index") != index:
                raise NCPAY2Error(f"{tensor_name}: chunk indexes not sequential")
            local = self._uint(chunk, "archive_offset")
            record_size = self._uint(chunk, "record_bytes")
            absolute = part_start + local
            if local < len(MAGIC) or record_size <= 12 or absolute + record_size > part_end:
                raise NCPAY2Error(f"{tensor_name}: chunk locator outside worker part")
            self.stream.seek(absolute)
            hlen_raw = self.stream.read(4)
            if len(hlen_raw) != 4:
                raise NCPAY2Error(f"{tensor_name}: truncated record header length")
            hlen = struct.unpack("<I", hlen_raw)[0]
            if hlen <= 0 or hlen > MAX_HEADER_BYTES:
                raise NCPAY2Error(f"{tensor_name}: unsafe record header length")
            raw_header = self.stream.read(hlen)
            clen_raw = self.stream.read(8)
            if len(raw_header) != hlen or len(clen_raw) != 8:
                raise NCPAY2Error(f"{tensor_name}: truncated record header")
            try:
                header = json.loads(raw_header)
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise NCPAY2Error(f"{tensor_name}: invalid chunk JSON header") from exc
            clen = struct.unpack("<Q", clen_raw)[0]
            raw_bytes = self._uint(chunk, "raw_bytes")
            if (clen != self._uint(chunk, "compressed_bytes")
                    or clen > MAX_COMPRESSED_CHUNK_BYTES
                    or raw_bytes > MAX_RAW_CHUNK_BYTES
                    or record_size != 4 + hlen + 8 + clen):
                raise NCPAY2Error(f"{tensor_name}: invalid chunk sizes")
            compressed = self.stream.read(clen)
            if len(compressed) != clen:
                raise NCPAY2Error(f"{tensor_name}: truncated compressed chunk")
            expected_header = {
                "tensor": tensor_name,
                "chunk": index,
                "source_offset": self._uint(chunk, "source_offset"),
                "raw_bytes": raw_bytes,
                "compressed_bytes": clen,
                "raw_sha256": chunk.get("raw_sha256"),
                "codec": "zlib",
            }
            if header != expected_header:
                raise NCPAY2Error(f"{tensor_name}: record header/index mismatch")
            header_hash = chunk.get("chunk_header_sha256")
            if not isinstance(header_hash, str) or _sha256(raw_header) != header_hash:
                raise NCPAY2Error(f"{tensor_name}: chunk header hash mismatch")
            decompressor = zlib.decompressobj()
            try:
                raw = decompressor.decompress(compressed, raw_bytes + 1)
                if len(raw) <= raw_bytes:
                    raw += decompressor.flush(raw_bytes + 1 - len(raw))
            except zlib.error as exc:
                raise NCPAY2Error(f"{tensor_name}: zlib decode failed") from exc
            if (len(raw) != raw_bytes or not decompressor.eof
                    or decompressor.unused_data or decompressor.unconsumed_tail):
                raise NCPAY2Error(f"{tensor_name}: decoded chunk length/stream mismatch")
            if _sha256(raw) != chunk.get("raw_sha256"):
                raise NCPAY2Error(f"{tensor_name}: reconstructed chunk hash mismatch")
            if self._uint(chunk, "source_offset") != source_start + received:
                raise NCPAY2Error(f"{tensor_name}: source offsets are not contiguous")
            digest.update(raw)
            received += len(raw)
            yield raw
        if received != source_size:
            raise NCPAY2Error(f"{tensor_name}: reconstructed tensor length mismatch")
        if digest.hexdigest() != expected_tensor_hash:
            raise NCPAY2Error(f"{tensor_name}: reconstructed tensor hash mismatch")

    def read_tensor_range(self, tensor_name: str, offset: int, length: int) -> bytes:
        """Read a verified byte slice by decoding only intersecting archive chunks.

        Each touched chunk is independently authenticated by its header and raw
        SHA-256. A partial read does not claim to have recomputed the full tensor
        SHA-256; full verification remains available through iter_tensor().
        """
        tensor = self.tensors.get(tensor_name)
        if tensor is None:
            raise KeyError(f"tensor not found: {tensor_name}")
        source_size = self._uint(tensor, "source_payload_bytes")
        source_start = self._uint(tensor, "source_payload_start")
        if (type(offset) is not int or type(length) is not int
                or offset < 0 or length <= 0 or offset + length > source_size):
            raise NCPAY2Error(f"{tensor_name}: requested byte range outside tensor")
        chunks = tensor.get("chunks")
        if not isinstance(chunks, list) or not chunks:
            raise NCPAY2Error(f"{tensor_name}: no chunk index")
        worker_id = self._uint(tensor, "worker_id")
        part = self.parts[worker_id]
        part_start = self.data_start + self._uint(part, "data_offset")
        part_end = part_start + self._uint(part, "bytes")

        # Validate the full logical chunk index, but read/decompress only the
        # records intersecting the requested range.
        spans = []
        cursor = 0
        for index, chunk in enumerate(chunks):
            if not isinstance(chunk, dict) or self._uint(chunk, "chunk_index") != index:
                raise NCPAY2Error(f"{tensor_name}: chunk indexes not sequential")
            raw_bytes = self._uint(chunk, "raw_bytes")
            if raw_bytes < 1 or raw_bytes > MAX_RAW_CHUNK_BYTES:
                raise NCPAY2Error(f"{tensor_name}: invalid raw chunk size")
            if self._uint(chunk, "source_offset") != source_start + cursor:
                raise NCPAY2Error(f"{tensor_name}: source offsets are not contiguous")
            chunk_end = cursor + raw_bytes
            if chunk_end > offset and cursor < offset + length:
                spans.append((index, chunk, cursor, chunk_end))
            cursor = chunk_end
        if cursor != source_size:
            raise NCPAY2Error(f"{tensor_name}: chunk index does not cover tensor size")

        output = bytearray()
        for index, chunk, chunk_start, chunk_end in spans:
            local = self._uint(chunk, "archive_offset")
            record_size = self._uint(chunk, "record_bytes")
            absolute = part_start + local
            if (local < len(MAGIC) or record_size <= 12
                    or absolute + record_size > part_end):
                raise NCPAY2Error(f"{tensor_name}: chunk locator outside worker part")
            self.stream.seek(absolute)
            hlen_raw = self.stream.read(4)
            if len(hlen_raw) != 4:
                raise NCPAY2Error(f"{tensor_name}: truncated record header length")
            hlen = struct.unpack("<I", hlen_raw)[0]
            if hlen <= 0 or hlen > MAX_HEADER_BYTES:
                raise NCPAY2Error(f"{tensor_name}: unsafe record header length")
            raw_header = self.stream.read(hlen)
            clen_raw = self.stream.read(8)
            if len(raw_header) != hlen or len(clen_raw) != 8:
                raise NCPAY2Error(f"{tensor_name}: truncated record header")
            try:
                header = json.loads(raw_header)
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise NCPAY2Error(f"{tensor_name}: invalid chunk JSON header") from exc
            clen = struct.unpack("<Q", clen_raw)[0]
            raw_bytes = self._uint(chunk, "raw_bytes")
            if (clen != self._uint(chunk, "compressed_bytes")
                    or clen > MAX_COMPRESSED_CHUNK_BYTES
                    or record_size != 4 + hlen + 8 + clen):
                raise NCPAY2Error(f"{tensor_name}: invalid chunk sizes")
            compressed = self.stream.read(clen)
            if len(compressed) != clen:
                raise NCPAY2Error(f"{tensor_name}: truncated compressed chunk")
            expected_header = {
                "tensor": tensor_name,
                "chunk": index,
                "source_offset": self._uint(chunk, "source_offset"),
                "raw_bytes": raw_bytes,
                "compressed_bytes": clen,
                "raw_sha256": chunk.get("raw_sha256"),
                "codec": "zlib",
            }
            if header != expected_header:
                raise NCPAY2Error(f"{tensor_name}: record header/index mismatch")
            header_hash = chunk.get("chunk_header_sha256")
            if not isinstance(header_hash, str) or _sha256(raw_header) != header_hash:
                raise NCPAY2Error(f"{tensor_name}: chunk header hash mismatch")
            decompressor = zlib.decompressobj()
            try:
                raw = decompressor.decompress(compressed, raw_bytes + 1)
                if len(raw) <= raw_bytes:
                    raw += decompressor.flush(raw_bytes + 1 - len(raw))
            except zlib.error as exc:
                raise NCPAY2Error(f"{tensor_name}: zlib decode failed") from exc
            if (len(raw) != raw_bytes or not decompressor.eof
                    or decompressor.unused_data or decompressor.unconsumed_tail):
                raise NCPAY2Error(f"{tensor_name}: decoded chunk length/stream mismatch")
            if _sha256(raw) != chunk.get("raw_sha256"):
                raise NCPAY2Error(f"{tensor_name}: reconstructed chunk hash mismatch")
            left = max(offset, chunk_start) - chunk_start
            right = min(offset + length, chunk_end) - chunk_start
            output.extend(raw[left:right])

        if len(output) != length:
            raise NCPAY2Error(f"{tensor_name}: requested range was not fully reconstructed")
        return bytes(output)

    def extract_tensor(self, tensor_name: str, output: Path) -> dict[str, Any]:
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_name(output.name + ".part")
        digest = hashlib.sha256()
        written = 0
        try:
            with temporary.open("wb") as stream:
                for block in self.iter_tensor(tensor_name):
                    stream.write(block)
                    digest.update(block)
                    written += len(block)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, output)
        except Exception:
            temporary.unlink(missing_ok=True)
            raise
        return {
            "tensor": tensor_name,
            "bytes": written,
            "sha256": digest.hexdigest(),
            "path": str(output),
            "bit_exact": True,
            "network_required": False,
        }

    def verify(self, limit: int | None = None) -> dict[str, Any]:
        names = self.list_tensors()
        if limit is not None:
            if limit < 1:
                raise ValueError("limit must be positive")
            names = names[:limit]
        total = 0
        for i, name in enumerate(names, 1):
            total += sum(len(block) for block in self.iter_tensor(name))
            if i % 100 == 0:
                print(f"verified {i}/{len(names)} tensors", file=sys.stderr)
        return {
            "status": "PASS_NCPAY2_OFFLINE_VERIFY",
            "tensor_count_verified": len(names),
            "payload_bytes_verified": total,
            "all_verified_tensors_bit_exact": True,
            "network_required": False,
        }

    def close(self) -> None:
        if not self._closed:
            self.stream.close()
            self._closed = True

    def __enter__(self) -> "NCPAY2Reader":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("info")
    listing = sub.add_parser("list")
    listing.add_argument("--limit", type=int, default=100)
    extract = sub.add_parser("extract")
    extract.add_argument("tensor")
    extract.add_argument("output", type=Path)
    verify = sub.add_parser("verify")
    verify.add_argument("--limit", type=int, default=None, help="verify only the first N sorted tensors")
    args = parser.parse_args()
    try:
        with NCPAY2Reader(args.archive) as reader:
            if args.command == "info":
                result = {
                    "schema": reader.manifest["schema"],
                    "tensor_count": len(reader.tensors),
                    "worker_count": len(reader.parts),
                    "raw_weight_payload_bytes": reader.manifest.get("raw_weight_payload_bytes"),
                    "archive_bytes": reader.file_size,
                }
            elif args.command == "list":
                names = reader.list_tensors()
                result = {"tensor_count": len(names), "tensors": names[:args.limit]}
            elif args.command == "extract":
                result = reader.extract_tensor(args.tensor, args.output)
            else:
                result = reader.verify(args.limit)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except (NCPAY2Error, OSError, KeyError, ValueError) as exc:
        print(f"NCPAY2_ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
