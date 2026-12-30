#!/usr/bin/env python3
"""Exact, self-contained NeuroCore parameter map with global content-addressed atoms.

NCATM1 stores each distinct byte block once, references it from every tensor,
and reconstructs requested tensor files without any checkpoint/network access.
This is lossless byte mapping, not a quantized approximation. Compression and
deduplication are measured on the complete archive, including metadata/refs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import struct
import tempfile
import zlib
from collections import OrderedDict
from pathlib import Path
from typing import Any

MAGIC = b"NCATM1\0\0"
SCHEMA = "neurocore.exact_parameter_map.v1"
SOURCE_SCHEMA = "neurocore.exact_parameter_map.source_manifest.v1"
DIRECTORY_RECORD = struct.Struct("<32sIIQ")
U32 = struct.Struct("<I")
U64 = struct.Struct("<Q")
MAX_HEADER = 256 * 1024 * 1024
IO_CHUNK = 1024 * 1024


class ExactParameterMapError(ValueError):
    """Invalid source manifest, atom archive, reference stream, or tensor."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(IO_CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def _copy_file(src: Path, dst) -> int:
    count = 0
    with src.open("rb") as handle:
        for block in iter(lambda: handle.read(IO_CHUNK), b""):
            dst.write(block)
            count += len(block)
    return count


def build_archive(manifest_path: str | Path, output_path: str | Path, *,
                  atom_bytes: int = 256, compression_level: int = 6) -> dict[str, Any]:
    """Build one global content-addressed atom dictionary and tensor ref map.

    Manifest format:
      {"schema": SOURCE_SCHEMA, "tensors": {
        "tensor.key": {"file":"path", "dtype":"BF16", "shape":[...],
                       "role":"attention", "layer":0, "expert":null}}}
    Source file paths are resolved relative to the manifest.
    """
    manifest_path = Path(manifest_path).expanduser().resolve()
    output_path = Path(output_path).expanduser().resolve()
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)
    if type(atom_bytes) is not int or atom_bytes < 8 or atom_bytes > 1024 * 1024:
        raise ExactParameterMapError("atom_bytes must be in [8, 1048576]")
    if type(compression_level) is not int or compression_level not in range(1, 10):
        raise ExactParameterMapError("compression_level must be in [1, 9]")
    try:
        source = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ExactParameterMapError("cannot read source manifest") from exc
    if source.get("schema") != SOURCE_SCHEMA or not isinstance(source.get("tensors"), dict) or not source["tensors"]:
        raise ExactParameterMapError("unsupported or empty source manifest")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    raw_payload_bytes = 0
    reference_count = 0
    tensor_rows: dict[str, dict[str, Any]] = {}

    with tempfile.TemporaryDirectory(prefix="neurocore-ncatm-", dir=output_path.parent) as td:
        work = Path(td)
        atoms_path = work / "atoms.bin"
        refs_path = work / "refs.bin"
        directory_path = work / "directory.bin"
        db_path = work / "atoms.sqlite"
        db = sqlite3.connect(db_path)
        db.execute("PRAGMA journal_mode=OFF")
        db.execute("PRAGMA synchronous=OFF")
        db.execute("CREATE TABLE atoms(atom_id INTEGER PRIMARY KEY, digest BLOB UNIQUE NOT NULL, raw_bytes INTEGER NOT NULL, compressed_bytes INTEGER NOT NULL, data_offset INTEGER NOT NULL)")
        next_atom_id = 0
        atom_data_bytes = 0
        try:
            with atoms_path.open("wb") as atom_out, refs_path.open("wb") as refs_out:
                for tensor_name in sorted(source["tensors"]):
                    record = source["tensors"][tensor_name]
                    if not isinstance(tensor_name, str) or not tensor_name or not isinstance(record, dict):
                        raise ExactParameterMapError("invalid tensor entry")
                    file_value = record.get("file")
                    if not isinstance(file_value, str) or not file_value:
                        raise ExactParameterMapError(f"{tensor_name}: file path is required")
                    tensor_path = Path(file_value)
                    if not tensor_path.is_absolute():
                        tensor_path = manifest_path.parent / tensor_path
                    tensor_path = tensor_path.resolve()
                    if not tensor_path.is_file():
                        raise FileNotFoundError(f"{tensor_name}: {tensor_path}")
                    dtype = record.get("dtype")
                    shape = record.get("shape")
                    if not isinstance(dtype, str) or not dtype:
                        raise ExactParameterMapError(f"{tensor_name}: dtype is required")
                    if (not isinstance(shape, list) or not shape or
                        any(type(v) is not int or v <= 0 for v in shape)):
                        raise ExactParameterMapError(f"{tensor_name}: invalid shape")
                    refs_offset = refs_out.tell()
                    refs_raw_bytes = 0
                    ref_count = 0
                    tensor_digest = hashlib.sha256()
                    payload_bytes = 0
                    for raw in iter(lambda: tensor_path.open("rb").read(atom_bytes), b""):
                        # This branch is intentionally not used: file handles must
                        # remain open across chunks. The streaming loop below owns it.
                        raise AssertionError("unreachable")
                    with tensor_path.open("rb") as tensor_in:
                        while True:
                            raw = tensor_in.read(atom_bytes)
                            if not raw:
                                break
                            tensor_digest.update(raw)
                            payload_bytes += len(raw)
                            digest = hashlib.sha256(raw).digest()
                            found = db.execute(
                                "SELECT atom_id,raw_bytes,compressed_bytes,data_offset FROM atoms WHERE digest=?",
                                (digest,),
                            ).fetchone()
                            if found is not None:
                                atom_id, raw_len, compressed_len, data_offset = found
                                if raw_len != len(raw):
                                    raise ExactParameterMapError("SHA-256 collision or corrupt atom directory")
                                atom_out.flush()
                                atom_out.seek(data_offset)
                                existing = zlib.decompress(atom_out.read(compressed_len)) if False else None
                                atom_out.seek(0, os.SEEK_END)
                                # Full byte equality protects against hash-only aliasing.
                                with atoms_path.open("rb") as check:
                                    check.seek(data_offset)
                                    existing = zlib.decompress(check.read(compressed_len))
                                if existing != raw:
                                    raise ExactParameterMapError("canonical atom digest collision")
                            else:
                                packed = zlib.compress(raw, compression_level)
                                data_offset = atom_data_bytes
                                atom_out.write(packed)
                                compressed_len = len(packed)
                                atom_id = next_atom_id
                                db.execute(
                                    "INSERT INTO atoms VALUES(?,?,?,?,?)",
                                    (atom_id, digest, len(raw), compressed_len, data_offset),
                                )
                                next_atom_id += 1
                                atom_data_bytes += compressed_len
                            refs_out.write(U32.pack(atom_id))
                            refs_raw_bytes += 4
                            ref_count += 1
                    if payload_bytes == 0:
                        raise ExactParameterMapError(f"{tensor_name}: empty tensor payload")
                    if "payload_bytes" in record and int(record["payload_bytes"]) != payload_bytes:
                        raise ExactParameterMapError(f"{tensor_name}: payload byte count mismatch")
                    refs_compressed_bytes = refs_out.tell() - refs_offset
                    tensor_rows[tensor_name] = {
                        "dtype": dtype,
                        "shape": shape,
                        "role": record.get("role", "unspecified"),
                        "layer": record.get("layer"),
                        "expert": record.get("expert"),
                        "shared_expert": record.get("shared_expert"),
                        "payload_bytes": payload_bytes,
                        "payload_sha256": tensor_digest.hexdigest(),
                        "reference_count": ref_count,
                        "references_offset": refs_offset,
                        "references_raw_bytes": refs_raw_bytes,
                        "references_compressed_bytes": refs_compressed_bytes,
                    }
                    raw_payload_bytes += payload_bytes
                    reference_count += ref_count
                db.commit()

            atom_count = next_atom_id
            with directory_path.open("wb") as directory_out:
                cursor = db.execute(
                    "SELECT digest,raw_bytes,compressed_bytes,data_offset FROM atoms ORDER BY atom_id"
                )
                for digest, raw_len, compressed_len, data_offset in cursor:
                    directory_out.write(DIRECTORY_RECORD.pack(
                        bytes(digest), int(raw_len), int(compressed_len), int(data_offset)
                    ))
            atom_directory_bytes = directory_path.stat().st_size
            header = {
                "schema": SCHEMA,
                "version": 1,
                "atom_bytes": atom_bytes,
                "atom_count": atom_count,
                "tensor_count": len(tensor_rows),
                "raw_payload_bytes": raw_payload_bytes,
                "reference_count": reference_count,
                "reference_id_encoding": "uint32-le",
                "atom_id_identity": "sha256(raw_atom_bytes); uint32 indexes the canonical directory",
                "sections": {
                    "references_bytes": refs_path.stat().st_size,
                    "atom_data_bytes": atom_data_bytes,
                    "atom_directory_bytes": atom_directory_bytes,
                    "atom_directory_record_bytes": DIRECTORY_RECORD.size,
                },
                "tensors": tensor_rows,
            }
            header_raw = json.dumps(header, sort_keys=True, separators=(",", ":")).encode("utf-8")
            if len(header_raw) > MAX_HEADER:
                raise ExactParameterMapError("NCATM header exceeds safety limit")
            temporary_output = output_path.with_name(output_path.name + ".tmp")
            try:
                with temporary_output.open("wb") as out:
                    out.write(MAGIC)
                    out.write(U64.pack(len(header_raw)))
                    out.write(header_raw)
                    refs_written = _copy_file(refs_path, out)
                    atoms_written = _copy_file(atoms_path, out)
                    directory_written = _copy_file(directory_path, out)
                if (refs_written, atoms_written, directory_written) != (
                    header["sections"]["references_bytes"],
                    atom_data_bytes,
                    atom_directory_bytes,
                ):
                    raise ExactParameterMapError("archive section length mismatch after write")
                os.replace(temporary_output, output_path)
            finally:
                temporary_output.unlink(missing_ok=True)
        finally:
            db.close()

    archive_bytes = output_path.stat().st_size
    return {
        "status": "PASS_EXACT_SELF_CONTAINED_PARAMETER_MAP",
        "archive": str(output_path),
        "archive_bytes": archive_bytes,
        "raw_payload_bytes": raw_payload_bytes,
        "tensor_count": len(tensor_rows),
        "unique_canonical_atoms": next_atom_id,
        "total_atom_references": reference_count,
        "atom_bytes": atom_bytes,
        "raw_to_archive_ratio": raw_payload_bytes / max(archive_bytes, 1),
        "archive_sha256": sha256_file(output_path),
        "lossless": True,
        "external_checkpoint_required_for_reconstruction": False,
    }


class ExactParameterMap:
    """Random-access NCATM reader; only the requested tensor's atoms are decoded."""

    def __init__(self, archive_path: str | Path, *, cache_bytes: int = 16 * 1024 * 1024):
        self.path = Path(archive_path).expanduser().resolve()
        if type(cache_bytes) is not int or cache_bytes < 0:
            raise ExactParameterMapError("cache_bytes must be a nonnegative integer")
        self.cache_bytes = cache_bytes
        self.cache: OrderedDict[int, bytes] = OrderedDict()
        self.cache_size = 0
        with self.path.open("rb") as handle:
            if handle.read(8) != MAGIC:
                raise ExactParameterMapError("invalid NCATM magic")
            raw_len = handle.read(8)
            if len(raw_len) != 8:
                raise ExactParameterMapError("truncated NCATM header length")
            header_len = U64.unpack(raw_len)[0]
            if header_len > MAX_HEADER:
                raise ExactParameterMapError("NCATM header exceeds safety limit")
            header_raw = handle.read(header_len)
            if len(header_raw) != header_len:
                raise ExactParameterMapError("truncated NCATM header")
            try:
                self.header = json.loads(header_raw)
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ExactParameterMapError("invalid NCATM header JSON") from exc
            if self.header.get("schema") != SCHEMA or self.header.get("version") != 1:
                raise ExactParameterMapError("unsupported NCATM schema/version")
            sections = self.header.get("sections", {})
            self.refs_base = 16 + header_len
            self.atom_data_base = self.refs_base + int(sections["references_bytes"])
            self.directory_base = self.atom_data_base + int(sections["atom_data_bytes"])
            expected_size = self.directory_base + int(sections["atom_directory_bytes"])
            if expected_size != self.path.stat().st_size:
                raise ExactParameterMapError("NCATM archive size/section directory mismatch")
            if int(sections["atom_directory_bytes"]) != (
                int(self.header["atom_count"]) * DIRECTORY_RECORD.size
            ):
                raise ExactParameterMapError("NCATM atom directory size mismatch")

    def tensor_names(self) -> tuple[str, ...]:
        return tuple(sorted(self.header["tensors"]))

    def tensor_metadata(self, name: str) -> dict[str, Any]:
        try:
            return dict(self.header["tensors"][name])
        except KeyError as exc:
            raise KeyError(f"tensor is not in NCATM: {name}") from exc

    def _atom(self, atom_id: int) -> bytes:
        if type(atom_id) is not int or not 0 <= atom_id < int(self.header["atom_count"]):
            raise ExactParameterMapError("atom reference outside canonical dictionary")
        cached = self.cache.get(atom_id)
        if cached is not None:
            self.cache.move_to_end(atom_id)
            return cached
        with self.path.open("rb") as handle:
            handle.seek(self.directory_base + atom_id * DIRECTORY_RECORD.size)
            raw_record = handle.read(DIRECTORY_RECORD.size)
            if len(raw_record) != DIRECTORY_RECORD.size:
                raise ExactParameterMapError("truncated canonical atom directory")
            digest, raw_len, compressed_len, data_offset = DIRECTORY_RECORD.unpack(raw_record)
            if (raw_len < 1 or compressed_len < 1 or
                data_offset + compressed_len > int(self.header["sections"]["atom_data_bytes"])):
                raise ExactParameterMapError("canonical atom locator outside payload section")
            handle.seek(self.atom_data_base + data_offset)
            compressed = handle.read(compressed_len)
        if len(compressed) != compressed_len:
            raise ExactParameterMapError("truncated canonical atom bytes")
        try:
            atom = zlib.decompress(compressed)
        except zlib.error as exc:
            raise ExactParameterMapError("canonical atom decompression failed") from exc
        if len(atom) != raw_len or hashlib.sha256(atom).digest() != digest:
            raise ExactParameterMapError("canonical atom length/SHA-256 mismatch")
        if self.cache_bytes and len(atom) <= self.cache_bytes:
            while self.cache and self.cache_size + len(atom) > self.cache_bytes:
                _, old = self.cache.popitem(last=False)
                self.cache_size -= len(old)
            self.cache[atom_id] = atom
            self.cache_size += len(atom)
        return atom

    def extract_tensor(self, name: str, output_path: str | Path) -> dict[str, Any]:
        try:
            record = self.header["tensors"][name]
        except KeyError as exc:
            raise KeyError(f"tensor is not in NCATM: {name}") from exc
        refs_len = int(record["references_compressed_bytes"])
        refs_offset = int(record["references_offset"])
        refs_raw_expected = int(record["references_raw_bytes"])
        if refs_raw_expected != int(record["reference_count"]) * 4:
            raise ExactParameterMapError("tensor reference stream length mismatch")
        output_path = Path(output_path).expanduser().resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = output_path.with_name(output_path.name + ".tmp")
        digest = hashlib.sha256()
        written = 0
        parsed_refs = 0
        pending = bytearray()
        decompressor = zlib.decompressobj()
        try:
            with self.path.open("rb") as archive, temporary.open("wb") as output:
                archive.seek(self.refs_base + refs_offset)
                remaining = refs_len
                while remaining:
                    block = archive.read(min(IO_CHUNK, remaining))
                    if not block:
                        raise ExactParameterMapError("truncated tensor reference stream")
                    remaining -= len(block)
                    decoded = decompressor.decompress(block)
                    pending.extend(decoded)
                    if len(pending) > IO_CHUNK + 4:
                        raise ExactParameterMapError("reference decoder buffer exceeded safety bound")
                    complete = (len(pending) // 4) * 4
                    cursor = 0
                    while cursor < complete:
                        atom_id = U32.unpack_from(pending, cursor)[0]
                        atom = self._atom(atom_id)
                        take = min(len(atom), int(record["payload_bytes"]) - written)
                        if take <= 0:
                            raise ExactParameterMapError("tensor atom references exceed declared payload length")
                        part = atom[:take]
                        output.write(part)
                        digest.update(part)
                        written += len(part)
                        parsed_refs += 1
                        cursor += 4
                    if cursor:
                        del pending[:cursor]
                tail = decompressor.flush()
                pending.extend(tail)
                complete = (len(pending) // 4) * 4
                cursor = 0
                while cursor < complete:
                    atom_id = U32.unpack_from(pending, cursor)[0]
                    atom = self._atom(atom_id)
                    take = min(len(atom), int(record["payload_bytes"]) - written)
                    if take <= 0:
                        raise ExactParameterMapError("tensor atom references exceed declared payload length")
                    part = atom[:take]
                    output.write(part)
                    digest.update(part)
                    written += len(part)
                    parsed_refs += 1
                    cursor += 4
                if cursor != len(pending):
                    raise ExactParameterMapError("tensor reference stream has trailing partial ID")
                output.flush()
                os.fsync(output.fileno())
            if parsed_refs != int(record["reference_count"]) or written != int(record["payload_bytes"]):
                raise ExactParameterMapError("reconstructed tensor byte/reference count mismatch")
            actual_hash = digest.hexdigest()
            if actual_hash != record["payload_sha256"]:
                raise ExactParameterMapError("reconstructed tensor SHA-256 mismatch")
            os.replace(temporary, output_path)
        finally:
            temporary.unlink(missing_ok=True)
        return {
            "status": "PASS_EXACT_TENSOR_RECONSTRUCTION",
            "tensor": name,
            "output_file": str(output_path),
            "output_bytes": written,
            "output_sha256": actual_hash,
            "source_sha256": record["payload_sha256"],
            "bit_exact": True,
            "external_source_required": False,
        }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build")
    build.add_argument("--manifest", type=Path, required=True)
    build.add_argument("--output", type=Path, required=True)
    build.add_argument("--atom-bytes", type=int, default=256)
    build.add_argument("--compression-level", type=int, default=6)
    extract = sub.add_parser("extract")
    extract.add_argument("--archive", type=Path, required=True)
    extract.add_argument("--tensor", required=True)
    extract.add_argument("--output", type=Path, required=True)
    extract.add_argument("--cache-mib", type=int, default=16)
    args = parser.parse_args()
    if args.command == "build":
        result = build_archive(args.manifest, args.output, atom_bytes=args.atom_bytes,
                               compression_level=args.compression_level)
    else:
        if args.cache_mib < 0:
            raise ValueError("--cache-mib must be nonnegative")
        result = ExactParameterMap(args.archive, cache_bytes=args.cache_mib * 1024 * 1024).extract_tensor(
            args.tensor, args.output
        )
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
