#!/usr/bin/env python3
"""Bounded-memory ingestion of pinned Kimi Safetensors payload bytes.

This stage deliberately stores the original tensor bytes as compressed archive
chunks. It does not claim that a tiny metadata map can regenerate arbitrary
weights. Payload compression is measured, and each tensor/chunk has a digest.
The output is self-contained for offline on-demand tensor reconstruction.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import zlib
from pathlib import Path
from typing import Any, BinaryIO

import requests

from neurocore_kimi_ondemand_loader import (
    EXPECTED_INDEX_SHA256, MODEL_ID, REVISION, TensorRangeError,
    KimiOnDemandTensorLoader,
)

MAGIC = b"NCPAY2\0\0"
SCHEMA = "neurocore.kimi.self_contained_weight_payload.v2"
DEFAULT_CHUNK = 8 * 1024 * 1024


class PayloadIngestError(RuntimeError):
    """Checkpoint source, chunk, manifest or archive integrity error."""


def sha256_file(path: Path) -> str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(DEFAULT_CHUNK),b""):
            h.update(block)
    return h.hexdigest()


def write_record(out: BinaryIO, tensor_name: str, chunk_index: int,
                source_offset: int, raw: bytes, level: int) -> dict[str, Any]:
    compressed = zlib.compress(raw, level)
    digest = hashlib.sha256(raw).hexdigest()
    header = json.dumps({
        "tensor": tensor_name, "chunk": chunk_index, "source_offset": source_offset,
        "raw_bytes": len(raw), "compressed_bytes": len(compressed),
        "raw_sha256": digest, "codec": "zlib",
    }, sort_keys=True, separators=(",", ":")).encode()
    archive_offset = out.tell()
    out.write(struct.pack("<I", len(header)))
    out.write(header)
    out.write(struct.pack("<Q", len(compressed)))
    out.write(compressed)
    return {
        "tensor": tensor_name, "chunk_index": chunk_index, "source_offset": source_offset,
        "raw_bytes": len(raw), "compressed_bytes": len(compressed),
        "raw_sha256": digest, "chunk_header_sha256": hashlib.sha256(header).hexdigest(),
        "archive_offset": archive_offset,
        "record_bytes": 4 + len(header) + 8 + len(compressed),
    }

def ingest(catalog_path: Path, output_dir: Path, *, token: str|None,
           worker_count: int, worker_index: int, chunk_bytes: int,
           compression_level: int) -> dict[str,Any]:
    catalog=json.loads(catalog_path.read_text(encoding="utf-8"))
    if catalog.get("schema")!="neurocore.kimi.global_atom_fabric.tensor_map.v1":
        raise PayloadIngestError("unsupported complete tensor map")
    if catalog.get("model_id")!=MODEL_ID or catalog.get("revision")!=REVISION or catalog.get("index_sha256")!=EXPECTED_INDEX_SHA256:
        raise PayloadIngestError("map is not the pinned Kimi revision/index")
    if worker_count!=20 or not 0<=worker_index<20:
        raise PayloadIngestError("full payload pass requires exactly 20 unique worker IDs")
    if chunk_bytes<1024*1024 or compression_level not in range(1,10):
        raise PayloadIngestError("chunk must be >=1MiB and zlib level 1..9")
    output_dir.mkdir(parents=True,exist_ok=True)
    names=sorted(catalog["tensors"])
    assigned=[name for i,name in enumerate(names) if i%20==worker_index]
    part=output_dir/f"kimi-payload-worker-{worker_index:02d}.ncpay.part"
    manifest_path=output_dir/f"kimi-payload-worker-{worker_index:02d}.json"
    max_tensor_bytes=max(int(row["payload_bytes"]) for row in catalog["tensors"].values())
    if max_tensor_bytes < 1:
        raise PayloadIngestError("catalog contains no positive tensor payload sizes")
    # max_tensor_bytes is only a safety ceiling; iter_tensor_bytes still streams
    # source bytes in bounded chunk_bytes blocks and never joins a whole tensor.
    loader=KimiOnDemandTensorLoader(catalog,token=token,cache_bytes=0,
        max_tensor_bytes=max_tensor_bytes,chunk_bytes=chunk_bytes)
    records=[]
    raw_total=compressed_total=0
    with part.open("wb") as out:
        out.write(MAGIC)
        for name in assigned:
            rec=catalog["tensors"][name]
            size=int(rec["payload_bytes"])
            start=int(rec["payload_start"])
            chunk_records=[]
            digest=hashlib.sha256()
            received=0
            for block in loader.iter_tensor_bytes(name):
                digest.update(block); received+=len(block)
                chunk_index=len(chunk_records)
                chunk_records.append(write_record(out,name,chunk_index,
                    start+received-len(block),block,compression_level))
            if received!=size:
                raise PayloadIngestError(f"{name}: fetched {received} of {size} bytes")
            records.append({
                "tensor":name,"worker_id":worker_index,"source_shard":rec["shard"],"dtype":rec["dtype"],
                "shape":rec["shape"],"storage_kind":rec.get("storage_kind","native"),
                "role":rec.get("role"),"layer":rec.get("layer"),"expert":rec.get("expert"),
                "shared_expert":rec.get("shared_expert"),
                "source_payload_start":start,"source_payload_bytes":size,
                "source_payload_sha256":digest.hexdigest(),"chunks":chunk_records,
            })
            raw_total+=size
            compressed_total+=sum(x["compressed_bytes"] for x in chunk_records)
    report={
        "schema":SCHEMA,"status":"PASS_SELF_CONTAINED_WEIGHT_PAYLOAD_WORKER",
        "model_id":MODEL_ID,"source_revision":REVISION,"index_sha256":EXPECTED_INDEX_SHA256,
        "worker_count":20,"worker_id":worker_index,"assigned_tensor_count":len(assigned),
        "tensor_count_ingested":len(records),"raw_weight_payload_bytes":raw_total,
        "zlib_payload_bytes":compressed_total,"compression_ratio_raw_to_zlib":raw_total/max(1,compressed_total),
        "archive_part_bytes":part.stat().st_size,"archive_part_sha256":sha256_file(part),
        "tensor_records":records,"runtime_source_fetch_required_for_ingested_tensors":False,
        "lossless_payload_storage":True,"decoded_tensor_byte_exactness":True,
        "full_model_inference_ready":False,"chunk_bytes":chunk_bytes,"max_tensor_bytes_allowed":max_tensor_bytes,"scope":"one of 20 payload-ingest partitions; no model runtime attached",
    }
    manifest_path.write_text(json.dumps(report,sort_keys=True,indent=2)+"\n",encoding="utf-8")
    return report


def merge(worker_dir: Path, output: Path, *, expected_tensor_count: int = 497340) -> dict[str,Any]:
    paths = sorted(worker_dir.glob("kimi-payload-worker-*.ncpay.part"))
    manifests = sorted(worker_dir.glob("kimi-payload-worker-*.json"))
    if len(paths) != 20 or len(manifests) != 20:
        raise PayloadIngestError("merge requires all 20 worker parts and manifests")
    reports = [json.loads(p.read_text(encoding="utf-8")) for p in manifests]
    by_worker = {int(row.get("worker_id", -1)): row for row in reports}
    parts_by_worker = {int(path.name.split("-")[3].split(".")[0]): path for path in paths}
    if len(by_worker) != 20 or set(by_worker) != set(range(20)):
        raise PayloadIngestError("worker IDs are missing or duplicated")
    if len(parts_by_worker) != 20 or set(parts_by_worker) != set(range(20)):
        raise PayloadIngestError("worker part filenames do not cover IDs 0..19")
    rows = [by_worker[i] for i in range(20)]
    paths = [parts_by_worker[i] for i in range(20)]
    if any(r.get("schema") != SCHEMA for r in rows):
        raise PayloadIngestError("worker payload schema mismatch")
    if any(r.get("source_revision") != REVISION or r.get("index_sha256") != EXPECTED_INDEX_SHA256 for r in rows):
        raise PayloadIngestError("workers used different checkpoint revision/index")
    if any(r.get("status") != "PASS_SELF_CONTAINED_WEIGHT_PAYLOAD_WORKER" for r in rows):
        raise PayloadIngestError("worker archive is not marked complete")
    tensor_names = [t["tensor"] for r in rows for t in r["tensor_records"]]
    if len(tensor_names) != len(set(tensor_names)) or len(tensor_names) != expected_tensor_count:
        raise PayloadIngestError(
            f"tensor coverage mismatch: {len(tensor_names)} unique names, expected {expected_tensor_count}"
        )

    worker_parts = []
    data_cursor = 0
    part_expected_offsets = {i: len(MAGIC) for i in range(20)}
    for report, part in zip(rows, paths):
        if int(report["archive_part_bytes"]) != part.stat().st_size:
            raise PayloadIngestError(f"worker {report['worker_id']}: part size differs from manifest")
        part_hash = sha256_file(part)
        if part_hash != report["archive_part_sha256"]:
            raise PayloadIngestError(f"worker {report['worker_id']}: part SHA-256 differs from manifest")
        with part.open("rb") as stream:
            if stream.read(len(MAGIC)) != MAGIC:
                raise PayloadIngestError(f"worker {report['worker_id']}: invalid NCPAY2 part magic")
        if int(report["assigned_tensor_count"]) != len(report["tensor_records"]):
            raise PayloadIngestError(f"worker {report['worker_id']}: tensor assignment count mismatch")
        for tensor in report["tensor_records"]:
            if int(tensor.get("worker_id", -1)) != int(report["worker_id"]):
                raise PayloadIngestError("tensor worker ID does not match its report")
            if int(tensor["source_payload_bytes"]) <= 0 or not tensor.get("chunks"):
                raise PayloadIngestError(f"{tensor['tensor']}: empty payload/chunk index")
            expected_offset = part_expected_offsets[int(report["worker_id"])]
            chunk_total = 0
            for expected_index, chunk in enumerate(tensor["chunks"]):
                if int(chunk["chunk_index"]) != expected_index:
                    raise PayloadIngestError(f"{tensor['tensor']}: non-sequential chunk indexes")
                if int(chunk["archive_offset"]) != expected_offset:
                    raise PayloadIngestError(f"{tensor['tensor']}: non-contiguous chunk offsets")
                if int(chunk["record_bytes"]) <= 0:
                    raise PayloadIngestError(f"{tensor['tensor']}: invalid chunk record size")
                expected_offset += int(chunk["record_bytes"])
                chunk_total += int(chunk["raw_bytes"])
            if chunk_total != int(tensor["source_payload_bytes"]):
                raise PayloadIngestError(f"{tensor['tensor']}: chunk bytes do not cover tensor")
            part_expected_offsets[int(report["worker_id"])] = expected_offset
        if part_expected_offsets[int(report["worker_id"])] != part.stat().st_size:
            raise PayloadIngestError(f"worker {report['worker_id']}: indexed chunks do not cover the full part")
        worker_parts.append({
            "worker_id": int(report["worker_id"]), "file": part.name,
            "bytes": part.stat().st_size, "sha256": part_hash, "data_offset": data_cursor,
        })
        data_cursor += part.stat().st_size

    output.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema": SCHEMA, "status": "PASS_SELF_CONTAINED_FULL_WEIGHT_PAYLOAD_ARCHIVE",
        "model_id": MODEL_ID, "source_revision": REVISION, "index_sha256": EXPECTED_INDEX_SHA256,
        "worker_count": 20, "tensor_count": len(tensor_names),
        "raw_weight_payload_bytes": sum(int(r["raw_weight_payload_bytes"]) for r in rows),
        "compressed_payload_bytes": sum(int(r["zlib_payload_bytes"]) for r in rows),
        "worker_parts": worker_parts,
        "tensor_records": [t for r in rows for t in r["tensor_records"]],
        "runtime_source_fetch_required": False, "lossless_payload_storage": True,
        "random_access_chunk_index": True,
        "full_model_inference_ready": False,
    }
    tmp = output.with_suffix(output.suffix + ".tmp")
    with tmp.open("wb") as stream:
        stream.write(MAGIC)
        payload = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
        stream.write(struct.pack("<Q", len(payload)))
        stream.write(payload)
        for part in paths:
            with part.open("rb") as src:
                for block in iter(lambda: src.read(DEFAULT_CHUNK), b""):
                    stream.write(block)
    tmp.replace(output)
    report = {k: v for k, v in manifest.items() if k != "tensor_records"}
    report["archive_bytes"] = output.stat().st_size
    report["archive_sha256"] = sha256_file(output)
    report["full_weight_payload_embedded"] = True
    report["full_model_inference_ready"] = False
    output.with_suffix(output.suffix + ".report.json").write_text(
        json.dumps(report, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    return report


class KimiSelfContainedPayloadArchive:
    """Offline random-access NCPAY2 reader using only Python standard library."""

    def __init__(self, archive_path: Path):
        self.path = Path(archive_path)
        self.stream = self.path.open("rb")
        if self.stream.read(len(MAGIC)) != MAGIC:
            raise PayloadIngestError("invalid NCPAY2 magic")
        raw_len = self.stream.read(8)
        if len(raw_len) != 8:
            raise PayloadIngestError("truncated NCPAY2 manifest length")
        manifest_len = struct.unpack("<Q", raw_len)[0]
        if manifest_len <= 0 or manifest_len > 512 * 1024 * 1024:
            raise PayloadIngestError("NCPAY2 manifest exceeds safety limit")
        raw_manifest = self.stream.read(manifest_len)
        if len(raw_manifest) != manifest_len:
            raise PayloadIngestError("truncated NCPAY2 manifest")
        self.manifest = json.loads(raw_manifest)
        if self.manifest.get("schema") != SCHEMA:
            raise PayloadIngestError("unsupported NCPAY2 schema")
        self.data_start = len(MAGIC) + 8 + manifest_len
        self.file_size = self.path.stat().st_size
        self.parts = {int(row["worker_id"]): row for row in self.manifest.get("worker_parts", [])}
        self.tensors = {row["tensor"]: row for row in self.manifest.get("tensor_records", [])}
        if len(self.parts) != 20 or len(self.tensors) != int(self.manifest.get("tensor_count", -1)):
            raise PayloadIngestError("NCPAY2 worker/tensor index is incomplete")
        if self.data_start + sum(int(row["bytes"]) for row in self.parts.values()) != self.file_size:
            raise PayloadIngestError("NCPAY2 data section size mismatch")
        ranges = sorted(
            (int(row["data_offset"]), int(row["data_offset"]) + int(row["bytes"]))
            for row in self.parts.values()
        )
        cursor = 0
        for start, end in ranges:
            if start != cursor or end <= start:
                raise PayloadIngestError("NCPAY2 worker part ranges overlap or have gaps")
            cursor = end

    def list_tensors(self) -> list[str]:
        return sorted(self.tensors)

    def iter_tensor_bytes(self, tensor_name: str):
        tensor = self.tensors.get(tensor_name)
        if tensor is None:
            raise KeyError(f"tensor not found in archive: {tensor_name}")
        part = self.parts.get(int(tensor["worker_id"]))
        if part is None:
            raise PayloadIngestError(f"{tensor_name}: missing worker part")
        digest = hashlib.sha256()
        received = 0
        chunks = tensor.get("chunks", [])
        if not chunks:
            raise PayloadIngestError(f"{tensor_name}: missing chunk index")
        for expected_index, chunk in enumerate(chunks):
            if int(chunk["chunk_index"]) != expected_index:
                raise PayloadIngestError(f"{tensor_name}: invalid chunk order")
            local_offset = int(chunk["archive_offset"])
            record_bytes = int(chunk["record_bytes"])
            part_start = self.data_start + int(part["data_offset"])
            part_end = part_start + int(part["bytes"])
            absolute = part_start + local_offset
            if local_offset < len(MAGIC) or record_bytes <= 12 or absolute + record_bytes > part_end:
                raise PayloadIngestError(f"{tensor_name}: chunk locator escapes worker part")
            self.stream.seek(absolute)
            raw_len = self.stream.read(4)
            if len(raw_len) != 4:
                raise PayloadIngestError(f"{tensor_name}: truncated chunk header length")
            header_len = struct.unpack("<I", raw_len)[0]
            if header_len <= 0 or header_len > 1024 * 1024:
                raise PayloadIngestError(f"{tensor_name}: invalid chunk header length")
            raw_header = self.stream.read(header_len)
            compressed_len_bytes = self.stream.read(8)
            if len(raw_header) != header_len or len(compressed_len_bytes) != 8:
                raise PayloadIngestError(f"{tensor_name}: truncated record header")
            header = json.loads(raw_header)
            compressed_len = struct.unpack("<Q", compressed_len_bytes)[0]
            if (compressed_len != int(chunk["compressed_bytes"]) or compressed_len > 256 * 1024 * 1024
                    or record_bytes != 4 + header_len + 8 + compressed_len):
                raise PayloadIngestError(f"{tensor_name}: compressed length mismatch")
            compressed = self.stream.read(compressed_len)
            if len(compressed) != compressed_len:
                raise PayloadIngestError(f"{tensor_name}: truncated compressed chunk")
            expected_header = {
                "tensor": tensor_name, "chunk": expected_index,
                "source_offset": int(chunk["source_offset"]),
                "raw_bytes": int(chunk["raw_bytes"]),
                "compressed_bytes": int(chunk["compressed_bytes"]),
                "raw_sha256": chunk["raw_sha256"], "codec": "zlib",
            }
            if header != expected_header:
                raise PayloadIngestError(f"{tensor_name}: record header/index mismatch")
            if hashlib.sha256(raw_header).hexdigest() != chunk["chunk_header_sha256"]:
                raise PayloadIngestError(f"{tensor_name}: record header hash mismatch")
            try:
                raw = zlib.decompress(compressed)
            except zlib.error as exc:
                raise PayloadIngestError(f"{tensor_name}: invalid zlib chunk") from exc
            if len(raw) != int(chunk["raw_bytes"]) or hashlib.sha256(raw).hexdigest() != chunk["raw_sha256"]:
                raise PayloadIngestError(f"{tensor_name}: reconstructed chunk hash mismatch")
            if int(chunk["source_offset"]) != int(tensor["source_payload_start"]) + received:
                raise PayloadIngestError(f"{tensor_name}: source offsets are not contiguous")
            digest.update(raw)
            received += len(raw)
            yield raw
        if received != int(tensor["source_payload_bytes"]):
            raise PayloadIngestError(f"{tensor_name}: tensor byte count mismatch")
        if digest.hexdigest() != tensor["source_payload_sha256"]:
            raise PayloadIngestError(f"{tensor_name}: tensor SHA-256 mismatch")

    def extract_tensor(self, tensor_name: str, output_path: Path) -> dict[str, Any]:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = output_path.with_name(output_path.name + ".part")
        digest = hashlib.sha256()
        written = 0
        try:
            with temporary.open("wb") as stream:
                for block in self.iter_tensor_bytes(tensor_name):
                    stream.write(block)
                    digest.update(block)
                    written += len(block)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, output_path)
        except Exception:
            temporary.unlink(missing_ok=True)
            raise
        return {"tensor": tensor_name, "bytes": written, "sha256": digest.hexdigest(),
                "output": str(output_path), "bit_exact": True, "source_fetch_required": False}

    def close(self) -> None:
        self.stream.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

def main()->int:
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    w=sub.add_parser("worker")
    w.add_argument("--catalog",type=Path,required=True);w.add_argument("--output-dir",type=Path,required=True)
    w.add_argument("--worker-count",type=int,default=20);w.add_argument("--worker-index",type=int,required=True)
    w.add_argument("--chunk-bytes",type=int,default=DEFAULT_CHUNK);w.add_argument("--compression-level",type=int,default=6)
    w.add_argument("--token",default=None)
    m=sub.add_parser("merge");m.add_argument("--worker-dir",type=Path,required=True);m.add_argument("--output",type=Path,required=True);m.add_argument("--expected-tensor-count",type=int,default=497340)
    a=parser.parse_args()
    result=ingest(a.catalog,a.output_dir,token=a.token,worker_count=a.worker_count,worker_index=a.worker_index,
      chunk_bytes=a.chunk_bytes,compression_level=a.compression_level) if a.command=="worker" else merge(a.worker_dir,a.output,expected_tensor_count=a.expected_tensor_count)
    print(json.dumps(result,sort_keys=True,indent=2));return 0
if __name__=="__main__": raise SystemExit(main())
