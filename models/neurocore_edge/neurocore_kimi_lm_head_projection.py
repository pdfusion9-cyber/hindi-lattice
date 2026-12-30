#!/usr/bin/env python3
"""Stream the pinned Kimi BF16 LM head by exact Safetensors row ranges.

The full 163840x7168 output matrix is never loaded into RAM or written back.
Only the streamed source rows and the final 163840 FP32 logits vector are stored.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
import requests

from kimi_full_model_map_codec import decode_full_model_map
from neurocore_kda_real_layer_smoke import (
    HIDDEN_SIZE, MODEL_ID, REVISION, fetch_verified_header,
)
from kimi_k31_neurocore_adapter import fetch_real_embedding_rows

LM_HEAD_TENSOR = "language_model.lm_head.weight"
EMBEDDING_TENSOR = "language_model.model.embed_tokens.weight"
VOCAB_SIZE = 163840
ROW_BYTES = HIDDEN_SIZE * 2
MAX_ATTEMPTS = 5


class LMHeadProjectionError(RuntimeError):
    pass


def bf16_to_float32_matrix(payload: bytes, rows: int, hidden_size: int = HIDDEN_SIZE) -> np.ndarray:
    expected = rows * hidden_size * 2
    if not isinstance(payload, bytes) or len(payload) != expected:
        raise LMHeadProjectionError(f"BF16 payload length mismatch: {len(payload) if isinstance(payload, bytes) else 'non-bytes'} != {expected}")
    words = np.frombuffer(payload, dtype="<u2")
    values = (words.astype(np.uint32) << 16).view(np.float32)
    matrix = values.reshape(rows, hidden_size)
    if not np.isfinite(matrix).all():
        raise LMHeadProjectionError("decoded BF16 matrix contains non-finite values")
    return matrix


def project_bf16_chunk(payload: bytes, hidden: np.ndarray, rows: int) -> np.ndarray:
    vector = np.asarray(hidden, dtype=np.float32)
    if vector.shape != (HIDDEN_SIZE,) or not np.isfinite(vector).all():
        raise LMHeadProjectionError("decoder hidden vector must be finite [7168]")
    matrix = bf16_to_float32_matrix(payload, rows, HIDDEN_SIZE)
    result = np.matmul(matrix, vector)
    if result.shape != (rows,) or not np.isfinite(result).all():
        raise LMHeadProjectionError("LM-head chunk logits are invalid")
    return result.astype(np.float32, copy=False)


def stable_top_indices(logits: np.ndarray, count: int = 10) -> list[int]:
    values = np.asarray(logits, dtype=np.float32)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise LMHeadProjectionError("logits must be a finite non-empty vector")
    if type(count) is not int or not 1 <= count <= len(values):
        raise LMHeadProjectionError("top-k count outside logits vocabulary")
    # Stable descending sort: ties keep lower vocabulary IDs first.
    return np.argsort(-values, kind="stable")[:count].astype(np.int64).tolist()


def _read_exact_range(
    session: requests.Session,
    url: str,
    *,
    start: int,
    end_exclusive: int,
    total: int,
    token: str | None,
) -> tuple[bytes, str]:
    if not (0 <= start < end_exclusive <= total):
        raise LMHeadProjectionError("requested row range is outside the pinned shard")
    expected_length = end_exclusive - start
    expected_content_range = f"bytes {start}-{end_exclusive - 1}/{total}"
    headers = {
        "Range": f"bytes={start}-{end_exclusive - 1}",
        "Accept-Encoding": "identity",
        "User-Agent": "NeuroCore-Kimi-LMHead/1.0",
    }
    if token:
        headers["Authorization"] = "Bearer " + token
    url_error: BaseException | None = None
    for attempt in range(MAX_ATTEMPTS):
        response = None
        try:
            response = session.get(url, headers=headers, timeout=(20, 180), stream=True)
            status = int(response.status_code)
            if status in (408, 425, 429, 500, 502, 503, 504):
                raise requests.RequestException(f"transient range HTTP {status}")
            if status != 206:
                raise LMHeadProjectionError(
                    f"source did not honor LM-head byte range (HTTP {status}); full shard fallback forbidden"
                )
            actual = response.headers.get("Content-Range")
            if actual != expected_content_range:
                raise LMHeadProjectionError(
                    f"LM-head Content-Range mismatch: {actual!r} != {expected_content_range!r}"
                )
            content_length = response.headers.get("Content-Length")
            if content_length is not None and int(content_length) != expected_length:
                raise LMHeadProjectionError("LM-head Content-Length mismatch")
            chunks = []
            received = 0
            digest = hashlib.sha256()
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    received += len(chunk)
                    if received > expected_length:
                        raise LMHeadProjectionError("LM-head range response exceeded requested bytes")
                    digest.update(chunk)
                    chunks.append(chunk)
            if received != expected_length:
                raise requests.RequestException(
                    f"LM-head range truncated: {received} != {expected_length}"
                )
            return b"".join(chunks), digest.hexdigest()
        except LMHeadProjectionError:
            raise
        except (requests.RequestException, OSError) as exc:
            url_error = exc
            if attempt + 1 < MAX_ATTEMPTS:
                time.sleep(min(2 ** attempt, 12))
        finally:
            if response is not None:
                response.close()
    raise LMHeadProjectionError(f"LM-head range failed after {MAX_ATTEMPTS} attempts: {url_error}")


def _load_hidden_vector(path: Path) -> tuple[np.ndarray, dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("model_id") != MODEL_ID or payload.get("revision") != REVISION:
        raise LMHeadProjectionError("decoder output vector model/revision mismatch")
    if payload.get("status") not in {
        "PASS_REAL_KIMI_93_LAYER_INCREMENTAL_DECODER_VECTORS",
        "PASS_REAL_KIMI_93_LAYER_STATE_RESUME_ONE_TOKEN_OUTPUT_VECTOR",
        "PASS_REAL_KIMI_93_LAYER_DECODER_OUTPUT_VECTOR",
    }:
        raise LMHeadProjectionError("input is not a verified real Kimi decoder output vector")
    rows = payload.get("vectors")
    if rows is None and isinstance(payload.get("vector"), list):
        rows = [payload["vector"]]
    if not isinstance(rows, list) or len(rows) != 1 or not isinstance(rows[0], list):
        raise LMHeadProjectionError("exactly one [7168] decoder output vector is required")
    vector = np.asarray(rows[0], dtype=np.float32)
    if vector.shape != (HIDDEN_SIZE,) or not np.isfinite(vector).all():
        raise LMHeadProjectionError("decoder output vector shape/finite check failed")
    digest = hashlib.sha256(vector.astype("<f4", copy=False).tobytes()).hexdigest()
    return vector, {
        "input_token_ids": payload.get("input_token_ids", payload.get("token_ids", [payload.get("input_token_id")])),
        "decoder_vector_sha256": payload.get("decoder_vector_sha256s", [payload.get("vector_sha256", digest)])[0],
        "vector_sha256_float32": digest,
        "state_checkpoint": payload.get("state_checkpoint"),
    }


def run_projection(
    *,
    map_path: Path,
    vector_path: Path,
    output_logits_path: Path,
    output_next_token_path: Path,
    output_report_path: Path,
    cache_dir: Path,
    token: str | None,
    rows_per_chunk: int,
    top_k: int,
) -> dict[str, Any]:
    if type(rows_per_chunk) is not int or not 1 <= rows_per_chunk <= 4096:
        raise LMHeadProjectionError("rows_per_chunk must be within 1..4096")
    catalog = decode_full_model_map(map_path)
    if catalog.get("model_id") != MODEL_ID or catalog.get("revision") != REVISION:
        raise LMHeadProjectionError("NCMAP model identity/revision mismatch")
    record = catalog.get("tensors", {}).get(LM_HEAD_TENSOR)
    expected_bytes = VOCAB_SIZE * ROW_BYTES
    if not isinstance(record, dict):
        raise LMHeadProjectionError("pinned model map is missing language_model.lm_head.weight")
    if (
        record.get("name") != LM_HEAD_TENSOR
        or record.get("layer") is not None
        or record.get("expert") is not None
        or record.get("role") != "output_head"
        or record.get("dtype") != "BF16"
        or record.get("storage_kind") != "native"
        or record.get("shape") != [VOCAB_SIZE, HIDDEN_SIZE]
        or int(record.get("payload_bytes", -1)) != expected_bytes
    ):
        raise LMHeadProjectionError("LM-head tensor contract differs from pinned [163840,7168] BF16")
    shard_name = record["shard"]
    shard = catalog["shards"][shard_name]
    start_tensor = int(record["payload_start"])
    end_tensor = int(record["payload_end"])
    total_shard = int(shard["shard_size"])
    if (
        start_tensor < int(shard["data_start"])
        or end_tensor - start_tensor != expected_bytes
        or end_tensor > total_shard
        or int(record["data_offsets"][0]) != start_tensor - int(shard["data_start"])
    ):
        raise LMHeadProjectionError("LM-head absolute byte range does not reconcile with NCMAP")
    header_path = fetch_verified_header(catalog, shard_name, cache_dir, token)
    if hashlib.sha256(header_path.read_bytes()).hexdigest() != shard.get("header_sha256"):
        raise LMHeadProjectionError("LM-head Safetensors header hash mismatch")

    hidden, input_meta = _load_hidden_vector(vector_path)
    logits = np.empty(VOCAB_SIZE, dtype=np.float32)
    chunk_reports = []
    session = requests.Session()
    url = f"https://huggingface.co/{MODEL_ID}/resolve/{REVISION}/{shard_name}"
    try:
        for first_row in range(0, VOCAB_SIZE, rows_per_chunk):
            row_count = min(rows_per_chunk, VOCAB_SIZE - first_row)
            start = start_tensor + first_row * ROW_BYTES
            end_exclusive = start + row_count * ROW_BYTES
            payload, digest = _read_exact_range(
                session, url, start=start, end_exclusive=end_exclusive,
                total=total_shard, token=token,
            )
            chunk_logits = project_bf16_chunk(payload, hidden, row_count)
            logits[first_row:first_row + row_count] = chunk_logits
            chunk_reports.append({
                "first_token_id": first_row,
                "last_token_id": first_row + row_count - 1,
                "payload_bytes": len(payload),
                "payload_sha256": digest,
                "content_range": [start, end_exclusive - 1],
            })
    finally:
        session.close()

    if not np.isfinite(logits).all():
        raise LMHeadProjectionError("full vocabulary logits contain non-finite values")
    top_ids = stable_top_indices(logits, top_k)
    max_logit = float(np.max(logits))
    logsumexp = max_logit + math.log(float(np.exp(logits.astype(np.float64) - max_logit).sum()))
    output_logits_path.parent.mkdir(parents=True, exist_ok=True)
    logits.astype("<f4", copy=False).tofile(output_logits_path)
    logits_digest = hashlib.sha256(output_logits_path.read_bytes()).hexdigest()

    from kimi_k31_neurocore_adapter import fetch_real_embedding_rows
    embedding = fetch_real_embedding_rows(
        catalog, {}, [top_ids[0]], token=token, max_gap_rows=0, include_vectors=True,
    )
    row = embedding["rows"].get(str(top_ids[0]))
    next_vector = embedding.get("vectors", {}).get(str(top_ids[0]))
    if not isinstance(row, dict) or not isinstance(next_vector, list) or len(next_vector) != HIDDEN_SIZE:
        raise LMHeadProjectionError("greedy next-token embedding row lookup failed")
    packed = (np.asarray(next_vector, dtype=np.float32).view(np.uint32) >> 16).astype("<u2").tobytes()
    if hashlib.sha256(packed).hexdigest() != row.get("sha256"):
        raise LMHeadProjectionError("greedy token embedding row SHA-256 mismatch")
    next_payload = {
        "model_id": MODEL_ID,
        "revision": REVISION,
        "source_tensor": EMBEDDING_TENSOR,
        "source_dtype": "BF16",
        "token_id": top_ids[0],
        "source_row_sha256": row["sha256"],
        "vector": next_vector,
    }
    output_next_token_path.parent.mkdir(parents=True, exist_ok=True)
    output_next_token_path.write_text(
        json.dumps(next_payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n",
        encoding="utf-8",
    )
    report = {
        "status": "PASS_KIMI_FULL_VOCABULARY_LM_HEAD_GREEDY_PROJECTION",
        "model_id": MODEL_ID,
        "revision": REVISION,
        "input": input_meta,
        "lm_head_tensor": LM_HEAD_TENSOR,
        "lm_head_source_shard": shard_name,
        "lm_head_shape": [VOCAB_SIZE, HIDDEN_SIZE],
        "lm_head_dtype": "BF16",
        "lm_head_storage_kind": "native",
        "rows_projected": VOCAB_SIZE,
        "vocabulary_size": VOCAB_SIZE,
        "source_payload_bytes_read": expected_bytes,
        "rows_per_chunk": rows_per_chunk,
        "chunk_count": len(chunk_reports),
        "chunk_reports": chunk_reports,
        "logits_dtype": "float32",
        "logits_file": str(output_logits_path),
        "logits_bytes": output_logits_path.stat().st_size,
        "logits_sha256": logits_digest,
        "top_tokens": [
            {"token_id": index, "logit": float(logits[index])}
            for index in top_ids
        ],
        "greedy_next_token_id": top_ids[0],
        "greedy_next_token_logit": float(logits[top_ids[0]]),
        "logsumexp": logsumexp,
        "next_token_embedding_sha256": row["sha256"],
        "next_token_embedding_dimensions": [HIDDEN_SIZE],
        "next_token_input_file": str(output_next_token_path),
        "full_vocabulary_logits_executed": True,
        "next_token_greedy_selected": True,
        "weights_compressed_or_modified": False,
        "training_or_weight_transfer_performed": False,
        "autoregressive_decoder_step_executed": False,
    }
    output_report_path.parent.mkdir(parents=True, exist_ok=True)
    output_report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", required=True, type=Path)
    parser.add_argument("--decoder-vector", required=True, type=Path)
    parser.add_argument("--output-logits", required=True, type=Path)
    parser.add_argument("--output-next-token", required=True, type=Path)
    parser.add_argument("--output-report", required=True, type=Path)
    parser.add_argument("--cache", type=Path, default=Path("neurocore-kimi-lm-head-cache"))
    parser.add_argument("--token", default=os.environ.get("HF_TOKEN"))
    parser.add_argument("--rows-per-chunk", type=int, default=1024)
    parser.add_argument("--top-k", type=int, default=10)
    args = parser.parse_args()
    run_projection(
        map_path=args.map, vector_path=args.decoder_vector,
        output_logits_path=args.output_logits,
        output_next_token_path=args.output_next_token,
        output_report_path=args.output_report, cache_dir=args.cache,
        token=args.token, rows_per_chunk=args.rows_per_chunk, top_k=args.top_k,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
