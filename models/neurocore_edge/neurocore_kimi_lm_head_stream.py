#!/usr/bin/env python3
"""Memory-bounded Kimi K3.1 BF16 LM-head projection over verified HTTP byte ranges.

The complete output matrix is never materialized or written to disk. The helper
streams contiguous vocabulary-row chunks, verifies each range against the pinned
Safetensors header geometry, computes logits, and retains only global top-k.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from typing import Any, Mapping, Sequence

import numpy as np
import requests

MODEL_ID = "moonshotai/Kimi-K3.1-Pro"
REVISION = "c51ef0766d2cef8b78c972f97710245f9866c939"
VOCAB_SIZE = 163840
HIDDEN_SIZE = 7168
LM_HEAD_TENSOR = "language_model.lm_head.weight"
MAX_HEADER_BYTES = 128 * 1024 * 1024
RETRYABLE_HTTP = {408, 425, 429, 500, 502, 503, 504}


class KimiLMHeadError(RuntimeError):
    """Pinned LM-head metadata, HTTP range, or logits projection is invalid."""


def _require_int(value: Any, label: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise KimiLMHeadError(f"{label} must be an integer >= {minimum}")
    return value


def _fetch_exact_range(
    session: Any,
    url: str,
    headers: Mapping[str, str],
    start: int,
    end_exclusive: int,
    total_size: int,
    *,
    retries: int,
    sleep: Any,
) -> bytes:
    if (start < 0 or end_exclusive <= start or end_exclusive > total_size):
        raise KimiLMHeadError("requested LM-head byte range is outside source shard")
    end = end_exclusive - 1
    expected_length = end_exclusive - start
    expected_range = f"bytes {start}-{end}/{total_size}"
    last_error: BaseException | None = None

    for attempt in range(retries):
        response = None
        try:
            request_headers = dict(headers)
            request_headers["Range"] = f"bytes={start}-{end}"
            response = session.get(
                url, headers=request_headers, stream=True, timeout=(20, 180)
            )
            status = int(response.status_code)
            if status in RETRYABLE_HTTP:
                raise OSError(f"transient HTTP {status}")
            if status != 206:
                raise KimiLMHeadError(
                    f"HTTP {status}: source ignored LM-head byte range; full-shard fallback refused"
                )
            actual = response.headers.get("Content-Range")
            if actual != expected_range:
                raise KimiLMHeadError(
                    f"LM-head Content-Range mismatch: {actual!r} != {expected_range!r}"
                )
            content_length = response.headers.get("Content-Length")
            if content_length is not None and int(content_length) != expected_length:
                raise KimiLMHeadError("LM-head Content-Length mismatch")

            body = bytearray()
            for block in response.iter_content(chunk_size=1024 * 1024):
                if not block:
                    continue
                body.extend(block)
                if len(body) > expected_length:
                    raise KimiLMHeadError("LM-head range response exceeded requested bytes")
            if len(body) != expected_length:
                raise OSError(
                    f"LM-head range truncated: {len(body)} != {expected_length}"
                )
            return bytes(body)
        except KimiLMHeadError:
            raise
        except (requests.RequestException, OSError, TimeoutError) as exc:
            last_error = exc
            if attempt + 1 < retries:
                sleep(min(2 ** attempt, 16))
        finally:
            if response is not None:
                response.close()

    raise KimiLMHeadError(
        f"could not fetch LM-head range {start}-{end} after {retries} attempts: {last_error}"
    ) from last_error


def _validate_lm_head_record(catalog: Mapping[str, Any]) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
    if catalog.get("model_id") != MODEL_ID or catalog.get("revision") != REVISION:
        raise KimiLMHeadError("catalog is not the pinned Kimi K3.1 Pro revision")
    architecture = catalog.get("architecture")
    if not isinstance(architecture, Mapping):
        raise KimiLMHeadError("catalog has no architecture contract")
    if architecture.get("vocab_size") != VOCAB_SIZE or architecture.get("hidden_size") != HIDDEN_SIZE:
        raise KimiLMHeadError("catalog vocabulary/hidden dimensions do not match Kimi")
    tensors = catalog.get("tensors")
    shards = catalog.get("shards")
    if not isinstance(tensors, Mapping) or not isinstance(shards, Mapping):
        raise KimiLMHeadError("catalog is missing tensor/shard inventory")
    row = tensors.get(LM_HEAD_TENSOR)
    if not isinstance(row, Mapping) or row.get("name") != LM_HEAD_TENSOR:
        raise KimiLMHeadError("pinned LM-head tensor is absent from catalog")
    if (row.get("role") != "output_head"
            or row.get("shape") != [VOCAB_SIZE, HIDDEN_SIZE]
            or row.get("dtype") != "BF16"
            or row.get("storage_kind") != "native"
            or row.get("layer") is not None
            or row.get("expert") is not None):
        raise KimiLMHeadError("LM-head dtype/shape/storage/locator contract mismatch")
    expected_bytes = VOCAB_SIZE * HIDDEN_SIZE * 2
    if row.get("payload_bytes") != expected_bytes:
        raise KimiLMHeadError("LM-head payload byte count does not match BF16 geometry")
    shard_name = row.get("shard")
    if not isinstance(shard_name, str) or not shard_name.endswith(".safetensors"):
        raise KimiLMHeadError("LM-head source shard name is invalid")
    shard = shards.get(shard_name)
    if not isinstance(shard, Mapping):
        raise KimiLMHeadError("LM-head source shard is missing")
    data_start = _require_int(shard.get("data_start"), "shard data_start", 8)
    shard_size = _require_int(shard.get("shard_size"), "shard_size", data_start + 1)
    relative = row.get("data_offsets")
    if (not isinstance(relative, list) or len(relative) != 2
            or any(type(value) is not int for value in relative)):
        raise KimiLMHeadError("LM-head Safetensors relative offsets are invalid")
    start, end = relative
    payload_start = _require_int(row.get("payload_start"), "LM-head payload_start")
    payload_end = _require_int(row.get("payload_end"), "LM-head payload_end")
    if (start < 0 or end - start != expected_bytes
            or payload_start != data_start + start
            or payload_end != data_start + end
            or payload_end > shard_size):
        raise KimiLMHeadError("LM-head absolute/relative byte offsets do not reconcile")
    header_hash = shard.get("header_sha256")
    if (not isinstance(header_hash, str) or len(header_hash) != 64
            or any(char not in "0123456789abcdef" for char in header_hash)):
        raise KimiLMHeadError("pinned shard header SHA-256 is missing or invalid")
    if data_start > MAX_HEADER_BYTES + 8:
        raise KimiLMHeadError("Safetensors shard header exceeds configured safety limit")
    return row, shard


def stream_lm_head_topk(
    catalog: Mapping[str, Any],
    hidden_vector: Sequence[float],
    *,
    token: str | None = None,
    chunk_rows: int = 1024,
    top_k: int = 5,
    vocab_start: int = 0,
    vocab_end: int = VOCAB_SIZE,
    session: Any = None,
    retries: int = 5,
    sleep: Any = time.sleep,
) -> dict[str, Any]:
    """Stream LM-head rows and compute exact logits/top-k without storing the matrix.

    vocab_end is exclusive. Full vocabulary logits are computed by the default
    range [0, 163840); smaller ranges are intended only for bounded tests.
    """
    if type(chunk_rows) is not int or not 1 <= chunk_rows <= 8192:
        raise KimiLMHeadError("chunk_rows must be in 1..8192")
    if type(top_k) is not int or not 1 <= top_k <= 50:
        raise KimiLMHeadError("top_k must be in 1..50")
    if type(retries) is not int or not 1 <= retries <= 8:
        raise KimiLMHeadError("retries must be in 1..8")
    vocab_start = _require_int(vocab_start, "vocab_start")
    vocab_end = _require_int(vocab_end, "vocab_end", 1)
    if vocab_start >= vocab_end or vocab_end > VOCAB_SIZE:
        raise KimiLMHeadError("vocabulary slice must satisfy 0 <= start < end <= vocab_size")

    vector = np.asarray(hidden_vector, dtype=np.float32)
    if vector.shape != (HIDDEN_SIZE,) or not np.isfinite(vector).all():
        raise KimiLMHeadError(f"hidden vector must contain {HIDDEN_SIZE} finite float values")

    row, shard = _validate_lm_head_record(catalog)
    shard_name = str(row["shard"])
    shard_size = int(shard["shard_size"])
    data_start = int(shard["data_start"])
    payload_start = int(row["payload_start"])
    url = f"https://huggingface.co/{MODEL_ID}/resolve/{REVISION}/{shard_name}"
    base_headers = {
        "Accept-Encoding": "identity",
        "User-Agent": "NeuroCore-Kimi-K31-LMHead-Stream/1.0",
    }
    if token:
        base_headers["Authorization"] = "Bearer " + token

    own_session = session is None
    client = session or requests.Session()
    try:
        # Verify the complete pinned Safetensors header before trusting payload offsets.
        header = _fetch_exact_range(
            client, url, base_headers, 0, data_start, shard_size,
            retries=retries, sleep=sleep,
        )
        if (len(header) < 8 or int.from_bytes(header[:8], "little") + 8 != data_start
                or hashlib.sha256(header).hexdigest() != shard["header_sha256"]):
            raise KimiLMHeadError("remote LM-head Safetensors header failed length/SHA-256 check")
        try:
            parsed_header = json.loads(header[8:].decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise KimiLMHeadError("remote Safetensors header JSON is invalid") from exc
        header_tensor = parsed_header.get(LM_HEAD_TENSOR) if isinstance(parsed_header, dict) else None
        if (not isinstance(header_tensor, dict)
                or header_tensor.get("dtype") != "BF16"
                or header_tensor.get("shape") != [VOCAB_SIZE, HIDDEN_SIZE]
                or header_tensor.get("data_offsets") != row.get("data_offsets")):
            raise KimiLMHeadError("remote Safetensors header disagrees with pinned LM-head map")

        digest = hashlib.sha256()
        candidate_ids: list[int] = []
        candidate_scores: list[float] = []
        bytes_read = data_start
        chunk_count = 0
        row_bytes = HIDDEN_SIZE * 2

        for first in range(vocab_start, vocab_end, chunk_rows):
            last = min(first + chunk_rows, vocab_end)
            start = payload_start + first * row_bytes
            end_exclusive = payload_start + last * row_bytes
            raw = _fetch_exact_range(
                client, url, base_headers, start, end_exclusive, shard_size,
                retries=retries, sleep=sleep,
            )
            expected = (last - first) * row_bytes
            if len(raw) != expected:
                raise KimiLMHeadError("LM-head chunk byte count mismatch")
            words = np.frombuffer(raw, dtype="<u2").astype(np.uint32)
            # Expand BF16 in-place to avoid a second uint32-sized temporary.
            words <<= 16
            matrix = words.view(np.float32).reshape(last - first, HIDDEN_SIZE)
            if not np.isfinite(matrix).all():
                raise KimiLMHeadError(f"LM-head rows {first}:{last} contain non-finite BF16 values")
            logits = matrix @ vector
            if logits.shape != (last - first,) or not np.isfinite(logits).all():
                raise KimiLMHeadError("LM-head chunk produced invalid logits")
            digest.update(logits.astype("<f4", copy=False).tobytes(order="C"))
            local_ids = list(range(first, last))
            candidate_ids.extend(local_ids)
            candidate_scores.extend(float(value) for value in logits)
            if len(candidate_ids) > max(4 * top_k, chunk_rows + top_k):
                order = sorted(range(len(candidate_ids)),
                               key=lambda i: (-candidate_scores[i], candidate_ids[i]))
                keep = order[:top_k]
                candidate_ids = [candidate_ids[i] for i in keep]
                candidate_scores = [candidate_scores[i] for i in keep]
            bytes_read += len(raw)
            chunk_count += 1

        order = sorted(range(len(candidate_ids)),
                       key=lambda i: (-candidate_scores[i], candidate_ids[i]))[:top_k]
        results = [
            {"token_id": candidate_ids[i], "logit": candidate_scores[i]}
            for i in order
        ]
        count = vocab_end - vocab_start
        return {
            "status": "PASS_KIMI_K31_STREAMED_LM_HEAD_LOGITS",
            "model_id": MODEL_ID,
            "revision": REVISION,
            "tensor": LM_HEAD_TENSOR,
            "tensor_shape": [VOCAB_SIZE, HIDDEN_SIZE],
            "vocab_range": [vocab_start, vocab_end],
            "complete_vocabulary_logits": vocab_start == 0 and vocab_end == VOCAB_SIZE,
            "logit_count": count,
            "chunk_rows": chunk_rows,
            "chunk_count": chunk_count,
            "top_k": results,
            "logits_sha256": digest.hexdigest(),
            "safetensors_header_sha256_verified": shard["header_sha256"],
            "payload_bytes_read": bytes_read - data_start,
            "header_bytes_read": data_start,
            "full_lm_head_tensor_downloaded": False,
            "full_shard_downloaded": False,
            "decoded_matrix_written_to_disk": False,
            # BF16 source chunk is 2 bytes/value; the expanded uint32/float32
            # matrix view occupies 4 bytes/value.
            "peak_bf16_chunk_bytes": min(chunk_rows, count) * row_bytes,
            "peak_matrix_buffer_bytes": min(chunk_rows, count) * HIDDEN_SIZE * 4,
            # Raw BF16 bytes (2B/value) + in-place expanded float32 matrix
            # (4B/value) + float32 logits (4B/row). Python top-k list overhead
            # and the fixed hidden-vector buffer are excluded.
            "peak_numpy_chunk_working_bytes_estimate": (
                min(chunk_rows, count) * (HIDDEN_SIZE * 10 + 4)
            ),
        }
    finally:
        if own_session:
            client.close()
