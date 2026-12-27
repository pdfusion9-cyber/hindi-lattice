#!/usr/bin/env python3
"""Explicit network-side range ingest; never imported by the local inference runtime."""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import requests
from urllib3.exceptions import HTTPError as Urllib3HTTPError

try:
    from neurocore_kimi_local_weight_runtime import (
        MODEL_ID, REVISION, INDEX_SHA256, LocalWeightError, LocalWeightUnavailable,
    )
except ImportError:
    from .neurocore_kimi_local_weight_runtime import (
        MODEL_ID, REVISION, INDEX_SHA256, LocalWeightError, LocalWeightUnavailable,
    )


MAX_RANGE_ATTEMPTS = 5
RETRYABLE_HTTP_STATUSES = {408, 425, 429, 500, 502, 503, 504}
RANGE_READ_CHUNK_BYTES = 8 * 1024 * 1024


class SparseTensorRangeIngestor:
    """Fetch exact pinned Safetensors tensor ranges into an atomically committed cache.

    Transient connection/read failures retry only the requested byte range.
    Completed tensor payloads have a pinned sidecar manifest and are reused only
    after local size, identity, and SHA-256 verification.
    """

    def __init__(
        self,
        catalog: dict[str, Any],
        payload_root: Path | str,
        *,
        token: str | None = None,
        session: Any = None,
        max_attempts: int = MAX_RANGE_ATTEMPTS,
        backoff_base_seconds: float = 1.0,
        sleep: Any = time.sleep,
    ) -> None:
        if (catalog.get("model_id") != MODEL_ID
                or catalog.get("revision") != REVISION
                or catalog.get("index_sha256") != INDEX_SHA256):
            raise LocalWeightError("ingestor catalog source pin mismatch")
        if type(max_attempts) is not int or not 1 <= max_attempts <= 10:
            raise ValueError("max_attempts must be in 1..10")
        if (isinstance(backoff_base_seconds, bool)
                or not isinstance(backoff_base_seconds, (int, float))
                or backoff_base_seconds < 0):
            raise ValueError("backoff_base_seconds must be non-negative")
        self.catalog = catalog
        self.root = Path(payload_root).resolve()
        self.token = token
        self.session = session
        self.max_attempts = max_attempts
        self.backoff_base_seconds = float(backoff_base_seconds)
        self.sleep = sleep

    @staticmethod
    def _hash_file(path: Path) -> tuple[int, str]:
        digest = hashlib.sha256()
        size = 0
        with path.open("rb") as stream:
            while True:
                chunk = stream.read(RANGE_READ_CHUNK_BYTES)
                if not chunk:
                    break
                size += len(chunk)
                digest.update(chunk)
        return size, digest.hexdigest()

    def _manifest_row(
        self, tensor_name: str, shard_name: str, start: int, end: int,
        destination: Path, digest: str, *, cache_hit: bool,
    ) -> dict[str, Any]:
        return {
            "file": "payloads/" + destination.name,
            "bytes": end - start,
            "sha256": digest,
            "tensor_key": tensor_name,
            "source_shard": shard_name,
            "source_range": [start, end],
            "source_revision": REVISION,
            "index_sha256": INDEX_SHA256,
            "cache_hit": cache_hit,
        }

    def _reuse_cached(
        self, tensor_name: str, shard_name: str, start: int, end: int,
        destination: Path, sidecar: Path,
    ) -> dict[str, Any] | None:
        if not destination.is_file() or not sidecar.is_file():
            return None
        try:
            saved = json.loads(sidecar.read_text(encoding="utf-8"))
            size, digest = self._hash_file(destination)
            expected_size = end - start
            valid = (
                isinstance(saved, dict)
                and saved.get("tensor_key") == tensor_name
                and saved.get("source_shard") == shard_name
                and saved.get("source_range") == [start, end]
                and saved.get("source_revision") == REVISION
                and saved.get("index_sha256") == INDEX_SHA256
                and saved.get("bytes") == expected_size
                and saved.get("sha256") == digest
                and size == expected_size
            )
            if valid:
                return self._manifest_row(
                    tensor_name, shard_name, start, end, destination, digest,
                    cache_hit=True,
                )
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, TypeError):
            pass
        # A cache item without a matching pinned sidecar is never trusted.
        destination.unlink(missing_ok=True)
        sidecar.unlink(missing_ok=True)
        return None

    def fetch_tensor(self, tensor_name: str) -> dict[str, Any]:
        record = self.catalog.get("tensors", {}).get(tensor_name)
        if not isinstance(record, dict):
            raise KeyError("tensor absent from pinned catalog: " + tensor_name)

        shard_name = record["shard"]
        shard = self.catalog["shards"][shard_name]
        start = int(record["payload_start"])
        end = int(record["payload_end"])
        total = int(shard["shard_size"])
        if (start < 0 or end <= start or end > total
                or end - start != int(record["payload_bytes"])):
            raise LocalWeightError(
                "tensor payload range does not reconcile with catalog"
            )

        headers = {
            "Range": f"bytes={start}-{end - 1}",
            "Accept-Encoding": "identity",
            "User-Agent": "NeuroCore-SparseTensorRange/2.0",
        }
        if self.token:
            headers["Authorization"] = "Bearer " + self.token

        safe = hashlib.sha256(tensor_name.encode("utf-8")).hexdigest()[:32] + ".bin"
        payload_dir = self.root / "payloads"
        payload_dir.mkdir(parents=True, exist_ok=True)
        destination = payload_dir / safe
        sidecar = destination.with_suffix(".json")
        cached = self._reuse_cached(
            tensor_name, shard_name, start, end, destination, sidecar
        )
        if cached is not None:
            return cached

        temporary = destination.with_suffix(".part")
        temporary.unlink(missing_ok=True)
        url = (
            f"https://huggingface.co/{MODEL_ID}/resolve/{REVISION}/{shard_name}"
        )
        client = self.session or requests
        expected_length = end - start
        last_error: BaseException | None = None

        for attempt in range(self.max_attempts):
            response = None
            try:
                response = client.get(
                    url,
                    headers=headers,
                    timeout=(20, 180),
                    stream=True,
                )
                status = int(response.status_code)
                if status in RETRYABLE_HTTP_STATUSES:
                    last_error = LocalWeightUnavailable(
                        f"{shard_name}: transient HTTP range status {status}"
                    )
                    if attempt + 1 >= self.max_attempts:
                        raise last_error
                    delay = min(self.backoff_base_seconds * (2 ** attempt), 20.0)
                    if delay:
                        self.sleep(delay)
                    continue
                if status != 206:
                    raise LocalWeightUnavailable(
                        f"{shard_name}: range status {status}; full shard fallback refused"
                    )

                expected_range = f"bytes {start}-{end - 1}/{total}"
                actual_range = response.headers.get("Content-Range")
                if actual_range != expected_range:
                    raise LocalWeightError(
                        "range Content-Range mismatch: "
                        f"expected {expected_range!r}, got {actual_range!r}"
                    )
                content_length = response.headers.get("Content-Length")
                if content_length is not None and int(content_length) != expected_length:
                    raise LocalWeightError("range Content-Length mismatch")

                digest = hashlib.sha256()
                received = 0
                with temporary.open("wb") as output:
                    while received < expected_length:
                        wanted = min(
                            RANGE_READ_CHUNK_BYTES, expected_length - received
                        )
                        chunk = response.raw.read(wanted)
                        if not chunk:
                            break
                        if len(chunk) > wanted:
                            raise LocalWeightError("range response exceeded requested bytes")
                        output.write(chunk)
                        digest.update(chunk)
                        received += len(chunk)
                    output.flush()
                    os.fsync(output.fileno())

                if received != expected_length:
                    raise OSError(
                        f"range body truncated: received {received}, "
                        f"expected {expected_length} bytes"
                    )
                # Reject an overlong body rather than silently cache a prefix.
                extra = response.raw.read(1)
                if extra:
                    raise LocalWeightError("range response contains excess bytes")

                final_digest = digest.hexdigest()
                os.replace(temporary, destination)
                sidecar_data = {
                    "tensor_key": tensor_name,
                    "source_shard": shard_name,
                    "source_range": [start, end],
                    "source_revision": REVISION,
                    "index_sha256": INDEX_SHA256,
                    "bytes": expected_length,
                    "sha256": final_digest,
                }
                sidecar_tmp = sidecar.with_suffix(".json.part")
                sidecar_tmp.write_text(
                    json.dumps(sidecar_data, sort_keys=True) + "\n",
                    encoding="utf-8",
                )
                os.replace(sidecar_tmp, sidecar)
                return self._manifest_row(
                    tensor_name, shard_name, start, end, destination,
                    final_digest, cache_hit=False,
                )

            except LocalWeightError:
                temporary.unlink(missing_ok=True)
                raise
            except (
                requests.RequestException,
                Urllib3HTTPError,
                OSError,
                TimeoutError,
            ) as exc:
                last_error = exc
                temporary.unlink(missing_ok=True)
                if attempt + 1 >= self.max_attempts:
                    break
            finally:
                if response is not None:
                    response.close()

            delay = min(self.backoff_base_seconds * (2 ** attempt), 20.0)
            if delay:
                self.sleep(delay)

        temporary.unlink(missing_ok=True)
        raise LocalWeightUnavailable(
            f"{shard_name}: could not fetch tensor range "
            f"{start}-{end - 1} after {self.max_attempts} attempts: {last_error}"
        ) from last_error
