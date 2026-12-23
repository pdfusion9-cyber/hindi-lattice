"""Safe, versioned, disk-persistent KV cache for the native Dhīr/NeuroCore decoder.

Only tensor KV state and next-token logits are stored (safetensors; never pickle).
Cache entries are reusable only for an exact token sequence, attention mask, model
revision, tokenizer vocabulary, adapter identity, dtype and attention configuration.
"""
from __future__ import annotations

from dataclasses import dataclass
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import threading
import time
from typing import Any, Mapping

import torch
from safetensors.torch import load_file, save_file


CACHE_SCHEMA_VERSION = 1


def _canonical_json(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _sha_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _tensor_digest(value: torch.Tensor) -> str:
    tensor = value.detach().to(device="cpu").contiguous()
    raw = tensor.reshape(-1).view(torch.uint8).numpy().tobytes()
    return _sha_bytes(raw)


def _normalize_identity(identity: Mapping[str, Any]) -> dict[str, Any]:
    result = dict(identity)
    required = ("model_id", "base_model_revision", "tokenizer_vocab_sha256")
    missing = [key for key in required if not result.get(key)]
    if missing:
        raise ValueError(f"KV cache identity is missing required fields: {missing}")
    # Avoid unstable object representations in cache keys/manifests.
    return json.loads(_canonical_json(result).decode("utf-8"))


def _token_values(input_ids: torch.Tensor | list[int] | tuple[int, ...]) -> list[int]:
    if isinstance(input_ids, torch.Tensor):
        if input_ids.ndim != 2 or input_ids.shape[0] != 1:
            raise ValueError("disk KV cache currently supports batch size 1 only")
        return [int(value) for value in input_ids.detach().to("cpu").reshape(-1).tolist()]
    values = [int(value) for value in input_ids]
    if not values:
        raise ValueError("input_ids cannot be empty")
    return values


def _mask_digest(attention_mask: torch.Tensor | None) -> str:
    if attention_mask is None:
        return "none"
    if attention_mask.ndim != 2 or attention_mask.shape[0] != 1:
        raise ValueError("attention_mask must have shape [1, sequence_length]")
    return _tensor_digest(attention_mask.to(dtype=torch.uint8))


def _legacy_layers(past_key_values: Any) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
    if hasattr(past_key_values, "to_legacy_cache"):
        legacy = past_key_values.to_legacy_cache()
    elif hasattr(past_key_values, "key_cache") and hasattr(past_key_values, "value_cache"):
        legacy = tuple(zip(past_key_values.key_cache, past_key_values.value_cache))
    else:
        legacy = past_key_values
    if not isinstance(legacy, (tuple, list)) or not legacy:
        raise TypeError("past_key_values must expose a non-empty legacy layer tuple")
    layers = []
    for index, item in enumerate(legacy):
        if not isinstance(item, (tuple, list)) or len(item) < 2:
            raise TypeError(f"KV cache layer {index} must contain key and value tensors")
        key, value = item[0], item[1]
        if not isinstance(key, torch.Tensor) or not isinstance(value, torch.Tensor):
            raise TypeError(f"KV cache layer {index} key/value must be tensors")
        if key.ndim != 4 or value.ndim != 4 or key.shape != value.shape:
            raise ValueError(f"KV cache layer {index} must have matching [batch, heads, seq, dim] tensors")
        if not torch.isfinite(key).all().item() or not torch.isfinite(value).all().item():
            raise ValueError(f"KV cache layer {index} contains non-finite values")
        layers.append((key.detach().to("cpu").contiguous(), value.detach().to("cpu").contiguous()))
    return tuple(layers)


def _from_legacy_cache(layers: tuple[tuple[torch.Tensor, torch.Tensor], ...]) -> Any:
    legacy = tuple((key, value) for key, value in layers)
    try:
        from transformers.cache_utils import DynamicCache
        factory = getattr(DynamicCache, "from_legacy_cache", None)
        if callable(factory):
            return factory(legacy)
        cache = DynamicCache()
        for layer_index, (key, value) in enumerate(layers):
            cache.update(key, value, layer_index)
        return cache
    except (ImportError, TypeError, AttributeError):
        return legacy


@dataclass(frozen=True)
class DiskKVCacheEntry:
    past_key_values: Any
    next_token_logits: torch.Tensor
    cache_key: str
    prompt_tokens: int
    created_at: float
    bytes_on_disk: int


class DiskKVCache:
    """Atomic safetensors KV cache with TTL, size limits and strict identity checks."""

    def __init__(
        self,
        root: str | Path,
        *,
        max_entries: int = 128,
        max_bytes: int = 2 * 1024**3,
        ttl_seconds: int = 7 * 24 * 3600,
    ) -> None:
        if max_entries < 1 or max_bytes < 1 or ttl_seconds < 1:
            raise ValueError("cache limits must be positive")
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.max_entries = int(max_entries)
        self.max_bytes = int(max_bytes)
        self.ttl_seconds = int(ttl_seconds)
        self._lock = threading.RLock()

    def _key(
        self,
        input_ids: torch.Tensor | list[int] | tuple[int, ...],
        attention_mask: torch.Tensor | None,
        identity: Mapping[str, Any],
    ) -> tuple[str, list[int], dict[str, Any], str]:
        tokens = _token_values(input_ids)
        identity_value = _normalize_identity(identity)
        token_sha = _sha_bytes(_canonical_json(tokens))
        mask_sha = _mask_digest(attention_mask)
        key_payload = {
            "schema": CACHE_SCHEMA_VERSION,
            "identity": identity_value,
            "token_ids_sha256": token_sha,
            "attention_mask_sha256": mask_sha,
        }
        key = _sha_bytes(_canonical_json(key_payload))
        return key, tokens, identity_value, mask_sha

    def put(
        self,
        input_ids: torch.Tensor | list[int] | tuple[int, ...],
        past_key_values: Any,
        next_token_logits: torch.Tensor,
        *,
        identity: Mapping[str, Any],
        attention_mask: torch.Tensor | None = None,
    ) -> str:
        key, tokens, identity_value, mask_sha = self._key(input_ids, attention_mask, identity)
        if not isinstance(next_token_logits, torch.Tensor) or next_token_logits.ndim != 2:
            raise ValueError("next_token_logits must have shape [1, vocab_size]")
        if next_token_logits.shape[0] != 1 or not torch.isfinite(next_token_logits).all().item():
            raise ValueError("next_token_logits must be finite and batch size 1")
        layers = _legacy_layers(past_key_values)
        seq_lengths = {int(key_tensor.shape[-2]) for key_tensor, _ in layers}
        if seq_lengths != {len(tokens)}:
            raise ValueError("KV sequence length does not match exact prompt token count")

        tensors: dict[str, torch.Tensor] = {"next_token_logits": next_token_logits.detach().cpu().contiguous()}
        layer_metadata = []
        for index, (key_tensor, value_tensor) in enumerate(layers):
            tensors[f"layer_{index:03d}_key"] = key_tensor
            tensors[f"layer_{index:03d}_value"] = value_tensor
            layer_metadata.append({
                "index": index,
                "key_shape": list(key_tensor.shape),
                "value_shape": list(value_tensor.shape),
                "dtype": str(key_tensor.dtype),
            })

        with self._lock:
            target = self.root / key[:2] / key
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                try:
                    existing = self._read_entry(target, key, tokens, identity_value, mask_sha)
                    if existing is not None:
                        return key
                except Exception:
                    shutil.rmtree(target, ignore_errors=True)
            temp_dir = Path(tempfile.mkdtemp(prefix=".kv-tmp-", dir=str(target.parent)))
            try:
                tensor_path = temp_dir / "kv.safetensors"
                save_file(tensors, str(tensor_path), metadata={
                    "cache_schema": str(CACHE_SCHEMA_VERSION),
                    "cache_key": key,
                })
                tensor_sha = self._sha_file(tensor_path)
                manifest = {
                    "schema_version": CACHE_SCHEMA_VERSION,
                    "cache_key": key,
                    "identity": identity_value,
                    "token_ids_sha256": _sha_bytes(_canonical_json(tokens)),
                    "attention_mask_sha256": mask_sha,
                    "prompt_tokens": len(tokens),
                    "batch_size": 1,
                    "layers": layer_metadata,
                    "next_token_logits_shape": list(next_token_logits.shape),
                    "tensor_file": "kv.safetensors",
                    "tensor_sha256": tensor_sha,
                    "created_at": time.time(),
                }
                manifest_path = temp_dir / "manifest.json"
                manifest_path.write_bytes(_canonical_json(manifest) + b"\n")
                with manifest_path.open("rb") as stream:
                    os.fsync(stream.fileno())
                # A cache key is immutable. Rename a complete temp directory into place.
                try:
                    os.replace(temp_dir, target)
                except FileExistsError:
                    shutil.rmtree(temp_dir, ignore_errors=True)
            except Exception:
                shutil.rmtree(temp_dir, ignore_errors=True)
                raise
            self.prune()
        return key

    def get(
        self,
        input_ids: torch.Tensor | list[int] | tuple[int, ...],
        *,
        identity: Mapping[str, Any],
        attention_mask: torch.Tensor | None = None,
        device: str | torch.device = "cpu",
    ) -> DiskKVCacheEntry | None:
        key, tokens, identity_value, mask_sha = self._key(input_ids, attention_mask, identity)
        target = self.root / key[:2] / key
        with self._lock:
            try:
                entry = self._read_entry(target, key, tokens, identity_value, mask_sha)
                if entry is None:
                    return None
                layers = tuple(
                    (layer[0].to(device), layer[1].to(device))
                    for layer in entry.past_key_values
                )
                cache = _from_legacy_cache(layers)
                logits = entry.next_token_logits.to(device)
                try:
                    os.utime(target, None)
                except OSError:
                    pass
                return DiskKVCacheEntry(
                    past_key_values=cache,
                    next_token_logits=logits,
                    cache_key=entry.cache_key,
                    prompt_tokens=entry.prompt_tokens,
                    created_at=entry.created_at,
                    bytes_on_disk=entry.bytes_on_disk,
                )
            except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
                return None

    def _read_entry(
        self,
        target: Path,
        key: str,
        tokens: list[int],
        identity_value: dict[str, Any],
        mask_sha: str,
    ) -> DiskKVCacheEntry | None:
        manifest_path = target / "manifest.json"
        if not target.is_dir() or not manifest_path.is_file():
            return None
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        tensor_path = target / str(manifest["tensor_file"])
        if manifest.get("schema_version") != CACHE_SCHEMA_VERSION:
            return None
        if manifest.get("cache_key") != key or manifest.get("identity") != identity_value:
            return None
        if manifest.get("token_ids_sha256") != _sha_bytes(_canonical_json(tokens)):
            return None
        if manifest.get("attention_mask_sha256") != mask_sha:
            return None
        created_at = float(manifest["created_at"])
        if time.time() - created_at > self.ttl_seconds:
            shutil.rmtree(target, ignore_errors=True)
            return None
        if not tensor_path.is_file() or self._sha_file(tensor_path) != manifest.get("tensor_sha256"):
            return None
        tensors = load_file(str(tensor_path), device="cpu")
        layers = []
        for layer in manifest["layers"]:
            index = int(layer["index"])
            key_tensor = tensors[f"layer_{index:03d}_key"]
            value_tensor = tensors[f"layer_{index:03d}_value"]
            if list(key_tensor.shape) != layer["key_shape"] or list(value_tensor.shape) != layer["value_shape"]:
                return None
            if key_tensor.shape[-2] != len(tokens):
                return None
            if not torch.isfinite(key_tensor).all().item() or not torch.isfinite(value_tensor).all().item():
                return None
            layers.append((key_tensor, value_tensor))
        logits = tensors["next_token_logits"]
        if list(logits.shape) != manifest["next_token_logits_shape"] or logits.shape[0] != 1:
            return None
        return DiskKVCacheEntry(
            past_key_values=tuple(layers),
            next_token_logits=logits,
            cache_key=key,
            prompt_tokens=len(tokens),
            created_at=created_at,
            bytes_on_disk=tensor_path.stat().st_size + manifest_path.stat().st_size,
        )

    @staticmethod
    def _sha_file(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def prune(self) -> dict[str, int]:
        """Remove expired entries first, then least-recently-used entries over quota."""
        with self._lock:
            entries = []
            now = time.time()
            for prefix in self.root.iterdir():
                if not prefix.is_dir() or prefix.name.startswith("."):
                    continue
                for item in prefix.iterdir():
                    manifest_path = item / "manifest.json"
                    tensor_path = item / "kv.safetensors"
                    if not item.is_dir() or not manifest_path.is_file() or not tensor_path.is_file():
                        shutil.rmtree(item, ignore_errors=True)
                        continue
                    try:
                        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                        created_at = float(manifest["created_at"])
                        size = tensor_path.stat().st_size + manifest_path.stat().st_size
                    except Exception:
                        shutil.rmtree(item, ignore_errors=True)
                        continue
                    if now - created_at > self.ttl_seconds:
                        shutil.rmtree(item, ignore_errors=True)
                    else:
                        entries.append((item.stat().st_mtime, size, item))
            entries.sort(key=lambda value: value[0])
            total_bytes = sum(value[1] for value in entries)
            removed = 0
            while entries and (len(entries) > self.max_entries or total_bytes > self.max_bytes):
                _atime, size, path = entries.pop(0)
                shutil.rmtree(path, ignore_errors=True)
                total_bytes -= size
                removed += 1
            return {"entries": len(entries), "bytes": total_bytes, "removed": removed}

    def stats(self) -> dict[str, int]:
        result = self.prune()
        return result


def generate_with_disk_kv_cache(
    model: Any,
    input_ids: torch.Tensor,
    *,
    cache: DiskKVCache,
    identity: Mapping[str, Any],
    attention_mask: torch.Tensor | None = None,
    max_new_tokens: int = 128,
    do_sample: bool = False,
    temperature: float = 1.0,
    eos_token_id: int | list[int] | None = None,
    max_time_seconds: float | None = None,
) -> dict[str, Any]:
    """Greedy/sampling decode using a persisted prefill KV cache for exact prompts."""
    if input_ids.ndim != 2 or input_ids.shape[0] != 1:
        raise ValueError("disk KV generation supports batch size 1")
    if not 1 <= int(max_new_tokens) <= 4096:
        raise ValueError("max_new_tokens must be between 1 and 4096")
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if attention_mask is None:
        attention_mask = torch.ones_like(input_ids)
    if attention_mask.shape != input_ids.shape:
        raise ValueError("attention_mask shape must match input_ids")
    backbone = getattr(model, "backbone", model)
    try:
        parameter = next(backbone.parameters())
        device = parameter.device
    except StopIteration:
        device = input_ids.device
    input_ids = input_ids.to(device)
    attention_mask = attention_mask.to(device)
    started = time.perf_counter()
    entry = cache.get(input_ids, identity=identity, attention_mask=attention_mask, device=device)
    if entry is None:
        output = backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=True,
        )
        past = getattr(output, "past_key_values", None)
        logits = getattr(output, "logits", None)
        if past is None or logits is None:
            raise RuntimeError("model forward must return logits and past_key_values when use_cache=True")
        next_logits = logits[:, -1, :].float()
        cache_key = cache.put(
            input_ids, past, next_logits,
            identity=identity, attention_mask=attention_mask,
        )
        cache_status = "MISS_PREFILL_STORED"
    else:
        past = entry.past_key_values
        next_logits = entry.next_token_logits.float()
        cache_key = entry.cache_key
        cache_status = "HIT_PREFILL_REUSED"

    generated: list[torch.Tensor] = []
    fed_generated: list[torch.Tensor] = []
    eos_ids = set([int(eos_token_id)] if isinstance(eos_token_id, int) else (int(x) for x in (eos_token_id or [])))
    for _ in range(int(max_new_tokens)):
        if max_time_seconds is not None and time.perf_counter() - started >= float(max_time_seconds):
            break
        if do_sample:
            probabilities = torch.softmax(next_logits / float(temperature), dim=-1)
            next_token = torch.multinomial(probabilities, num_samples=1)
        else:
            next_token = torch.argmax(next_logits, dim=-1, keepdim=True)
        generated.append(next_token)
        token_id = int(next_token[0, 0].item())
        if token_id in eos_ids:
            break
        attention_mask = torch.cat(
            (attention_mask, torch.ones((1, 1), dtype=attention_mask.dtype, device=device)), dim=-1
        )
        output = backbone(
            input_ids=next_token.to(device),
            attention_mask=attention_mask,
            past_key_values=past,
            use_cache=True,
        )
        past = getattr(output, "past_key_values", None)
        logits = getattr(output, "logits", None)
        if past is None or logits is None:
            raise RuntimeError("incremental model forward did not return KV cache")
        next_logits = logits[:, -1, :].float()
        # Only record tokens actually incorporated into the returned KV state.
        fed_generated.append(next_token)

    if generated:
        generated_ids = torch.cat(generated, dim=-1)
    else:
        generated_ids = torch.empty((1, 0), dtype=input_ids.dtype, device=device)
    sequences = torch.cat((input_ids, generated_ids.to(input_ids.device)), dim=-1)

    final_cache_key = cache_key
    persisted_tokens = input_ids
    if fed_generated:
        persisted_tokens = torch.cat((input_ids, torch.cat(fed_generated, dim=-1)), dim=-1)
        # The final KV state now includes all generated tokens except a terminal EOS,
        # which was sampled but deliberately not fed back into the model.
        final_cache_key = cache.put(
            persisted_tokens,
            past,
            next_logits,
            identity=identity,
            attention_mask=attention_mask,
        )

    return {
        "sequences": sequences,
        "cache_status": cache_status,
        "cache_key": cache_key,
        "final_cache_key": final_cache_key,
        "persisted_tokens": int(persisted_tokens.shape[-1]),
        "generated_tokens": int(generated_ids.numel()),
        "fed_generated_tokens": len(fed_generated),
        "cache_prefill_skipped": cache_status == "HIT_PREFILL_REUSED",
        "final_kv_state_persisted": bool(fed_generated),
        "elapsed_seconds": round(time.perf_counter() - started, 4),
    }

