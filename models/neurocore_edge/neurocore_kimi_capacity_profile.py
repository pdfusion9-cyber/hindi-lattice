#!/usr/bin/env python3
"""Kimi-capacity execution profile and bounded on-demand weight virtualizer.

This module records source architecture capacity and streams exact mapped tensor
bytes into a bounded cache. It is not a complete Kimi transformer runtime and
does not claim that metadata alone can recreate absent checkpoint bytes.
"""
from __future__ import annotations

import hashlib
import json
from collections import OrderedDict
from dataclasses import asdict, dataclass
from typing import Any

from neurocore_kimi_runtime_bridge import NeuroCoreKimiWeightProvider, RouterDecision


class KimiCapacityProfileError(ValueError):
    """Invalid architecture profile, budget, or weight mapping."""


@dataclass(frozen=True)
class KimiCapacityProfile:
    profile_id: str = "neurocore-kimi-compatible-v1"
    source_model: str = "moonshotai/Kimi-K3.1-Pro"
    source_revision: str = "c51ef0766d2cef8b78c972f97710245f9866c939"
    layers: int = 93
    experts: int = 896
    experts_per_token: int = 16
    active_parameters_estimate: int = 104_000_000_000
    total_parameters_estimate: int = 2_780_000_000_000
    source_payload_bytes_estimate: int = 1_561_000_000_000
    quantization: str = "MXFP4 packed + E8M0 scales"
    group_size: int = 32
    local_cache_default_bytes: int = 512 * 1024 * 1024
    local_tensor_limit_default_bytes: int = 2 * 1024 * 1024 * 1024
    full_checkpoint_downloaded: bool = False
    complete_forward_runtime: bool = False

    def validate_source_catalog(self, catalog: dict[str, Any]) -> dict[str, Any]:
        arch = catalog.get("architecture") or {}
        checks = {
            "num_hidden_layers": self.layers,
            "num_experts": self.experts,
            "num_experts_per_tok": self.experts_per_token,
        }
        mismatch = {k: {"expected": v, "actual": arch.get(k)}
                   for k, v in checks.items() if arch.get(k) != v}
        if catalog.get("model_id") != self.source_model:
            mismatch["model_id"] = {"expected": self.source_model, "actual": catalog.get("model_id")}
        if catalog.get("revision") != self.source_revision:
            mismatch["revision"] = {"expected": self.source_revision, "actual": catalog.get("revision")}
        if catalog.get("headers_validated") is not True:
            mismatch["headers_validated"] = {"expected": True, "actual": catalog.get("headers_validated")}
        if mismatch:
            raise KimiCapacityProfileError("catalog/profile mismatch: " + json.dumps(mismatch, sort_keys=True))
        return {"status": "PASS_SOURCE_ARCHITECTURE_MATCH", "checks": checks,
                "source_index_sha256": catalog.get("index_sha256"),
                "tensor_count": catalog.get("tensor_count"),
                "shard_count": catalog.get("shard_count")}


class BoundedTensorVirtualizer:
    """Router-gated on-demand tensor access with strict byte-budget LRU."""

    def __init__(self, provider: NeuroCoreKimiWeightProvider, *,
                 cache_bytes: int = 512 * 1024 * 1024,
                 max_single_tensor_bytes: int = 2 * 1024 * 1024 * 1024):
        if type(cache_bytes) is not int or cache_bytes < 0:
            raise KimiCapacityProfileError("cache_bytes must be a nonnegative integer")
        if type(max_single_tensor_bytes) is not int or max_single_tensor_bytes <= 0:
            raise KimiCapacityProfileError("max_single_tensor_bytes must be positive")
        self.provider = provider
        self.cache_bytes = cache_bytes
        self.max_single_tensor_bytes = max_single_tensor_bytes
        self._cache: OrderedDict[str, bytes] = OrderedDict()
        self.current_bytes = 0
        self.hits = self.misses = self.evictions = 0

    def _get(self, name: str) -> bytes:
        if name in self._cache:
            self.hits += 1
            self._cache.move_to_end(name)
            return self._cache[name]
        self.misses += 1
        record = self.provider.catalog["tensors"].get(name)
        if not isinstance(record, dict):
            raise KeyError(f"tensor absent from pinned map: {name}")
        size = int(record["payload_bytes"])
        if size > self.max_single_tensor_bytes:
            raise KimiCapacityProfileError(
                f"{name}: tensor is {size} bytes; explicit max is {self.max_single_tensor_bytes}"
            )
        payload = self.provider.loader.fetch_tensor_bytes(name)
        if len(payload) != size:
            raise KimiCapacityProfileError(f"{name}: byte count mismatch after source fetch")
        if self.cache_bytes and size <= self.cache_bytes:
            while self._cache and self.current_bytes + size > self.cache_bytes:
                _, old = self._cache.popitem(last=False)
                self.current_bytes -= len(old)
                self.evictions += 1
            self._cache[name] = payload
            self.current_bytes += size
        return payload

    def get_global_tensor(self, tensor_name: str) -> bytes:
        if tensor_name not in self.provider.global_tensor_names():
            raise KimiCapacityProfileError("requested tensor is not in global/shared tensor scope")
        return self._get(tensor_name)

    def get_layer_tensors(self, decision: RouterDecision) -> dict[str, bytes]:
        allowed = set(self.provider.layer_tensor_names(decision))
        return {name: self._get(name) for name in sorted(allowed)}

    def evict_all(self) -> None:
        self._cache.clear()
        self.current_bytes = 0

    def stats(self) -> dict[str, int]:
        return {"cache_capacity_bytes": self.cache_bytes,
                "cache_current_bytes": self.current_bytes,
                "cache_entries": len(self._cache), "hits": self.hits,
                "misses": self.misses, "evictions": self.evictions,
                "max_single_tensor_bytes": self.max_single_tensor_bytes}

    def provenance(self) -> dict[str, Any]:
        return {"profile": asdict(KimiCapacityProfile()),
                "provider": self.provider.provenance(),
                "virtualizer": self.stats(),
                "tensor_payloads_cached": len(self._cache),
                "mxfp4_decode_integrated": False,
                "complete_forward_pass": False,
                "autoregressive_generation": False}


def deterministic_tensor_request_id(model: str, revision: str, tensor_name: str) -> str:
    if not all(isinstance(x, str) and x for x in (model, revision, tensor_name)):
        raise KimiCapacityProfileError("model, revision, and tensor name must be nonempty")
    return hashlib.sha256(("NC-KIMI-TENSOR-v1\\0" + model + "\\0" + revision + "\\0" + tensor_name).encode()).hexdigest()
