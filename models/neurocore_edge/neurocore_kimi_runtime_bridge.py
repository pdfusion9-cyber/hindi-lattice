#!/usr/bin/env python3
"""NeuroCore bridge from the pinned Kimi tensor map to a model runtime.

This module supplies exact stored tensor bytes lazily. The consuming Kimi
runtime must call it after its own router emits per-layer expert IDs and must
own the architecture-specific tensor materialization / MXFP4 operators.
It does not masquerade as a complete Kimi forward pass.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping

from neurocore_kimi_ondemand_loader import (
    EXPECTED_INDEX_SHA256,
    MODEL_ID,
    REVISION,
    KimiOnDemandTensorLoader,
)
from kimi_global_atom_fabric import plan_layer_loads


class KimiRuntimeBridgeError(ValueError):
    """Invalid Kimi architecture, router output, or runtime attachment."""


@dataclass(frozen=True)
class RouterDecision:
    """Validated per-layer IDs emitted by the actual Kimi model router."""

    layer_index: int
    expert_ids: tuple[int, ...]
    source: str
    router_output_sha256: str

    @classmethod
    def from_model_router(
        cls, *, layer_index: int, expert_ids: list[int] | tuple[int, ...],
        router_output_sha256: str,
    ) -> "RouterDecision":
        if isinstance(layer_index, bool) or not isinstance(layer_index, int) or not 0 <= layer_index < 93:
            raise KimiRuntimeBridgeError("layer_index must be in 0..92")
        if not isinstance(expert_ids, (list, tuple)):
            raise KimiRuntimeBridgeError("expert_ids must be the actual model router output")
        ids = tuple(expert_ids)
        if len(ids) != 16 or len(set(ids)) != 16:
            raise KimiRuntimeBridgeError("Kimi router must select exactly 16 distinct experts per layer")
        if any(type(value) is not int or not 0 <= value < 896 for value in ids):
            raise KimiRuntimeBridgeError("router expert IDs must be integers in 0..895")
        if not isinstance(router_output_sha256, str) or len(router_output_sha256) != 64:
            raise KimiRuntimeBridgeError("router_output_sha256 must be a 64-character digest")
        try:
            int(router_output_sha256, 16)
        except ValueError as exc:
            raise KimiRuntimeBridgeError("router_output_sha256 must be hexadecimal") from exc
        return cls(
            layer_index=layer_index, expert_ids=ids,
            source="actual_model_router_outputs",
            router_output_sha256=router_output_sha256,
        )


@dataclass(frozen=True)
class TensorPayload:
    tensor_name: str
    dtype: str
    shape: tuple[int, ...]
    role: str
    layer_index: int | None
    expert_index: int | None
    source_shard: str
    source_byte_range: tuple[int, int]
    payload_sha256: str
    payload: bytes


class NeuroCoreKimiWeightProvider:
    """Lazy tensor provider for a pinned 93-layer / 896-expert Kimi map."""

    def __init__(self, loader: KimiOnDemandTensorLoader):
        if not isinstance(loader, KimiOnDemandTensorLoader):
            raise TypeError("loader must be a KimiOnDemandTensorLoader")
        catalog = loader.catalog
        architecture = catalog.get("architecture") or {}
        expected = {
            "num_hidden_layers": 93,
            "num_experts": 896,
            "num_experts_per_tok": 16,
        }
        mismatches = {
            key: {"expected": value, "actual": architecture.get(key)}
            for key, value in expected.items()
            if architecture.get(key) != value
        }
        if mismatches:
            raise KimiRuntimeBridgeError(f"source architecture is incompatible: {mismatches}")
        if catalog.get("index_sha256") != EXPECTED_INDEX_SHA256:
            raise KimiRuntimeBridgeError("source index hash is not the pinned index")
        if catalog.get("headers_validated") is not True:
            raise KimiRuntimeBridgeError("all shard headers must be validated before runtime use")
        self.loader = loader
        self.catalog = catalog
        self.model_id = catalog["model_id"]
        self.revision = catalog["revision"]

    @classmethod
    def from_archive(cls, archive_path: Path, **loader_kwargs) -> "NeuroCoreKimiWeightProvider":
        loader = KimiOnDemandTensorLoader.from_archive(Path(archive_path), **loader_kwargs)
        return cls(loader)

    def global_tensor_names(self) -> list[str]:
        return sorted(
            name for name, record in self.catalog["tensors"].items()
            if record.get("layer") is None
        )

    def layer_tensor_names(self, decision: RouterDecision) -> list[str]:
        if not isinstance(decision, RouterDecision):
            raise KimiRuntimeBridgeError(
                "layer loading requires RouterDecision created from actual model router outputs"
            )
        if decision.source != "actual_model_router_outputs":
            raise KimiRuntimeBridgeError("refusing prompt-derived or synthetic expert routing")
        return plan_layer_loads(
            self.catalog, decision.layer_index, decision.expert_ids
        )

    def _load(self, tensor_name: str) -> TensorPayload:
        record = self.catalog["tensors"][tensor_name]
        payload = self.loader.fetch_tensor_bytes(tensor_name)
        if len(payload) != int(record["payload_bytes"]):
            raise KimiRuntimeBridgeError(f"{tensor_name}: fetched payload length mismatch")
        return TensorPayload(
            tensor_name=tensor_name,
            dtype=str(record["dtype"]),
            shape=tuple(int(value) for value in record["shape"]),
            role=str(record["role"]),
            layer_index=record.get("layer"),
            expert_index=record.get("expert"),
            source_shard=str(record["shard"]),
            source_byte_range=(int(record["payload_start"]), int(record["payload_end"])),
            payload_sha256=hashlib.sha256(payload).hexdigest(),
            payload=payload,
        )

    def iter_global_payloads(self) -> Iterator[TensorPayload]:
        """Load global/shared embeddings and output tensors one at a time."""
        for name in self.global_tensor_names():
            yield self._load(name)

    def iter_layer_payloads(self, decision: RouterDecision) -> Iterator[TensorPayload]:
        """Load all non-routed layer tensors plus only router-selected experts."""
        for name in self.layer_tensor_names(decision):
            yield self._load(name)

    def attach(self, runtime: Any) -> None:
        """Register this provider only through an explicit runtime extension hook."""
        register = getattr(runtime, "register_external_weight_provider", None)
        if not callable(register):
            raise KimiRuntimeBridgeError(
                "runtime has no register_external_weight_provider hook; "
                "refusing to monkey-patch an incompatible model"
            )
        register(self)

    def provenance(self) -> dict[str, Any]:
        return {
            "provider": "NeuroCoreKimiWeightProvider",
            "source_model": self.model_id,
            "source_revision": self.revision,
            "index_sha256": self.catalog["index_sha256"],
            "headers_validated": self.catalog["headers_validated"],
            "tensor_count": self.catalog["tensor_count"],
            "shard_count": self.catalog["shard_count"],
            "payload_mode": "on_demand_exact_http_byte_ranges",
            "full_checkpoint_downloaded": False,
            "weight_bytes_embedded_in_ncmap": False,
            "mxfp4_dequantization_performed": False,
            "complete_forward_runtime_provided": False,
        }
