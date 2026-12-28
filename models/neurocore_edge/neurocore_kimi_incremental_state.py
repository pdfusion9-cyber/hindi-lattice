#!/usr/bin/env python3
"""Transactional, compact and persistent KDA/DSA state bank for pinned Kimi K3.1.

This module manages per-token attention state. It does not itself execute the
93-layer decoder, perform embedding lookup, project LM-head logits, sample
tokens, or claim autoregressive generation.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any

import numpy as np
from safetensors.numpy import load_file, save_file

try:
    from neurocore_kimi_dsa_cpu import KimiDSAState, NON_KDA_LAYER_INDICES
    from neurocore_kimi_kda_cpu import KDAState
    from neurocore_kimi_kda_runtime import KimiKDAState
except ImportError:
    from .neurocore_kimi_dsa_cpu import KimiDSAState, NON_KDA_LAYER_INDICES
    from .neurocore_kimi_kda_cpu import KDAState
    from .neurocore_kimi_kda_runtime import KimiKDAState


MODEL_ID = "moonshotai/Kimi-K3.1-Pro"
REVISION = "c51ef0766d2cef8b78c972f97710245f9866c939"
LAYER_COUNT = 93
VOCAB_SIZE = 163840
STATE_SCHEMA_VERSION = 1

# Pinned Kimi attention cache geometry. The tests override these constants
# with small values to avoid allocating production-sized recurrent matrices.
KDA_HEADS = 96
KDA_HEAD_DIM = 128
KDA_PROJECTION_SIZE = KDA_HEADS * KDA_HEAD_DIM
KDA_CONV_HISTORY = 3
DSA_INDEX_DIM = 128
DSA_NUM_HEADS = 96
DSA_HEAD_DIM = 128
DSA_ROPE_DIM = 64

DSA_LAYER_INDICES = tuple(NON_KDA_LAYER_INDICES)
KDA_LAYER_INDICES = tuple(i for i in range(LAYER_COUNT) if i not in set(DSA_LAYER_INDICES))


class KimiIncrementalStateError(ValueError):
    """Invalid token step, cache geometry, or state checkpoint."""


@dataclass
class _PendingToken:
    position: int
    token_id: int
    kda_states: dict[int, KimiKDAState]
    dsa_states: dict[int, KimiDSAState]
    updated_kda: set[int] = field(default_factory=set)
    updated_dsa: set[int] = field(default_factory=set)


def _compact_array(values: Any, shape: tuple[int, ...], label: str) -> np.ndarray:
    try:
        array = np.asarray(values, dtype=np.float32)
    except (TypeError, ValueError, OverflowError) as exc:
        raise KimiIncrementalStateError(f"{label} cannot be converted to float32") from exc
    if array.shape != shape:
        raise KimiIncrementalStateError(f"{label} shape {array.shape} != expected {shape}")
    if not np.isfinite(array).all():
        raise KimiIncrementalStateError(f"{label} contains non-finite values")
    return np.ascontiguousarray(array)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_json(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


@dataclass
class KimiIncrementalStateBank:
    """Per-layer state bank with atomic token commits and Safetensors persistence.

    Real KDA and DSA runtime outputs are compacted to contiguous float32 arrays
    before retention. DSA history remains in float32 as well. A checkpoint is
    saved as one Safetensors file plus a SHA-256 manifest in an atomic directory
    replacement; pickle is never used.
    """

    model_id: str = MODEL_ID
    revision: str = REVISION
    token_history: list[int] = field(default_factory=list)
    _kda_states: dict[int, KimiKDAState] = field(default_factory=dict, repr=False)
    _dsa_states: dict[int, KimiDSAState] = field(default_factory=dict, repr=False)
    _pending: _PendingToken | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if self.model_id != MODEL_ID or self.revision != REVISION:
            raise KimiIncrementalStateError("state bank identity is not the pinned Kimi K3.1 revision")
        if any(type(token) is not int or not 0 <= token < VOCAB_SIZE for token in self.token_history):
            raise KimiIncrementalStateError("token history contains an invalid vocabulary ID")
        if len(self._kda_states) not in (0, len(KDA_LAYER_INDICES)):
            raise KimiIncrementalStateError("restored KDA state bank must be empty or cover all KDA layers")
        if len(self._dsa_states) not in (0, len(DSA_LAYER_INDICES)):
            raise KimiIncrementalStateError("restored DSA state bank must be empty or cover all DSA layers")
        if self._kda_states and set(self._kda_states) != set(KDA_LAYER_INDICES):
            raise KimiIncrementalStateError("restored KDA layer coverage is incomplete")
        if self._dsa_states and set(self._dsa_states) != set(DSA_LAYER_INDICES):
            raise KimiIncrementalStateError("restored DSA layer coverage is incomplete")
        if bool(self._kda_states) != bool(self._dsa_states):
            raise KimiIncrementalStateError("KDA and DSA state banks must be restored together")
        if self.token_history and not self._kda_states:
            raise KimiIncrementalStateError("non-empty token history requires complete KDA and DSA states")

    @property
    def next_position(self) -> int:
        return len(self.token_history)

    @property
    def has_pending_token(self) -> bool:
        return self._pending is not None

    def begin_token(self, token_id: int) -> int:
        if self._pending is not None:
            raise KimiIncrementalStateError("a token step is already active")
        if type(token_id) is not int or not 0 <= token_id < VOCAB_SIZE:
            raise KimiIncrementalStateError("token_id must be a valid pinned Kimi vocabulary ID")
        position = self.next_position
        self._pending = _PendingToken(
            position=position, token_id=token_id,
            kda_states=dict(self._kda_states), dsa_states=dict(self._dsa_states),
        )
        return position

    def kda_state(self, layer_index: int) -> KimiKDAState | None:
        pending = self._require_pending()
        if type(layer_index) is not int or layer_index not in KDA_LAYER_INDICES:
            raise KimiIncrementalStateError("requested layer is not a pinned KDA layer")
        state = pending.kda_states.get(layer_index)
        if state is None:
            return None
        # Keep compact float32 arrays internally; hydrate only the active layer
        # because the KDA kernel consumes Python sequence inputs.
        return KimiKDAState(
            recurrent=KDAState(values=state.recurrent.values.tolist()),
            q_conv=state.q_conv.tolist(),
            k_conv=state.k_conv.tolist(),
            v_conv=state.v_conv.tolist(),
        )

    def dsa_state(self, layer_index: int) -> KimiDSAState | None:
        pending = self._require_pending()
        if type(layer_index) is not int or layer_index not in DSA_LAYER_INDICES:
            raise KimiIncrementalStateError("requested layer is not a pinned DSA/MLA layer")
        state = pending.dsa_states.get(layer_index)
        if state is None:
            return None
        # DSA forward_chunk also consumes Python sequences, not ndarray rows.
        return KimiDSAState(
            layer_index=state.layer_index,
            positions=list(state.positions),
            index_keys=state.index_keys.tolist(),
            k_nope=state.k_nope.tolist(),
            k_pe=state.k_pe.tolist(),
            values=state.values.tolist(),
        )

    def put_kda_state(self, layer_index: int, state: KimiKDAState) -> None:
        pending = self._require_pending()
        if type(layer_index) is not int or layer_index not in KDA_LAYER_INDICES:
            raise KimiIncrementalStateError("cannot store KDA state for a non-KDA layer")
        if layer_index in pending.updated_kda:
            raise KimiIncrementalStateError(f"KDA layer {layer_index} was updated twice in one token step")
        if not isinstance(state, KimiKDAState) or not hasattr(state.recurrent, "values"):
            raise KimiIncrementalStateError("state must be the KimiKDAState returned by KDA forward")
        recurrent = _compact_array(
            state.recurrent.values, (KDA_HEADS, KDA_HEAD_DIM, KDA_HEAD_DIM),
            f"KDA layer {layer_index} recurrent matrix",
        )
        conv_shape = (KDA_PROJECTION_SIZE, KDA_CONV_HISTORY)
        compacted = KimiKDAState(
            recurrent=KDAState(values=recurrent),
            q_conv=_compact_array(state.q_conv, conv_shape, f"KDA layer {layer_index} q convolution history"),
            k_conv=_compact_array(state.k_conv, conv_shape, f"KDA layer {layer_index} k convolution history"),
            v_conv=_compact_array(state.v_conv, conv_shape, f"KDA layer {layer_index} v convolution history"),
        )
        pending.kda_states[layer_index] = compacted
        pending.updated_kda.add(layer_index)

    def put_dsa_state(self, layer_index: int, state: KimiDSAState) -> None:
        pending = self._require_pending()
        if type(layer_index) is not int or layer_index not in DSA_LAYER_INDICES:
            raise KimiIncrementalStateError("cannot store DSA state for a non-DSA layer")
        if layer_index in pending.updated_dsa:
            raise KimiIncrementalStateError(f"DSA layer {layer_index} was updated twice in one token step")
        if not isinstance(state, KimiDSAState) or state.layer_index != layer_index:
            raise KimiIncrementalStateError("state must belong to the selected Kimi DSA layer")
        expected_positions = list(range(pending.position + 1))
        if state.positions != expected_positions:
            raise KimiIncrementalStateError(
                f"DSA layer {layer_index} cache positions do not cover 0..{pending.position}"
            )
        seq = len(expected_positions)
        compacted = KimiDSAState(
            layer_index=layer_index,
            positions=list(state.positions),
            index_keys=_compact_array(state.index_keys, (seq, DSA_INDEX_DIM),
                                      f"DSA layer {layer_index} index keys"),
            k_nope=_compact_array(state.k_nope, (seq, DSA_NUM_HEADS, DSA_HEAD_DIM),
                                  f"DSA layer {layer_index} K-nope cache"),
            k_pe=_compact_array(state.k_pe, (seq, DSA_ROPE_DIM),
                                f"DSA layer {layer_index} K-PE cache"),
            values=_compact_array(state.values, (seq, DSA_NUM_HEADS, DSA_HEAD_DIM),
                                  f"DSA layer {layer_index} value cache"),
        )
        pending.dsa_states[layer_index] = compacted
        pending.updated_dsa.add(layer_index)

    def commit_token(self) -> int:
        pending = self._require_pending()
        missing_kda = sorted(set(KDA_LAYER_INDICES) - pending.updated_kda)
        missing_dsa = sorted(set(DSA_LAYER_INDICES) - pending.updated_dsa)
        if missing_kda or missing_dsa:
            raise KimiIncrementalStateError(
                f"cannot commit incomplete token step; missing KDA={missing_kda}, DSA={missing_dsa}"
            )
        if set(pending.kda_states) != set(KDA_LAYER_INDICES):
            raise KimiIncrementalStateError("committed KDA state bank does not cover all 69 layers")
        if set(pending.dsa_states) != set(DSA_LAYER_INDICES):
            raise KimiIncrementalStateError("committed DSA state bank does not cover all 24 layers")
        expected_positions = list(range(pending.position + 1))
        for layer_index, state in pending.dsa_states.items():
            if state.positions != expected_positions:
                raise KimiIncrementalStateError(
                    f"DSA layer {layer_index} cache is not aligned to token history"
                )
        self._kda_states = pending.kda_states
        self._dsa_states = pending.dsa_states
        self.token_history.append(pending.token_id)
        self._pending = None
        return self.next_position

    def abort_token(self) -> None:
        """Discard partial updates while retaining the last fully committed step."""
        self._require_pending()
        self._pending = None

    def _require_pending(self) -> _PendingToken:
        if self._pending is None:
            raise KimiIncrementalStateError("begin_token must be called before accessing layer state")
        return self._pending

    def coverage(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "revision": self.revision,
            "committed_tokens": len(self.token_history),
            "next_position": self.next_position,
            "kda_layer_count": len(self._kda_states),
            "expected_kda_layer_count": len(KDA_LAYER_INDICES),
            "dsa_layer_count": len(self._dsa_states),
            "expected_dsa_layer_count": len(DSA_LAYER_INDICES),
            "complete_attention_state": (
                set(self._kda_states) == set(KDA_LAYER_INDICES)
                and set(self._dsa_states) == set(DSA_LAYER_INDICES)
            ),
            "state_dtype": "float32",
            "disk_persistence": True,
            "full_decoder_generation": False,
        }

    def save(self, directory: str | Path) -> dict[str, Any]:
        """Atomically write a complete committed state checkpoint."""
        if self._pending is not None:
            raise KimiIncrementalStateError("cannot checkpoint while a token step is pending")
        if not self.token_history or set(self._kda_states) != set(KDA_LAYER_INDICES) or set(self._dsa_states) != set(DSA_LAYER_INDICES):
            raise KimiIncrementalStateError("only a non-empty complete 93-layer state can be checkpointed")

        tensors: dict[str, np.ndarray] = {
            "token_history": np.asarray(self.token_history, dtype=np.int32),
        }
        for layer in KDA_LAYER_INDICES:
            state = self._kda_states[layer]
            tensors[f"kda_{layer:02d}_recurrent"] = _compact_array(
                state.recurrent.values, (KDA_HEADS, KDA_HEAD_DIM, KDA_HEAD_DIM),
                f"KDA layer {layer} recurrent matrix",
            )
            for name in ("q_conv", "k_conv", "v_conv"):
                tensors[f"kda_{layer:02d}_{name}"] = _compact_array(
                    getattr(state, name), (KDA_PROJECTION_SIZE, KDA_CONV_HISTORY),
                    f"KDA layer {layer} {name}",
                )
        for layer in DSA_LAYER_INDICES:
            state = self._dsa_states[layer]
            seq = len(self.token_history)
            if state.positions != list(range(seq)):
                raise KimiIncrementalStateError(f"DSA layer {layer} cache position mismatch")
            tensors[f"dsa_{layer:02d}_index_keys"] = _compact_array(
                state.index_keys, (seq, DSA_INDEX_DIM), f"DSA layer {layer} index keys",
            )
            tensors[f"dsa_{layer:02d}_k_nope"] = _compact_array(
                state.k_nope, (seq, DSA_NUM_HEADS, DSA_HEAD_DIM), f"DSA layer {layer} K-nope",
            )
            tensors[f"dsa_{layer:02d}_k_pe"] = _compact_array(
                state.k_pe, (seq, DSA_ROPE_DIM), f"DSA layer {layer} K-PE",
            )
            tensors[f"dsa_{layer:02d}_values"] = _compact_array(
                state.values, (seq, DSA_NUM_HEADS, DSA_HEAD_DIM), f"DSA layer {layer} values",
            )

        target = Path(directory).expanduser().resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        temp = Path(tempfile.mkdtemp(prefix=f".{target.name}.tmp-", dir=str(target.parent)))
        backup = target.with_name(f".{target.name}.previous")
        try:
            tensor_path = temp / "attention_state.safetensors"
            metadata = {
                "model_id": self.model_id,
                "revision": self.revision,
                "schema_version": str(STATE_SCHEMA_VERSION),
                "committed_tokens": str(len(self.token_history)),
            }
            save_file(tensors, str(tensor_path), metadata=metadata)
            manifest = {
                **metadata,
                "token_history": self.token_history,
                "tensor_file": tensor_path.name,
                "tensor_sha256": _sha256_file(tensor_path),
                "tensor_bytes": tensor_path.stat().st_size,
                "kda_layers": list(KDA_LAYER_INDICES),
                "dsa_layers": list(DSA_LAYER_INDICES),
                "dtype": "float32",
            }
            manifest_path = temp / "manifest.json"
            manifest_path.write_bytes(_canonical_json(manifest) + b"\n")
            with manifest_path.open("rb") as stream:
                os.fsync(stream.fileno())
            if backup.exists():
                shutil.rmtree(backup)
            if target.exists():
                os.replace(target, backup)
            os.replace(temp, target)
            if backup.exists():
                shutil.rmtree(backup)
        except Exception:
            shutil.rmtree(temp, ignore_errors=True)
            if backup.exists() and not target.exists():
                os.replace(backup, target)
            raise
        return {
            "status": "PASS_KIMI_INCREMENTAL_STATE_CHECKPOINT",
            "directory": str(target),
            "committed_tokens": len(self.token_history),
            "tensor_bytes": manifest["tensor_bytes"],
            "tensor_sha256": manifest["tensor_sha256"],
            "kda_layers": len(KDA_LAYER_INDICES),
            "dsa_layers": len(DSA_LAYER_INDICES),
        }

    @classmethod
    def load(cls, directory: str | Path) -> "KimiIncrementalStateBank":
        """Load a checkpoint only after validating its manifest and tensor hash."""
        target = Path(directory).expanduser().resolve()
        manifest_path = target / "manifest.json"
        if not manifest_path.is_file():
            raise KimiIncrementalStateError("state checkpoint manifest is missing")
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise KimiIncrementalStateError(f"state checkpoint manifest is invalid: {exc}") from exc
        if (manifest.get("model_id") != MODEL_ID or manifest.get("revision") != REVISION
                or manifest.get("schema_version") != str(STATE_SCHEMA_VERSION)
                or manifest.get("dtype") != "float32"):
            raise KimiIncrementalStateError("state checkpoint identity/schema/dtype mismatch")
        if manifest.get("kda_layers") != list(KDA_LAYER_INDICES) or manifest.get("dsa_layers") != list(DSA_LAYER_INDICES):
            raise KimiIncrementalStateError("state checkpoint attention layer inventory mismatch")
        tensor_path = target / str(manifest.get("tensor_file", ""))
        if not tensor_path.is_file() or _sha256_file(tensor_path) != manifest.get("tensor_sha256"):
            raise KimiIncrementalStateError("state checkpoint Safetensors SHA-256 mismatch")
        try:
            tensors = load_file(str(tensor_path))
        except Exception as exc:
            raise KimiIncrementalStateError(f"cannot load Safetensors state checkpoint: {exc}") from exc
        token_history = manifest.get("token_history")
        if (not isinstance(token_history, list) or not token_history
                or len(token_history) != int(manifest.get("committed_tokens", -1))
                or any(type(token) is not int or not 0 <= token < VOCAB_SIZE for token in token_history)):
            raise KimiIncrementalStateError("state checkpoint token history is invalid")
        expected_names = {"token_history"}
        for layer in KDA_LAYER_INDICES:
            expected_names.update({
                f"kda_{layer:02d}_recurrent", f"kda_{layer:02d}_q_conv",
                f"kda_{layer:02d}_k_conv", f"kda_{layer:02d}_v_conv",
            })
        for layer in DSA_LAYER_INDICES:
            expected_names.update({
                f"dsa_{layer:02d}_index_keys", f"dsa_{layer:02d}_k_nope",
                f"dsa_{layer:02d}_k_pe", f"dsa_{layer:02d}_values",
            })
        if set(tensors) != expected_names:
            raise KimiIncrementalStateError("state checkpoint tensor inventory mismatch")
        if tensors["token_history"].astype(np.int64).tolist() != token_history:
            raise KimiIncrementalStateError("Safetensors token history does not match manifest")

        kda_states: dict[int, KimiKDAState] = {}
        for layer in KDA_LAYER_INDICES:
            prefix = f"kda_{layer:02d}_"
            recurrent = _compact_array(
                tensors[prefix + "recurrent"], (KDA_HEADS, KDA_HEAD_DIM, KDA_HEAD_DIM),
                f"KDA layer {layer} recurrent matrix",
            )
            conv_shape = (KDA_PROJECTION_SIZE, KDA_CONV_HISTORY)
            q_conv = _compact_array(tensors[prefix + "q_conv"], conv_shape, f"KDA layer {layer} q conv")
            k_conv = _compact_array(tensors[prefix + "k_conv"], conv_shape, f"KDA layer {layer} k conv")
            v_conv = _compact_array(tensors[prefix + "v_conv"], conv_shape, f"KDA layer {layer} v conv")
            kda_states[layer] = KimiKDAState(
                recurrent=KDAState(values=recurrent), q_conv=q_conv, k_conv=k_conv, v_conv=v_conv,
            )

        seq = len(token_history)
        dsa_states: dict[int, KimiDSAState] = {}
        for layer in DSA_LAYER_INDICES:
            prefix = f"dsa_{layer:02d}_"
            dsa_states[layer] = KimiDSAState(
                layer_index=layer,
                positions=list(range(seq)),
                index_keys=_compact_array(tensors[prefix + "index_keys"], (seq, DSA_INDEX_DIM),
                                          f"DSA layer {layer} index keys"),
                k_nope=_compact_array(tensors[prefix + "k_nope"], (seq, DSA_NUM_HEADS, DSA_HEAD_DIM),
                                      f"DSA layer {layer} K-nope"),
                k_pe=_compact_array(tensors[prefix + "k_pe"], (seq, DSA_ROPE_DIM),
                                    f"DSA layer {layer} K-PE"),
                values=_compact_array(tensors[prefix + "values"], (seq, DSA_NUM_HEADS, DSA_HEAD_DIM),
                                      f"DSA layer {layer} values"),
            )
        bank = cls(
            token_history=token_history,
            _kda_states=kda_states,
            _dsa_states=dsa_states,
        )
        return bank
