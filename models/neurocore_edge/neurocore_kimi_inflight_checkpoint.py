#!/usr/bin/env python3
"""Integrity-checked persistence for a partially executed Kimi token step.

This stores only decoder attention/session state and route metadata. It never
stores or compresses model weights. A resumed bank remains an uncommitted
single-token transaction until all 93 layers have completed.
"""
from __future__ import annotations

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
    from neurocore_kimi_incremental_state import (
        MODEL_ID, REVISION, KDA_LAYER_INDICES, DSA_LAYER_INDICES,
        KDA_HEADS, KDA_HEAD_DIM, KDA_PROJECTION_SIZE, KDA_CONV_HISTORY,
        DSA_INDEX_DIM, DSA_NUM_HEADS, DSA_HEAD_DIM, DSA_ROPE_DIM,
        KimiIncrementalStateBank, _PendingToken, _compact_array, _sha256_file,
    )
    from neurocore_kimi_kda_cpu import KDAState
    from neurocore_kimi_kda_runtime import KimiKDAState
    from neurocore_kimi_dsa_cpu import KimiDSAState
except ImportError:
    from .neurocore_kimi_incremental_state import (
        MODEL_ID, REVISION, KDA_LAYER_INDICES, DSA_LAYER_INDICES,
        KDA_HEADS, KDA_HEAD_DIM, KDA_PROJECTION_SIZE, KDA_CONV_HISTORY,
        DSA_INDEX_DIM, DSA_NUM_HEADS, DSA_HEAD_DIM, DSA_ROPE_DIM,
        KimiIncrementalStateBank, _PendingToken, _compact_array, _sha256_file,
    )
    from .neurocore_kimi_kda_cpu import KDAState
    from .neurocore_kimi_kda_runtime import KimiKDAState
    from .neurocore_kimi_dsa_cpu import KimiDSAState


class KimiInflightCheckpointError(ValueError):
    """Invalid partially executed token-step checkpoint."""


def save_inflight_checkpoint(bank: KimiIncrementalStateBank, directory: str | Path) -> dict[str, Any]:
    pending = getattr(bank, "_pending", None)
    if pending is None:
        raise KimiInflightCheckpointError("cannot save without an active token transaction")
    if set(pending.kda_states) != set(KDA_LAYER_INDICES):
        raise KimiInflightCheckpointError("inflight checkpoint requires complete base KDA state")
    if set(pending.dsa_states) != set(DSA_LAYER_INDICES):
        raise KimiInflightCheckpointError("inflight checkpoint requires complete base DSA state")
    if pending.position != len(bank.token_history):
        raise KimiInflightCheckpointError("pending position must equal committed token-history length")

    tensors: dict[str, np.ndarray] = {
        "token_history": np.asarray(bank.token_history, dtype=np.int32),
    }
    for layer in KDA_LAYER_INDICES:
        state = pending.kda_states[layer]
        tensors[f"kda_{layer:02d}_recurrent"] = _compact_array(
            state.recurrent.values, (KDA_HEADS, KDA_HEAD_DIM, KDA_HEAD_DIM),
            f"KDA layer {layer} recurrent matrix",
        )
        for name in ("q_conv", "k_conv", "v_conv"):
            tensors[f"kda_{layer:02d}_{name}"] = _compact_array(
                getattr(state, name), (KDA_PROJECTION_SIZE, KDA_CONV_HISTORY),
                f"KDA layer {layer} {name}",
            )

    dsa_lengths: dict[str, int] = {}
    for layer in DSA_LAYER_INDICES:
        state = pending.dsa_states[layer]
        seq = len(state.positions)
        expected = pending.position + (1 if layer in pending.updated_dsa else 0)
        if seq != expected or state.positions != list(range(seq)):
            raise KimiInflightCheckpointError(
                f"DSA layer {layer} sequence must have {expected} positions for its update status"
            )
        dsa_lengths[str(layer)] = seq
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
        tensor_path = temp / "inflight_state.safetensors"
        metadata = {
            "model_id": MODEL_ID,
            "revision": REVISION,
            "schema_version": "1",
            "state_mode": "inflight_token_step",
            "committed_tokens": str(len(bank.token_history)),
            "pending_token_id": str(pending.token_id),
            "pending_position": str(pending.position),
        }
        save_file(tensors, str(tensor_path), metadata=metadata)
        manifest = {
            **metadata,
            "token_history": list(bank.token_history),
            "tensor_file": tensor_path.name,
            "tensor_sha256": _sha256_file(tensor_path),
            "tensor_bytes": tensor_path.stat().st_size,
            "kda_layers": list(KDA_LAYER_INDICES),
            "dsa_layers": list(DSA_LAYER_INDICES),
            "updated_kda_layers": sorted(pending.updated_kda),
            "updated_dsa_layers": sorted(pending.updated_dsa),
            "dsa_sequence_lengths": dsa_lengths,
            "dtype": "float32",
        }
        (temp / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n",
            encoding="utf-8",
        )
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
        "status": "PASS_KIMI_INFLIGHT_CHECKPOINT",
        "directory": str(target),
        "committed_tokens": len(bank.token_history),
        "pending_token_id": pending.token_id,
        "pending_position": pending.position,
        "updated_kda_layers": len(pending.updated_kda),
        "updated_dsa_layers": len(pending.updated_dsa),
        "tensor_bytes": manifest["tensor_bytes"],
        "tensor_sha256": manifest["tensor_sha256"],
    }


def load_inflight_checkpoint(directory: str | Path) -> KimiIncrementalStateBank:
    target = Path(directory).expanduser().resolve()
    manifest_path = target / "manifest.json"
    if not manifest_path.is_file():
        raise KimiInflightCheckpointError("inflight manifest is missing")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise KimiInflightCheckpointError(f"inflight manifest is invalid: {exc}") from exc
    if (manifest.get("model_id") != MODEL_ID or manifest.get("revision") != REVISION
            or manifest.get("schema_version") != "1"
            or manifest.get("state_mode") != "inflight_token_step"
            or manifest.get("dtype") != "float32"):
        raise KimiInflightCheckpointError("inflight checkpoint identity/schema mismatch")
    if manifest.get("kda_layers") != list(KDA_LAYER_INDICES) or manifest.get("dsa_layers") != list(DSA_LAYER_INDICES):
        raise KimiInflightCheckpointError("inflight checkpoint layer inventory mismatch")

    history = manifest.get("token_history")
    if (not isinstance(history, list) or len(history) != int(manifest.get("committed_tokens", -1))
            or any(type(token) is not int or not 0 <= token < 163840 for token in history)):
        raise KimiInflightCheckpointError("inflight committed token history is invalid")
    position = int(manifest.get("pending_position", -1))
    token_id = int(manifest.get("pending_token_id", -1))
    if position != len(history) or not 0 <= token_id < 163840:
        raise KimiInflightCheckpointError("inflight token identity or position is invalid")

    updated_kda = manifest.get("updated_kda_layers")
    updated_dsa = manifest.get("updated_dsa_layers")
    if (not isinstance(updated_kda, list) or not isinstance(updated_dsa, list)
            or any(type(x) is not int or x not in KDA_LAYER_INDICES for x in updated_kda)
            or any(type(x) is not int or x not in DSA_LAYER_INDICES for x in updated_dsa)
            or len(set(updated_kda)) != len(updated_kda)
            or len(set(updated_dsa)) != len(updated_dsa)):
        raise KimiInflightCheckpointError("inflight updated-layer sets are invalid")
    dsa_lengths = manifest.get("dsa_sequence_lengths")
    if not isinstance(dsa_lengths, dict) or set(dsa_lengths) != {str(x) for x in DSA_LAYER_INDICES}:
        raise KimiInflightCheckpointError("inflight DSA sequence-length inventory is invalid")
    for layer in DSA_LAYER_INDICES:
        expected = position + (1 if layer in updated_dsa else 0)
        if dsa_lengths.get(str(layer)) != expected:
            raise KimiInflightCheckpointError(f"inflight DSA layer {layer} sequence length is inconsistent")

    tensor_path = target / str(manifest.get("tensor_file", ""))
    if not tensor_path.is_file() or _sha256_file(tensor_path) != manifest.get("tensor_sha256"):
        raise KimiInflightCheckpointError("inflight Safetensors SHA-256 mismatch")
    try:
        tensors = load_file(str(tensor_path))
    except Exception as exc:
        raise KimiInflightCheckpointError(f"cannot load inflight Safetensors: {exc}") from exc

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
        raise KimiInflightCheckpointError("inflight tensor inventory mismatch")
    if tensors["token_history"].astype(np.int64).tolist() != history:
        raise KimiInflightCheckpointError("inflight Safetensors token history mismatch")

    kda_states = {}
    for layer in KDA_LAYER_INDICES:
        prefix = f"kda_{layer:02d}_"
        recurrent = _compact_array(
            tensors[prefix + "recurrent"], (KDA_HEADS, KDA_HEAD_DIM, KDA_HEAD_DIM),
            f"KDA layer {layer} recurrent",
        )
        conv_shape = (KDA_PROJECTION_SIZE, KDA_CONV_HISTORY)
        kda_states[layer] = KimiKDAState(
            recurrent=KDAState(values=recurrent),
            q_conv=_compact_array(tensors[prefix + "q_conv"], conv_shape, f"KDA {layer} q conv"),
            k_conv=_compact_array(tensors[prefix + "k_conv"], conv_shape, f"KDA {layer} k conv"),
            v_conv=_compact_array(tensors[prefix + "v_conv"], conv_shape, f"KDA {layer} v conv"),
        )

    dsa_states = {}
    for layer in DSA_LAYER_INDICES:
        prefix = f"dsa_{layer:02d}_"
        seq = dsa_lengths[str(layer)]
        dsa_states[layer] = KimiDSAState(
            layer_index=layer, positions=list(range(seq)),
            index_keys=_compact_array(tensors[prefix + "index_keys"], (seq, DSA_INDEX_DIM), f"DSA {layer} index"),
            k_nope=_compact_array(tensors[prefix + "k_nope"], (seq, DSA_NUM_HEADS, DSA_HEAD_DIM), f"DSA {layer} K-nope"),
            k_pe=_compact_array(tensors[prefix + "k_pe"], (seq, DSA_ROPE_DIM), f"DSA {layer} K-PE"),
            values=_compact_array(tensors[prefix + "values"], (seq, DSA_NUM_HEADS, DSA_HEAD_DIM), f"DSA {layer} values"),
        )

    bank = KimiIncrementalStateBank(
        token_history=list(history),
        _kda_states=kda_states,
        _dsa_states=dsa_states,
    )
    bank._pending = _PendingToken(
        position=position, token_id=token_id,
        kda_states=dict(kda_states), dsa_states=dict(dsa_states),
        updated_kda=set(updated_kda), updated_dsa=set(updated_dsa),
    )
    return bank
