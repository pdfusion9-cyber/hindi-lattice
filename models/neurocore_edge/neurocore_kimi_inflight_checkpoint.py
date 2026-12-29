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
    from neurocore_kimi_decoder_block_residual import KimiDecoderResidualState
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
    from .neurocore_kimi_decoder_block_residual import KimiDecoderResidualState


CHECKPOINT_HIDDEN_SIZE = 7168
CHECKPOINT_BLOCK_SIZE = 12


class KimiInflightCheckpointError(ValueError):
    """Invalid partially executed token-step checkpoint."""


def save_inflight_checkpoint(
    bank: KimiIncrementalStateBank,
    directory: str | Path,
    *,
    decoder_residual_state: KimiDecoderResidualState | None = None,
    pending_mlp_delta: Any = None,
    route_trace_events: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    pending = getattr(bank, "_pending", None)
    if pending is None:
        raise KimiInflightCheckpointError("cannot save without an active token transaction")
    stored_kda_layers = sorted(pending.kda_states)
    stored_dsa_layers = sorted(pending.dsa_states)
    if (not set(stored_kda_layers).issubset(set(KDA_LAYER_INDICES))
            or not set(stored_dsa_layers).issubset(set(DSA_LAYER_INDICES))):
        raise KimiInflightCheckpointError("inflight checkpoint contains an unknown attention layer")
    if not stored_kda_layers and not stored_dsa_layers:
        raise KimiInflightCheckpointError("inflight checkpoint has no materialized attention state")
    if pending.position > 0 and (
            set(stored_kda_layers) != set(KDA_LAYER_INDICES)
            or set(stored_dsa_layers) != set(DSA_LAYER_INDICES)):
        raise KimiInflightCheckpointError("non-empty committed context requires complete base attention state")
    if (not set(pending.updated_kda).issubset(set(stored_kda_layers))
            or not set(pending.updated_dsa).issubset(set(stored_dsa_layers))):
        raise KimiInflightCheckpointError("updated attention layers are missing from in-flight state")
    if pending.position != len(bank.token_history):
        raise KimiInflightCheckpointError("pending position must equal committed token-history length")

    tensors: dict[str, np.ndarray] = {
        "token_history": np.asarray(bank.token_history, dtype=np.int32),
    }
    for layer in stored_kda_layers:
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
    for layer in stored_dsa_layers:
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

    runtime_payload = None
    runtime_digest = None
    if decoder_residual_state is not None:
        if not isinstance(decoder_residual_state, KimiDecoderResidualState):
            raise KimiInflightCheckpointError("decoder residual state has the wrong type")
        cursor = decoder_residual_state.next_layer_index
        expected_anchors = (cursor + CHECKPOINT_BLOCK_SIZE - 1) // CHECKPOINT_BLOCK_SIZE
        if (type(cursor) is not int or not 0 <= cursor < 93
                or len(decoder_residual_state.block_residual) != expected_anchors):
            raise KimiInflightCheckpointError("AttnRes cursor or block-anchor count is invalid")
        prefix = _compact_array(
            decoder_residual_state.prefix_sum, (1, CHECKPOINT_HIDDEN_SIZE),
            "decoder AttnRes prefix sum",
        ).tolist()
        anchors = _compact_array(
            decoder_residual_state.block_residual,
            (expected_anchors, 1, CHECKPOINT_HIDDEN_SIZE),
            "decoder AttnRes block residuals",
        ).tolist() if expected_anchors else []
        has_pending = pending_mlp_delta is not None
        if (cursor == 0 and has_pending) or (cursor > 0 and not has_pending):
            raise KimiInflightCheckpointError("pending MLP delta does not match the layer cursor")
        pending_delta_payload = (_compact_array(
            pending_mlp_delta, (1, CHECKPOINT_HIDDEN_SIZE),
            "decoder pending MLP delta",
        ).tolist() if has_pending else None)
        events = route_trace_events or []
        if not isinstance(events, list):
            raise KimiInflightCheckpointError("route_trace_events must be a list")
        runtime_payload = {
            "next_layer_index": cursor,
            "prefix_sum": prefix,
            "block_residual": anchors,
            "pending_mlp_delta": pending_delta_payload,
            "route_trace_events": events,
        }
        try:
            encoded = (json.dumps(runtime_payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")
        except (TypeError, ValueError) as exc:
            raise KimiInflightCheckpointError("decoder runtime state must be finite JSON") from exc
        runtime_digest = hashlib.sha256(encoded).hexdigest()
    elif pending_mlp_delta is not None or route_trace_events:
        raise KimiInflightCheckpointError("runtime vectors/events require decoder_residual_state")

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
        runtime_file = None
        if runtime_payload is not None:
            runtime_path = temp / "decoder_runtime.json"
            runtime_path.write_text(
                json.dumps(runtime_payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n",
                encoding="utf-8",
            )
            runtime_file = runtime_path.name
        manifest = {
            **metadata,
            "token_history": list(bank.token_history),
            "tensor_file": tensor_path.name,
            "tensor_sha256": _sha256_file(tensor_path),
            "tensor_bytes": tensor_path.stat().st_size,
            "kda_layers": list(KDA_LAYER_INDICES),
            "dsa_layers": list(DSA_LAYER_INDICES),
            "stored_kda_layers": stored_kda_layers,
            "stored_dsa_layers": stored_dsa_layers,
            "updated_kda_layers": sorted(pending.updated_kda),
            "updated_dsa_layers": sorted(pending.updated_dsa),
            "dsa_sequence_lengths": dsa_lengths,
            "decoder_runtime_file": runtime_file,
            "decoder_runtime_sha256": runtime_digest,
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
        "next_layer_index": (
            decoder_residual_state.next_layer_index if decoder_residual_state is not None else None
        ),
        "route_event_count": len(route_trace_events or []),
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
    stored_kda_layers = manifest.get("stored_kda_layers", manifest.get("kda_layers"))
    stored_dsa_layers = manifest.get("stored_dsa_layers", manifest.get("dsa_layers"))
    if (not isinstance(stored_kda_layers, list) or not isinstance(stored_dsa_layers, list)
            or any(type(x) is not int or x not in KDA_LAYER_INDICES for x in stored_kda_layers)
            or any(type(x) is not int or x not in DSA_LAYER_INDICES for x in stored_dsa_layers)
            or len(set(stored_kda_layers)) != len(stored_kda_layers)
            or len(set(stored_dsa_layers)) != len(stored_dsa_layers)
            or not set(updated_kda).issubset(set(stored_kda_layers))
            or not set(updated_dsa).issubset(set(stored_dsa_layers))):
        raise KimiInflightCheckpointError("inflight stored-layer inventory is invalid")
    if position > 0 and (
            set(stored_kda_layers) != set(KDA_LAYER_INDICES)
            or set(stored_dsa_layers) != set(DSA_LAYER_INDICES)):
        raise KimiInflightCheckpointError("committed context requires complete stored attention state")
    dsa_lengths = manifest.get("dsa_sequence_lengths")
    if not isinstance(dsa_lengths, dict) or set(dsa_lengths) != {str(x) for x in stored_dsa_layers}:
        raise KimiInflightCheckpointError("inflight DSA sequence-length inventory is invalid")
    for layer in stored_dsa_layers:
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
    for layer in stored_kda_layers:
        expected_names.update({
            f"kda_{layer:02d}_recurrent", f"kda_{layer:02d}_q_conv",
            f"kda_{layer:02d}_k_conv", f"kda_{layer:02d}_v_conv",
        })
    for layer in stored_dsa_layers:
        expected_names.update({
            f"dsa_{layer:02d}_index_keys", f"dsa_{layer:02d}_k_nope",
            f"dsa_{layer:02d}_k_pe", f"dsa_{layer:02d}_values",
        })
    if set(tensors) != expected_names:
        raise KimiInflightCheckpointError("inflight tensor inventory mismatch")
    if tensors["token_history"].astype(np.int64).tolist() != history:
        raise KimiInflightCheckpointError("inflight Safetensors token history mismatch")

    kda_states = {}
    for layer in stored_kda_layers:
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
    for layer in stored_dsa_layers:
        prefix = f"dsa_{layer:02d}_"
        seq = dsa_lengths[str(layer)]
        dsa_states[layer] = KimiDSAState(
            layer_index=layer, positions=list(range(seq)),
            index_keys=_compact_array(tensors[prefix + "index_keys"], (seq, DSA_INDEX_DIM), f"DSA {layer} index"),
            k_nope=_compact_array(tensors[prefix + "k_nope"], (seq, DSA_NUM_HEADS, DSA_HEAD_DIM), f"DSA {layer} K-nope"),
            k_pe=_compact_array(tensors[prefix + "k_pe"], (seq, DSA_ROPE_DIM), f"DSA {layer} K-PE"),
            values=_compact_array(tensors[prefix + "values"], (seq, DSA_NUM_HEADS, DSA_HEAD_DIM), f"DSA {layer} values"),
        )

    base_kda_states = kda_states if history else {}
    base_dsa_states = dsa_states if history else {}
    bank = KimiIncrementalStateBank(
        token_history=list(history),
        _kda_states=base_kda_states,
        _dsa_states=base_dsa_states,
    )
    bank._pending = _PendingToken(
        position=position, token_id=token_id,
        kda_states=dict(kda_states), dsa_states=dict(dsa_states),
        updated_kda=set(updated_kda), updated_dsa=set(updated_dsa),
    )
    bank._decoder_residual_state = None
    bank._pending_mlp_delta = None
    bank._route_trace_events = []
    runtime_name = manifest.get("decoder_runtime_file")
    runtime_sha = manifest.get("decoder_runtime_sha256")
    if runtime_name is not None:
        runtime_path = target / str(runtime_name)
        if (runtime_path.name != "decoder_runtime.json" or not runtime_path.is_file()
                or _sha256_file(runtime_path) != runtime_sha):
            raise KimiInflightCheckpointError("decoder runtime JSON SHA-256 mismatch")
        try:
            runtime = json.loads(runtime_path.read_text(encoding="utf-8"))
            cursor = runtime.get("next_layer_index")
            anchors = runtime.get("block_residual")
            prefix = runtime.get("prefix_sum")
            pending_delta = runtime.get("pending_mlp_delta")
            events = runtime.get("route_trace_events")
            if (type(cursor) is not int or not 0 <= cursor < 93
                    or not isinstance(anchors, list) or not isinstance(prefix, list)
                    or not isinstance(events, list)):
                raise ValueError("runtime metadata is invalid")
            expected_anchors = (cursor + CHECKPOINT_BLOCK_SIZE - 1) // CHECKPOINT_BLOCK_SIZE
            if len(anchors) != expected_anchors or len(prefix) != 1:
                raise ValueError("runtime AttnRes geometry does not match layer cursor")
            bank._decoder_residual_state = KimiDecoderResidualState(
                prefix_sum=_compact_array(prefix, (1, CHECKPOINT_HIDDEN_SIZE), "decoder prefix").tolist(),
                block_residual=(
                    _compact_array(anchors, (expected_anchors, 1, CHECKPOINT_HIDDEN_SIZE), "decoder anchors").tolist()
                    if expected_anchors else []
                ),
                next_layer_index=cursor,
            )
            if cursor == 0 and pending_delta is not None:
                raise ValueError("layer-zero runtime cannot have pending MLP delta")
            if cursor > 0:
                bank._pending_mlp_delta = _compact_array(
                    pending_delta, (1, CHECKPOINT_HIDDEN_SIZE), "decoder pending delta",
                ).tolist()
            json.dumps(events, ensure_ascii=False, allow_nan=False)
            bank._route_trace_events = events
        except (TypeError, ValueError, KeyError) as exc:
            raise KimiInflightCheckpointError(f"decoder runtime payload is invalid: {exc}") from exc
    elif runtime_sha is not None:
        raise KimiInflightCheckpointError("decoder runtime digest exists without a runtime file")
    return bank
