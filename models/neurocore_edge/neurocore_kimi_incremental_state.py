#!/usr/bin/env python3
"""Transactional per-token KDA/DSA state bank for pinned Kimi K3.1 generation.

This module only manages attention state between decoder token steps. It does
not execute the 93-layer decoder, perform embedding lookup, project LM-head
logits, sample tokens, or persist state to disk.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

try:
    from neurocore_kimi_dsa_cpu import KimiDSAState, NON_KDA_LAYER_INDICES
    from neurocore_kimi_kda_runtime import KimiKDAState
except ImportError:
    from .neurocore_kimi_dsa_cpu import KimiDSAState, NON_KDA_LAYER_INDICES
    from .neurocore_kimi_kda_runtime import KimiKDAState


MODEL_ID = "moonshotai/Kimi-K3.1-Pro"
REVISION = "c51ef0766d2cef8b78c972f97710245f9866c939"
LAYER_COUNT = 93
VOCAB_SIZE = 163840
DSA_LAYER_INDICES = tuple(NON_KDA_LAYER_INDICES)
KDA_LAYER_INDICES = tuple(i for i in range(LAYER_COUNT) if i not in set(DSA_LAYER_INDICES))


class KimiIncrementalStateError(ValueError):
    """Invalid token step or per-layer KDA/DSA cache state."""


@dataclass
class _PendingToken:
    position: int
    token_id: int
    kda_states: dict[int, KimiKDAState]
    dsa_states: dict[int, KimiDSAState]
    updated_kda: set[int] = field(default_factory=set)
    updated_dsa: set[int] = field(default_factory=set)


@dataclass
class KimiIncrementalStateBank:
    """Hold per-layer attention states and commit only complete token steps.

    The KDA and DSA runtimes return new state objects; callers must pass those
    returned states to put_kda_state/put_dsa_state. Existing committed states
    remain available as inputs for the next token. The bank is in-memory only.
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
            position=position,
            token_id=token_id,
            kda_states=dict(self._kda_states),
            dsa_states=dict(self._dsa_states),
        )
        return position

    def kda_state(self, layer_index: int) -> KimiKDAState | None:
        pending = self._require_pending()
        if type(layer_index) is not int or layer_index not in KDA_LAYER_INDICES:
            raise KimiIncrementalStateError("requested layer is not a pinned KDA layer")
        return pending.kda_states.get(layer_index)

    def dsa_state(self, layer_index: int) -> KimiDSAState | None:
        pending = self._require_pending()
        if type(layer_index) is not int or layer_index not in DSA_LAYER_INDICES:
            raise KimiIncrementalStateError("requested layer is not a pinned DSA/MLA layer")
        return pending.dsa_states.get(layer_index)

    def put_kda_state(self, layer_index: int, state: KimiKDAState) -> None:
        pending = self._require_pending()
        if type(layer_index) is not int or layer_index not in KDA_LAYER_INDICES:
            raise KimiIncrementalStateError("cannot store KDA state for a non-KDA layer")
        if layer_index in pending.updated_kda:
            raise KimiIncrementalStateError(f"KDA layer {layer_index} was updated twice in one token step")
        if not isinstance(state, KimiKDAState):
            raise KimiIncrementalStateError("state must be the KimiKDAState returned by KDA forward")
        pending.kda_states[layer_index] = state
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
        if (len(state.index_keys) != len(expected_positions)
                or len(state.k_nope) != len(expected_positions)
                or len(state.k_pe) != len(expected_positions)
                or len(state.values) != len(expected_positions)):
            raise KimiIncrementalStateError("DSA state arrays do not match the committed token position")
        pending.dsa_states[layer_index] = state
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
        for layer_index, state in pending.dsa_states.items():
            if state.positions != list(range(pending.position + 1)):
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
            "disk_persistence": False,
            "full_decoder_generation": False,
        }
