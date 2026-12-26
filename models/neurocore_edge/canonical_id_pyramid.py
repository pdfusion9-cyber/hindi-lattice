"""Global content-addressed IDs for a shared NeuroCore pyramid-DAG.

Canonical nodes are stored once globally. Layers and tensors reference the same
atom/code/residual IDs; references are edges, never copies of node payloads.
"""
from __future__ import annotations

import base64
import hashlib
import json
import math
import struct
from dataclasses import dataclass
from typing import Callable, Iterable, Mapping, Sequence


SCHEMA_VERSION = 1
_DOMAIN = b"NEUROCORE-CANONICAL-PYRAMID\x00"
_KIND_LEVEL = {
    "model_root": 0,
    "section": 1,
    "layer": 2,
    "tensor": 3,
    "tile": 4,
    "atom": 5,
    "coefficient_vector": 5,
    "residual_vector": 5,
    "scale": 5,
    "codec_table": 5,
}


class CanonicalPyramidError(ValueError):
    """Invalid canonical ID, node, edge, archive, or pyramid structure."""


@dataclass(frozen=True)
class _Node:
    node_id: str
    kind: str
    level: int
    payload: object
    payload_bytes: bytes
    children: tuple[tuple[str, int, str], ...]


@dataclass(frozen=True)
class _Edge:
    edge_id: str
    parent_id: str
    role: str
    slot: int
    child_id: str


def _normalize(value: object) -> object:
    """Convert supported values to deterministic JSON-compatible data."""
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise CanonicalPyramidError("payload floats must be finite")
        return {"$float64_be": struct.pack(">d", value).hex()}
    if isinstance(value, bytes):
        return {"$bytes_base64": base64.b64encode(value).decode("ascii")}
    if isinstance(value, (tuple, list)):
        return [_normalize(item) for item in value]
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise CanonicalPyramidError("payload mapping keys must be strings")
        if "$float64_be" in value or "$bytes_base64" in value:
            raise CanonicalPyramidError("payload uses a reserved canonical encoding key")
        return {key: _normalize(value[key]) for key in sorted(value)}
    raise CanonicalPyramidError(f"unsupported payload type: {type(value).__name__}")


def _denormalize(value: object) -> object:
    if isinstance(value, list):
        return [_denormalize(item) for item in value]
    if isinstance(value, dict):
        if set(value) == {"$float64_be"}:
            try:
                raw = bytes.fromhex(value["$float64_be"])
                if len(raw) != 8:
                    raise ValueError
                number = struct.unpack(">d", raw)[0]
                if not math.isfinite(number):
                    raise ValueError
                return number
            except (TypeError, ValueError, struct.error) as exc:
                raise CanonicalPyramidError("invalid canonical float payload") from exc
        if set(value) == {"$bytes_base64"}:
            try:
                return base64.b64decode(value["$bytes_base64"], validate=True)
            except (TypeError, ValueError) as exc:
                raise CanonicalPyramidError("invalid canonical byte payload") from exc
        return {key: _denormalize(item) for key, item in value.items()}
    return value


def _canonical_json(value: object) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _encode_child_refs(children: Sequence[tuple[str, int, str]]) -> bytes:
    output = bytearray(struct.pack(">I", len(children)))
    for role, slot, child_id in children:
        role_raw = role.encode("utf-8")
        child_raw = child_id.encode("ascii")
        output.extend(struct.pack(">H", len(role_raw)))
        output.extend(role_raw)
        output.extend(struct.pack(">Q", slot))
        output.extend(struct.pack(">H", len(child_raw)))
        output.extend(child_raw)
    return bytes(output)


def _node_id(kind: str, payload_bytes: bytes,
             children: Sequence[tuple[str, int, str]]) -> str:
    kind_raw = kind.encode("ascii")
    preimage = (
        _DOMAIN + struct.pack(">H", SCHEMA_VERSION)
        + struct.pack(">H", len(kind_raw)) + kind_raw
        + struct.pack(">Q", len(payload_bytes)) + payload_bytes
        + _encode_child_refs(children)
    )
    return f"NC{SCHEMA_VERSION}:{kind}:{hashlib.sha256(preimage).hexdigest()}"


def _edge_id(parent_id: str, role: str, slot: int, child_id: str) -> str:
    parts = (
        parent_id.encode("ascii"), role.encode("utf-8"),
        struct.pack(">Q", slot), child_id.encode("ascii"),
    )
    preimage = b"NC-EDGE\x00" + b"".join(
        struct.pack(">I", len(part)) + part for part in parts
    )
    return "NCE1:" + hashlib.sha256(preimage).hexdigest()


class CanonicalIdPyramid:
    """Interns globally shared nodes in a strict six-level pyramid DAG.

    Build bottom-up: canonical atoms/codebooks -> tiles -> tensors -> layers
    -> sections -> one model root. IDs are global content identities, not
    parent-local sub-IDs. Multiple parents may reference one child node.
    """

    def __init__(self) -> None:
        self._nodes: dict[str, _Node] = {}
        self._edges: dict[str, _Edge] = {}

    @property
    def node_count(self) -> int:
        return len(self._nodes)

    @property
    def edge_count(self) -> int:
        return len(self._edges)

    def add_node(
        self,
        kind: str,
        payload: object,
        children: Iterable[tuple[str, int, str]] = (),
    ) -> str:
        if kind not in _KIND_LEVEL:
            raise CanonicalPyramidError(f"unknown node kind: {kind}")
        normalized = _normalize(payload)
        payload_bytes = _canonical_json(normalized)
        refs: list[tuple[str, int, str]] = []
        used_slots: set[tuple[str, int]] = set()
        parent_level = _KIND_LEVEL[kind]

        for item in children:
            if not isinstance(item, (tuple, list)) or len(item) != 3:
                raise CanonicalPyramidError("child refs must be (role, slot, child_id)")
            role, slot, child_id = item
            if not isinstance(role, str) or not role:
                raise CanonicalPyramidError("edge role must be a non-empty string")
            if type(slot) is not int or slot < 0:
                raise CanonicalPyramidError("edge slot must be a non-negative integer")
            if not isinstance(child_id, str) or child_id not in self._nodes:
                raise CanonicalPyramidError("child ID must reference an existing canonical node")
            if parent_level >= self._nodes[child_id].level:
                raise CanonicalPyramidError("pyramid edges must point strictly downward")
            key = (role, slot)
            if key in used_slots:
                raise CanonicalPyramidError("duplicate edge role/slot in one parent")
            used_slots.add(key)
            refs.append((role, slot, child_id))

        refs.sort(key=lambda ref: (ref[0], ref[1], ref[2]))
        child_refs = tuple(refs)
        node_id = _node_id(kind, payload_bytes, child_refs)

        existing = self._nodes.get(node_id)
        if existing is not None:
            if (existing.kind != kind or existing.payload_bytes != payload_bytes
                    or existing.children != child_refs):
                raise CanonicalPyramidError("content-address collision detected")
            return node_id

        node = _Node(node_id, kind, parent_level, normalized, payload_bytes, child_refs)
        pending_edges = [
            _Edge(_edge_id(node_id, role, slot, child_id),
                  node_id, role, slot, child_id)
            for role, slot, child_id in child_refs
        ]
        if any(edge.edge_id in self._edges for edge in pending_edges):
            raise CanonicalPyramidError("duplicate canonical edge detected")

        self._nodes[node_id] = node
        for edge in pending_edges:
            self._edges[edge.edge_id] = edge
        return node_id

    def get_node(self, node_id: str) -> dict:
        try:
            node = self._nodes[node_id]
        except KeyError as exc:
            raise CanonicalPyramidError("unknown node ID") from exc
        return {
            "node_id": node.node_id,
            "kind": node.kind,
            "level": node.level,
            "payload": _denormalize(node.payload),
            "children": [
                {"role": role, "slot": slot, "child_id": child_id}
                for role, slot, child_id in node.children
            ],
        }

    def reconstruct_tile(
        self,
        tile_id: str,
        payload_decoders: Mapping[str, Callable[[object], Sequence[float]]] | None = None,
    ) -> list[float]:
        """Random-access reconstruct one tile without materializing its model.

        Default payload form is {"values": [...]} for atom/coefficient/residual
        nodes, and {"value": scalar} for a scale node. Production packed codecs
        plug in kind-specific payload_decoders and decode only referenced IDs.
        """
        if tile_id not in self._nodes or self._nodes[tile_id].kind != "tile":
            raise CanonicalPyramidError("tile_id must identify a tile node")
        node = self._nodes[tile_id]
        refs: dict[str, list[tuple[int, _Node]]] = {}
        for role, slot, child_id in node.children:
            child = self._nodes[child_id]
            refs.setdefault(role, []).append((slot, child))
        atom_refs = sorted(refs.get("atom", []), key=lambda item: item[0])
        coefficient_refs = refs.get("coefficient", []) or refs.get("coefficient_vector", [])
        residual_refs = refs.get("residual", []) or refs.get("residual_vector", [])
        scale_refs = refs.get("scale", [])

        if not atom_refs or len(coefficient_refs) != 1:
            raise CanonicalPyramidError("tile needs atom references and exactly one coefficient vector")
        if len(residual_refs) > 1 or len(scale_refs) > 1:
            raise CanonicalPyramidError("tile can contain at most one residual and one scale node")
        coefficient_node = coefficient_refs[0][1]
        decoders = payload_decoders or {}

        def read_vector(child: _Node) -> list[float]:
            decoder = decoders.get(child.kind)
            raw = decoder(_denormalize(child.payload)) if decoder else _denormalize(child.payload)
            if isinstance(raw, Mapping):
                raw = raw.get("values")
            if not isinstance(raw, (tuple, list)) or not raw:
                raise CanonicalPyramidError(f"{child.kind} payload must decode to a non-empty vector")
            result = [float(value) for value in raw]
            if any(not math.isfinite(value) for value in result):
                raise CanonicalPyramidError(f"{child.kind} decoded vector contains non-finite values")
            return result

        coefficients = read_vector(coefficient_node)
        if len(coefficients) != len(atom_refs):
            raise CanonicalPyramidError("coefficient count must match atom reference count")
        atoms = [read_vector(child) for _, child in atom_refs]
        width = len(atoms[0])
        if any(len(atom) != width for atom in atoms):
            raise CanonicalPyramidError("referenced atoms have inconsistent vector dimensions")
        # Preserve exact source bits for the identity-tile baseline. In
        # particular, Python's sum() starts at +0.0 and can turn a lone -0.0
        # into +0.0, breaking byte-exact FP32 reconstruction.
        if (len(atoms) == 1 and coefficients[0] == 1.0
                and not residual_refs and not scale_refs):
            result = list(atoms[0])
        else:
            result = [
                sum(coefficients[index] * atoms[index][column] for index in range(len(atoms)))
                for column in range(width)
            ]

        if residual_refs:
            residual = read_vector(residual_refs[0][1])
            if len(residual) != width:
                raise CanonicalPyramidError("residual dimension does not match atom dimension")
            result = [left + right for left, right in zip(result, residual)]

        if scale_refs:
            scale_payload = _denormalize(scale_refs[0][1].payload)
            scale_value = scale_payload.get("value") if isinstance(scale_payload, Mapping) else scale_payload
            if not isinstance(scale_value, (int, float)) or not math.isfinite(float(scale_value)):
                raise CanonicalPyramidError("scale node must contain one finite scalar value")
            result = [value * float(scale_value) for value in result]
        return result

    def validate(self, root_id: str) -> dict:
        if root_id not in self._nodes or self._nodes[root_id].kind != "model_root":
            raise CanonicalPyramidError("root_id must identify the model_root")
        roots = [node.node_id for node in self._nodes.values()
                 if node.kind == "model_root"]
        if roots != [root_id]:
            raise CanonicalPyramidError("pyramid must contain exactly one model root")

        expected_edges: dict[str, _Edge] = {}
        parent_counts: dict[str, int] = {node_id: 0 for node_id in self._nodes}
        adjacency: dict[str, list[str]] = {node_id: [] for node_id in self._nodes}
        fingerprints: dict[tuple[str, bytes, tuple], str] = {}

        for node in self._nodes.values():
            if node.level != _KIND_LEVEL[node.kind]:
                raise CanonicalPyramidError("node level does not match its type")
            if _node_id(node.kind, node.payload_bytes, node.children) != node.node_id:
                raise CanonicalPyramidError("node ID does not match canonical content")
            fingerprint = (node.kind, node.payload_bytes, node.children)
            prior = fingerprints.get(fingerprint)
            if prior is not None and prior != node.node_id:
                raise CanonicalPyramidError("duplicate canonical node record")
            fingerprints[fingerprint] = node.node_id

            for role, slot, child_id in node.children:
                child = self._nodes.get(child_id)
                if child is None:
                    raise CanonicalPyramidError("dangling child reference")
                if node.level >= child.level:
                    raise CanonicalPyramidError("edge violates strict pyramid levels")
                edge = _Edge(_edge_id(node.node_id, role, slot, child_id),
                             node.node_id, role, slot, child_id)
                if edge.edge_id in expected_edges:
                    raise CanonicalPyramidError("duplicate edge identity")
                expected_edges[edge.edge_id] = edge
                parent_counts[child_id] += 1
                adjacency[node.node_id].append(child_id)

        if set(expected_edges) != set(self._edges):
            raise CanonicalPyramidError("stored edge index does not match node references")
        for edge_id, edge in expected_edges.items():
            if self._edges[edge_id] != edge:
                raise CanonicalPyramidError("edge record integrity check failed")
        if parent_counts[root_id] != 0:
            raise CanonicalPyramidError("model root cannot have a parent")
        if any(count == 0 for node_id, count in parent_counts.items() if node_id != root_id):
            raise CanonicalPyramidError("unreferenced node exists outside the model pyramid")

        visited: set[str] = set()
        stack = [root_id]
        while stack:
            current = stack.pop()
            if current in visited:
                continue
            visited.add(current)
            stack.extend(adjacency[current])
        if visited != set(self._nodes):
            raise CanonicalPyramidError("not all canonical nodes are reachable from the root")

        level_counts = {str(level): 0 for level in range(6)}
        shared_count = 0
        for node_id, node in self._nodes.items():
            level_counts[str(node.level)] += 1
            if parent_counts[node_id] > 1:
                shared_count += 1
        return {
            "status": "VALID_CANONICAL_PYRAMID_DAG",
            "schema_version": SCHEMA_VERSION,
            "root_id": root_id,
            "node_count": len(self._nodes),
            "edge_count": len(self._edges),
            "shared_node_count": shared_count,
            "level_counts": level_counts,
            "all_nodes_reachable": True,
            "duplicate_node_records": 0,
            "duplicate_edges": 0,
        }

    def to_dict(self, root_id: str) -> dict:
        report = self.validate(root_id)
        return {
            "format": "NCIP",
            "schema_version": SCHEMA_VERSION,
            "root_id": root_id,
            "validation": report,
            "nodes": [
                {
                    "node_id": node.node_id,
                    "kind": node.kind,
                    "level": node.level,
                    # Keep canonical normalized payloads (including byte envelopes)
                    # in the archive; get_node() intentionally returns decoded values.
                    "payload": node.payload,
                    "children": [
                        {"role": role, "slot": slot, "child_id": child_id}
                        for role, slot, child_id in node.children
                    ],
                }
                for node in sorted(self._nodes.values(), key=lambda item: item.node_id)
            ],
            "edges": [
                {
                    "edge_id": edge.edge_id,
                    "parent_id": edge.parent_id,
                    "role": edge.role,
                    "slot": edge.slot,
                    "child_id": edge.child_id,
                }
                for edge in sorted(self._edges.values(), key=lambda item: item.edge_id)
            ],
        }

    def to_json_bytes(self, root_id: str) -> bytes:
        return _canonical_json(self.to_dict(root_id))

    @classmethod
    def from_json_bytes(cls, archive: bytes) -> "CanonicalIdPyramid":
        if not isinstance(archive, bytes):
            raise CanonicalPyramidError("archive must be bytes")
        try:
            manifest = json.loads(archive.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise CanonicalPyramidError("invalid pyramid JSON archive") from exc
        if not isinstance(manifest, dict) or manifest.get("format") != "NCIP":
            raise CanonicalPyramidError("unsupported pyramid archive format")
        if manifest.get("schema_version") != SCHEMA_VERSION:
            raise CanonicalPyramidError("unsupported pyramid schema version")
        nodes = manifest.get("nodes")
        if not isinstance(nodes, list):
            raise CanonicalPyramidError("archive node table is missing")
        if any(not isinstance(record, dict) or not isinstance(record.get("node_id"), str)
               for record in nodes):
            raise CanonicalPyramidError("archive contains an invalid node record")
        declared_ids = [record["node_id"] for record in nodes]
        if len(declared_ids) != len(set(declared_ids)):
            raise CanonicalPyramidError("archive contains duplicate global node IDs")
        graph = cls()
        pending = list(nodes)
        while pending:
            progress = False
            for record in pending[:]:
                if not isinstance(record, dict):
                    raise CanonicalPyramidError("invalid node record")
                children = record.get("children")
                if not isinstance(children, list):
                    raise CanonicalPyramidError("node child table is missing")
                if any(not isinstance(child, dict) or child.get("child_id") not in graph._nodes
                       for child in children):
                    continue
                # Archive payloads are stored in the canonical normalized form.
                # Decode byte/float envelopes before add_node normalizes them again.
                payload = _denormalize(record.get("payload"))
                node_id = graph.add_node(
                    record.get("kind"), payload,
                    [(child.get("role"), child.get("slot"), child.get("child_id"))
                     for child in children],
                )
                if node_id != record.get("node_id") or graph._nodes[node_id].level != record.get("level"):
                    raise CanonicalPyramidError("node ID or level does not match archive content")
                pending.remove(record)
                progress = True
            if not progress:
                raise CanonicalPyramidError("archive contains dangling, cyclic, or invalid references")

        root_id = manifest.get("root_id")
        report = graph.validate(root_id)
        if report != manifest.get("validation"):
            raise CanonicalPyramidError("archive validation summary does not match reconstructed graph")
        expected_edges = manifest.get("edges")
        actual_edges = [
            {
                "edge_id": edge.edge_id,
                "parent_id": edge.parent_id,
                "role": edge.role,
                "slot": edge.slot,
                "child_id": edge.child_id,
            }
            for edge in sorted(graph._edges.values(), key=lambda item: item.edge_id)
        ]
        if expected_edges != actual_edges:
            raise CanonicalPyramidError("archive edge table does not match canonical node references")
        return graph
