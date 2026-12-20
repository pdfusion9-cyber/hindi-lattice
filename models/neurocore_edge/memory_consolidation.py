"""Integrated NeuroCore memory coordinator.

Reuses the existing HybridWorkingMemory, KnowledgeGraphStore, LocalDocumentIndex
and prompt-intelligence stack. It creates no Experts, adapters, routers or
trainable neural layers.

Computational memory approximation:
- fast memory: bounded, expiring, surprise-ranked candidates;
- episodic memory: tenant-scoped, provenance-aware SQLite records;
- semantic/associative memory: injected existing KnowledgeGraphStore;
- consolidation: reviewed-only replay manifests; no automatic training;
- forgetting: explicit tenant-scoped deletion from this episodic store.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import json
import math
import re
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Mapping


EVENT_TYPES = {"interaction", "observation", "document", "task", "outcome", "reflection"}


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _sha(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _tokens(value: str) -> set[str]:
    return {
        token.casefold()
        for token in re.findall(r"[\w\u0900-\u097F]+", value, flags=re.UNICODE)
        if len(token) > 1
    }


def _bounded_unit(value: float, name: str) -> float:
    number = float(value)
    if not math.isfinite(number) or not 0.0 <= number <= 1.0:
        raise ValueError(f"{name} must be finite and between 0 and 1")
    return number


@dataclass(frozen=True)
class MemoryObservation:
    memory_id: str
    content_sha256: str
    novelty: float
    contradiction_signal: float
    surprise: float
    candidate_for_consolidation: bool
    reasons: tuple[str, ...]
    expires_at: float


class EpisodicMemoryStore:
    """Persistent episodes with provenance and tenant isolation."""

    def __init__(self, database: str | Path):
        self.database = str(Path(database).expanduser().resolve())
        Path(self.database).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.database, timeout=30, isolation_level=None)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("PRAGMA synchronous=FULL")
        return db

    def _initialize(self) -> None:
        with self._lock, self._connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS episodes (
                    episode_id TEXT PRIMARY KEY,
                    tenant_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    event_time REAL NOT NULL,
                    created_at REAL NOT NULL,
                    content TEXT NOT NULL,
                    content_sha256 TEXT NOT NULL,
                    source_id TEXT NOT NULL,
                    source_label TEXT NOT NULL,
                    source_sha256 TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    salience REAL NOT NULL,
                    surprise REAL NOT NULL,
                    review_status TEXT NOT NULL,
                    reviewer TEXT,
                    reviewed_at REAL,
                    review_note TEXT,
                    metadata_json TEXT NOT NULL,
                    expires_at REAL
                );
                CREATE INDEX IF NOT EXISTS idx_episodes_tenant_time
                    ON episodes(tenant_id, event_time DESC);
                CREATE INDEX IF NOT EXISTS idx_episodes_replay
                    ON episodes(tenant_id, review_status, salience DESC, surprise DESC);
                CREATE INDEX IF NOT EXISTS idx_episodes_source
                    ON episodes(tenant_id, source_id);
                CREATE UNIQUE INDEX IF NOT EXISTS idx_episodes_dedupe
                    ON episodes(tenant_id, event_type, content_sha256, source_id);
            """)

    @staticmethod
    def _validate_tenant(tenant_id: str) -> str:
        value = str(tenant_id).strip()
        if not value or len(value) > 128:
            raise ValueError("tenant_id must contain 1..128 characters")
        return value

    def record(
        self, *, tenant_id: str, content: str, source_id: str, source_label: str,
        event_type: str = "observation", source_sha256: str | None = None,
        event_time: float | None = None, confidence: float = 0.5,
        salience: float = 0.5, surprise: float = 0.0,
        metadata: Mapping[str, Any] | None = None, expires_at: float | None = None,
        persistence_consent: bool = False,
    ) -> dict[str, Any]:
        if persistence_consent is not True:
            raise PermissionError("persistent episodic storage requires explicit persistence_consent=True")
        tenant = self._validate_tenant(tenant_id)
        text = str(content).strip()
        source = str(source_id).strip()
        label = str(source_label).strip()
        if not text or len(text) > 200_000:
            raise ValueError("episode content must contain 1..200000 characters")
        if not source or len(source) > 512 or not label or len(label) > 512:
            raise ValueError("source_id and source_label are required and bounded")
        if event_type not in EVENT_TYPES:
            raise ValueError(f"unsupported event_type: {event_type}")
        confidence = _bounded_unit(confidence, "confidence")
        salience = _bounded_unit(salience, "salience")
        surprise = _bounded_unit(surprise, "surprise")
        now = time.time()
        timestamp = now if event_time is None else float(event_time)
        if not math.isfinite(timestamp) or timestamp <= 0:
            raise ValueError("event_time must be a positive finite timestamp")
        content_sha = _sha(text)
        source_sha = source_sha256 or content_sha
        if not re.fullmatch(r"[0-9a-f]{64}", str(source_sha)):
            raise ValueError("source_sha256 must be a lowercase SHA-256 digest")
        if expires_at is not None and (not math.isfinite(float(expires_at)) or float(expires_at) <= now):
            raise ValueError("expires_at must be in the future")
        episode_id = _sha(f"{tenant}:{event_type}:{source}:{content_sha}")[:32]
        values = (
            episode_id, tenant, event_type, timestamp, now, text, content_sha, source, label,
            str(source_sha), confidence, salience, surprise, "pending", None, None, None,
            _canonical_json(dict(metadata or {})), float(expires_at) if expires_at is not None else None,
        )
        with self._lock, self._connect() as db:
            cursor = db.execute(
                """INSERT OR IGNORE INTO episodes
                   (episode_id,tenant_id,event_type,event_time,created_at,content,content_sha256,
                    source_id,source_label,source_sha256,confidence,salience,surprise,review_status,
                    reviewer,reviewed_at,review_note,metadata_json,expires_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                values,
            )
            created = cursor.rowcount == 1
            row = db.execute(
                "SELECT * FROM episodes WHERE tenant_id=? AND episode_id=?",
                (tenant, episode_id),
            ).fetchone()
            if row is None:
                raise RuntimeError("episode insert could not be read back")
        return {"created": created, "episode": self._public_row(row, include_content=False)}

    @staticmethod
    def _public_row(row: sqlite3.Row, *, include_content: bool) -> dict[str, Any]:
        value = {
            key: row[key] for key in (
                "episode_id", "tenant_id", "event_type", "event_time", "created_at",
                "content_sha256", "source_id", "source_label", "source_sha256",
                "confidence", "salience", "surprise", "review_status", "reviewer",
                "reviewed_at", "review_note", "expires_at",
            )
        }
        value["metadata"] = json.loads(row["metadata_json"])
        if include_content:
            value["content"] = row["content"]
        return value

    def search(self, query: str, *, tenant_id: str, limit: int = 8,
               include_content: bool = True) -> list[dict[str, Any]]:
        tenant = self._validate_tenant(tenant_id)
        if not isinstance(query, str) or not query.strip() or not 1 <= limit <= 100:
            return []
        query_terms = _tokens(query)
        if not query_terms:
            return []
        with self._lock, self._connect() as db:
            rows = db.execute(
                """SELECT * FROM episodes
                   WHERE tenant_id=? AND review_status!='rejected'
                     AND (expires_at IS NULL OR expires_at>?)
                   ORDER BY event_time DESC LIMIT 5000""",
                (tenant, time.time()),
            ).fetchall()
        now = time.time()
        scored = []
        for row in rows:
            record_terms = _tokens(row["content"])
            overlap_terms = query_terms & record_terms
            overlap = len(overlap_terms)
            if not overlap:
                continue
            coverage = overlap / max(len(query_terms), 1)
            jaccard = overlap / max(len(query_terms | record_terms), 1)
            confidence = float(row["confidence"])
            verified = 1.0 if row["review_status"] == "verified" else 0.0
            age_days = max(0.0, now - float(row["event_time"])) / 86400.0
            recency = math.exp(-age_days / 180.0)
            relevance = (
                0.76 * coverage
                + 0.16 * jaccard
                + 0.05 * confidence
                + 0.02 * verified
                + 0.01 * recency
            )
            scored.append((relevance, coverage, float(row["event_time"]), row))
        scored.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
        output = []
        for relevance, coverage, _when, row in scored[:limit]:
            item = self._public_row(row, include_content=include_content)
            item["lexical_match_score"] = round(coverage, 4)
            item["relevance_score"] = round(relevance, 4)
            output.append(item)
        return output

    def get_episode(self, episode_id: str, *, tenant_id: str) -> dict[str, Any] | None:
        tenant = self._validate_tenant(tenant_id)
        with self._lock, self._connect() as db:
            row = db.execute(
                "SELECT * FROM episodes WHERE tenant_id=? AND episode_id=?",
                (tenant, str(episode_id)),
            ).fetchone()
        return self._public_row(row, include_content=False) if row else None

    def review(self, episode_id: str, *, tenant_id: str, status: str,
               reviewer: str, note: str) -> dict[str, Any]:
        tenant = self._validate_tenant(tenant_id)
        if status not in {"verified", "rejected"}:
            raise ValueError("review status must be verified or rejected")
        reviewer_value, note_value = str(reviewer).strip(), str(note).strip()
        if not reviewer_value or not note_value:
            raise ValueError("reviewer and review note are required")
        now = time.time()
        with self._lock, self._connect() as db:
            cursor = db.execute(
                """UPDATE episodes SET review_status=?,reviewer=?,reviewed_at=?,review_note=?
                   WHERE tenant_id=? AND episode_id=?""",
                (status, reviewer_value, now, note_value[:2000], tenant, str(episode_id)),
            )
            if cursor.rowcount != 1:
                raise KeyError("episode not found in this tenant")
            row = db.execute(
                "SELECT * FROM episodes WHERE tenant_id=? AND episode_id=?",
                (tenant, str(episode_id)),
            ).fetchone()
        return self._public_row(row, include_content=False)

    def verified_for_replay(self, *, tenant_id: str, limit: int = 256) -> list[dict[str, Any]]:
        tenant = self._validate_tenant(tenant_id)
        if not 1 <= limit <= 5000:
            raise ValueError("replay limit must be between 1 and 5000")
        with self._lock, self._connect() as db:
            rows = db.execute(
                """SELECT * FROM episodes
                   WHERE tenant_id=? AND review_status='verified'
                     AND (expires_at IS NULL OR expires_at>?)
                   ORDER BY (0.4*surprise + 0.35*salience + 0.25*confidence) DESC,
                            event_time DESC LIMIT ?""",
                (tenant, time.time(), limit),
            ).fetchall()
        return [self._public_row(row, include_content=True) for row in rows]

    def forget_episode(self, episode_id: str, *, tenant_id: str) -> bool:
        tenant = self._validate_tenant(tenant_id)
        with self._lock, self._connect() as db:
            cursor = db.execute(
                "DELETE FROM episodes WHERE tenant_id=? AND episode_id=?",
                (tenant, str(episode_id)),
            )
        return cursor.rowcount == 1

    def forget_source(self, source_id: str, *, tenant_id: str) -> int:
        tenant = self._validate_tenant(tenant_id)
        source = str(source_id).strip()
        if not source:
            raise ValueError("source_id cannot be empty")
        with self._lock, self._connect() as db:
            cursor = db.execute(
                "DELETE FROM episodes WHERE tenant_id=? AND source_id=?",
                (tenant, source),
            )
        return int(cursor.rowcount)

    def prune_expired(self, *, now: float | None = None) -> int:
        cutoff = time.time() if now is None else float(now)
        if not math.isfinite(cutoff):
            raise ValueError("now must be finite")
        with self._lock, self._connect() as db:
            cursor = db.execute(
                "DELETE FROM episodes WHERE expires_at IS NOT NULL AND expires_at<=?",
                (cutoff,),
            )
        return int(cursor.rowcount)


class FastMemoryBuffer:
    """Small in-process memory; surprising items remain candidates, never facts."""

    def __init__(self, graph: Any, *, max_entries: int = 256,
                 ttl_seconds: int = 1800, consolidation_threshold: float = 0.78):
        if max_entries < 1 or ttl_seconds < 1:
            raise ValueError("fast memory bounds must be positive")
        self.graph = graph
        self.max_entries = int(max_entries)
        self.ttl_seconds = int(ttl_seconds)
        self.consolidation_threshold = _bounded_unit(consolidation_threshold, "consolidation_threshold")
        self._items: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._lock = threading.RLock()

    def observe(self, content: str, *, tenant_id: str, confidence: float = 0.5,
                salience: float = 0.5, metadata: Mapping[str, Any] | None = None) -> MemoryObservation:
        text, tenant = str(content).strip(), str(tenant_id).strip()
        if not text or not tenant:
            raise ValueError("content and tenant_id are required")
        confidence = _bounded_unit(confidence, "confidence")
        salience = _bounded_unit(salience, "salience")
        digest = _sha(text)
        try:
            retrieval = self.graph.retrieve_related(
                text, max_hops=1, max_nodes=8, max_edges=12, min_confidence=0.35
            )
        except Exception:
            retrieval = {}
        matches = retrieval.get("matched_nodes", [])
        best_match = max((float(item.get("match_score", 0.0)) for item in matches), default=0.0)
        novelty = _bounded_unit(1.0 - min(1.0, best_match), "novelty")
        contradictions = retrieval.get("contradictions", [])
        contradiction_signal = _bounded_unit(min(len(contradictions) / 2.0, 1.0), "contradiction_signal")
        surprise = _bounded_unit(0.70 * novelty + 0.30 * contradiction_signal, "surprise")
        reasons = []
        if novelty >= 0.65:
            reasons.append("novel_or_weakly_linked_to_existing_graph")
        if contradiction_signal > 0:
            reasons.append("possible_conflict_requires_review")
        candidate = surprise >= self.consolidation_threshold and confidence >= 0.5 and salience >= 0.5
        if candidate:
            reasons.append("high_surprise_candidate_not_a_verified_fact")
        memory_id = _sha(f"{tenant}:{digest}")[:32]
        now = time.time()
        item = {
            "memory_id": memory_id, "tenant_id": tenant, "content": text,
            "content_sha256": digest, "confidence": confidence, "salience": salience,
            "novelty": novelty, "contradiction_signal": contradiction_signal,
            "surprise": surprise, "candidate_for_consolidation": candidate,
            "reasons": tuple(reasons), "metadata": dict(metadata or {}),
            "created_at": now, "expires_at": now + self.ttl_seconds,
            "status": "FAST_CANDIDATE_NOT_SEMANTICALLY_PROMOTED",
        }
        with self._lock:
            self._purge_expired(now)
            self._items.pop(memory_id, None)
            self._items[memory_id] = item
            while len(self._items) > self.max_entries:
                self._items.popitem(last=False)
        return MemoryObservation(
            memory_id, digest, novelty, contradiction_signal, surprise, candidate,
            tuple(reasons), now + self.ttl_seconds,
        )

    def _purge_expired(self, now: float) -> None:
        for key in [key for key, item in self._items.items() if item["expires_at"] <= now]:
            self._items.pop(key, None)

    def search(self, query: str, *, tenant_id: str, limit: int = 8) -> list[dict[str, Any]]:
        tenant, terms = str(tenant_id).strip(), _tokens(query)
        if not tenant or not terms or not 1 <= limit <= 100:
            return []
        now = time.time()
        with self._lock:
            self._purge_expired(now)
            matches = []
            for item in self._items.values():
                if item["tenant_id"] != tenant:
                    continue
                record_terms = _tokens(item["content"])
                overlap = len(terms & record_terms)
                if not overlap:
                    continue
                coverage = overlap / max(len(terms), 1)
                jaccard = overlap / max(len(terms | record_terms), 1)
                relevance = (
                    0.78 * coverage
                    + 0.14 * jaccard
                    + 0.04 * float(item["confidence"])
                    + 0.02 * float(item["salience"])
                    + 0.02 * float(item["surprise"])
                )
                matches.append((relevance, coverage, item))
            matches.sort(key=lambda pair: (pair[0], pair[1], pair[2]["surprise"]), reverse=True)
            return [
                {**item, "lexical_match_score": round(coverage, 4),
                 "relevance_score": round(relevance, 4)}
                for relevance, coverage, item in matches[:limit]
            ]

    def forget(self, memory_id: str, *, tenant_id: str) -> bool:
        tenant = str(tenant_id).strip()
        with self._lock:
            item = self._items.get(str(memory_id))
            if item is None or item["tenant_id"] != tenant:
                return False
            del self._items[str(memory_id)]
            return True

    def stats(self) -> dict[str, int]:
        with self._lock:
            self._purge_expired(time.time())
            return {"entries": len(self._items), "max_entries": self.max_entries}


class ReplayConsolidator:
    """Create reviewed-only replay manifests; never train model weights."""

    def __init__(self, episodes: EpisodicMemoryStore):
        self.episodes = episodes

    def prepare_manifest(self, *, tenant_id: str, output_path: str | Path | None = None,
                         limit: int = 256) -> dict[str, Any]:
        rows = self.episodes.verified_for_replay(tenant_id=tenant_id, limit=limit)
        records = [{
            "episode_id": row["episode_id"],
            "content_sha256": row["content_sha256"],
            "source_id": row["source_id"],
            "source_sha256": row["source_sha256"],
            "event_type": row["event_type"],
            "event_time": row["event_time"],
            "confidence": row["confidence"],
            "salience": row["salience"],
            "surprise": row["surprise"],
            "reviewer": row["reviewer"],
            "reviewed_at": row["reviewed_at"],
            "priority": round(0.40 * row["surprise"] + 0.35 * row["salience"] + 0.25 * row["confidence"], 6),
        } for row in rows]
        manifest = {
            "schema_version": 1,
            "status": "REVIEWED_REPLAY_MANIFEST_READY_TRAINING_NOT_AUTHORIZED",
            "tenant_id": str(tenant_id),
            "record_count": len(records),
            "records": records,
            "raw_episode_text_in_manifest": False,
            "automatic_semantic_promotion": False,
            "training_performed": False,
            "training_authorized": False,
            "base_weights_modified": False,
            "additional_dataset_and_tokenizer_approval_required": True,
            "selection_policy": "verified-only; salience/surprise/confidence weighted priority",
        }
        if output_path is not None:
            path = Path(output_path).expanduser().resolve()
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_name(path.name + ".tmp")
            temporary.write_text(_canonical_json(manifest) + "\n", encoding="utf-8")
            temporary.replace(path)
            manifest["manifest_path"] = str(path)
            manifest["manifest_sha256"] = _sha(_canonical_json({
                key: value for key, value in manifest.items()
                if key not in {"manifest_path", "manifest_sha256"}
            }))
        return manifest


class NeuroCoreMemorySystem:
    """Coordinate memory for one tenant; give it tenant-private graph/index instances.

    A system instance is deliberately single-tenant because the existing graph and
    LocalDocumentIndex APIs are not tenant-aware. Create one private instance and
    private database/index path per tenant; do not share the injected graph/index.
    """

    def __init__(self, root: str | Path, *, tenant_id: str, graph: Any,
                 document_index: Any | None = None, fast_max_entries: int = 256,
                 fast_ttl_seconds: int = 1800):
        self.tenant_id = EpisodicMemoryStore._validate_tenant(tenant_id)
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.graph = graph
        self.document_index = document_index
        self.episodes = EpisodicMemoryStore(self.root / "episodic_memory.sqlite3")
        self.fast = FastMemoryBuffer(
            graph, max_entries=fast_max_entries, ttl_seconds=fast_ttl_seconds
        )
        self.consolidator = ReplayConsolidator(self.episodes)

    def _assert_tenant(self, tenant_id: str) -> str:
        tenant = EpisodicMemoryStore._validate_tenant(tenant_id)
        if tenant != self.tenant_id:
            raise PermissionError("NeuroCoreMemorySystem is bound to a different tenant")
        return tenant

    def observe(self, content: str, *, tenant_id: str, source_id: str, source_label: str,
                event_type: str = "observation", source_sha256: str | None = None,
                confidence: float = 0.5, salience: float = 0.5,
                persistence_consent: bool = False,
                metadata: Mapping[str, Any] | None = None) -> dict[str, Any]:
        tenant = self._assert_tenant(tenant_id)
        fast_metadata = {
            **dict(metadata or {}),
            "source_id": str(source_id),
            "source_label": str(source_label),
        }
        fast_signal = self.fast.observe(
            content, tenant_id=tenant, confidence=confidence,
            salience=salience, metadata=fast_metadata,
        )
        persisted = None
        if persistence_consent:
            persisted = self.episodes.record(
                tenant_id=tenant, content=content, source_id=source_id,
                source_label=source_label, event_type=event_type,
                source_sha256=source_sha256, confidence=confidence,
                salience=salience, surprise=fast_signal.surprise,
                metadata={
                    **dict(metadata or {}),
                    "fast_memory_id": fast_signal.memory_id,
                    "novelty": fast_signal.novelty,
                    "contradiction_signal": fast_signal.contradiction_signal,
                },
                persistence_consent=True,
            )
        return {
            "status": "OBSERVED_IN_FAST_MEMORY",
            "fast_memory": {
                "memory_id": fast_signal.memory_id,
                "content_sha256": fast_signal.content_sha256,
                "novelty": fast_signal.novelty,
                "contradiction_signal": fast_signal.contradiction_signal,
                "surprise": fast_signal.surprise,
                "candidate_for_consolidation": fast_signal.candidate_for_consolidation,
                "reasons": list(fast_signal.reasons),
                "expires_at": fast_signal.expires_at,
                "semantic_fact_created": False,
                "model_weights_updated": False,
            },
            "episodic_persistence": persisted,
        }

    def recall(self, query: str, *, tenant_id: str, limit: int = 5) -> dict[str, Any]:
        tenant = self._assert_tenant(tenant_id)
        if not 1 <= limit <= 50:
            raise ValueError("limit must be between 1 and 50")
        # Keep retrieval bounded: the generator benefits more from a few strong
        # records than from a large, noisy graph dump.
        fast_limit = min(limit, 3)
        episode_limit = min(limit, 4)
        document_limit = min(limit, 3)
        graph_node_limit = min(8, max(4, limit + 3))
        graph_edge_limit = min(12, max(4, limit * 2))
        graph_result = self.graph.retrieve_related(
            query,
            max_hops=1,
            max_nodes=graph_node_limit,
            max_edges=graph_edge_limit,
            min_confidence=0.45,
        )
        documents = []
        if self.document_index is not None:
            # This injected index must be private to this system's tenant. The
            # existing LocalDocumentIndex schema has no tenant_id column.
            documents = self.document_index.search(query, top_k=document_limit)
            documents = sorted(
                documents,
                key=lambda item: float(item.get("relevance_score", item.get("lexical_match_score", 0.0))),
                reverse=True,
            )[:document_limit]
        episodes = [
            item for item in self.episodes.search(query, tenant_id=tenant, limit=episode_limit)
            if float(item.get("relevance_score", 0.0)) >= 0.10
        ]
        return {
            "status": "MEMORY_RECALL_COMPLETED",
            "tenant_id": tenant,
            "query": query,
            "fast_memory": self.fast.search(query, tenant_id=tenant, limit=fast_limit),
            "episodic_memory": episodes,
            "semantic_associative_memory": graph_result,
            "document_memory": documents,
            "retrieval_budget": {
                "fast_limit": fast_limit,
                "episodic_limit": episode_limit,
                "document_limit": document_limit,
                "graph_max_hops": 1,
                "graph_max_nodes": graph_node_limit,
                "graph_max_edges": graph_edge_limit,
                "graph_min_confidence": 0.45,
                "minimum_episode_relevance": 0.10,
            },
            "evidence_is_not_ground_truth": True,
        }

    def forget_episode(self, episode_id: str, *, tenant_id: str) -> dict[str, Any]:
        tenant = self._assert_tenant(tenant_id)
        previous = self.episodes.get_episode(episode_id, tenant_id=tenant)
        fast_id = (previous or {}).get("metadata", {}).get("fast_memory_id")
        fast_removed = self.fast.forget(fast_id, tenant_id=tenant) if fast_id else False
        episode_removed = self.episodes.forget_episode(episode_id, tenant_id=tenant)
        return {
            "episode_removed": episode_removed,
            "fast_item_removed": fast_removed,
            "tenant_scoped": True,
            "document_index_or_graph_evidence_removed": False,
            "note": "Only matching fast/episodic records are deleted. Source documents and graph evidence need a separate explicit source-deletion operation.",
        }

    def forget_source_episodes(self, source_id: str, *, tenant_id: str) -> dict[str, Any]:
        tenant = self._assert_tenant(tenant_id)
        count = self.episodes.forget_source(source_id, tenant_id=tenant)
        with self.fast._lock:
            fast_ids = [
                key for key, item in self.fast._items.items()
                if item["tenant_id"] == tenant
                and item.get("metadata", {}).get("source_id") == source_id
            ]
            for key in fast_ids:
                self.fast._items.pop(key, None)
        return {
            "episodes_removed": count,
            "fast_items_removed": len(fast_ids),
            "tenant_scoped": True,
            "document_index_or_graph_evidence_removed": False,
        }

    def prepare_replay_manifest(self, *, tenant_id: str,
                                output_path: str | Path | None = None,
                                limit: int = 256) -> dict[str, Any]:
        tenant = self._assert_tenant(tenant_id)
        return self.consolidator.prepare_manifest(
            tenant_id=tenant, output_path=output_path, limit=limit
        )
