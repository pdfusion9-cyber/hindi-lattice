"""NeuroCore Relational Intelligence: provenance-aware knowledge graph and links.

This is an explainable symbolic memory layer, not a claim of human consciousness
or a replacement for a trained semantic encoder. It stores typed relations with
evidence, exposes contradictions, and proposes (never asserts) lexical links.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import re
import sqlite3
import threading
import time
import unicodedata
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


RELATION_TYPES = {
    "supports", "contradicts", "causes", "enables", "inhibits", "part_of",
    "similar_to", "differs_from", "analogous_to", "prerequisite_of",
    "temporal_before", "temporal_after", "depends_on", "example_of",
    "contains", "derived_from", "answers", "asks_about", "expresses_emotion",
    "has_goal", "requires", "co_occurs_with", "confounds",
}
NODE_TYPES = {"concept", "claim", "document", "sentence", "task", "emotion", "event", "person", "process", "object"}
EXTRACTION_METHODS = {"user_asserted", "source_document", "dataset_label", "rule_extracted", "human_reviewed", "model_proposed"}


def normalize_text(text: str) -> str:
    value = unicodedata.normalize("NFKC", str(text)).casefold()
    return " ".join(value.split())


def _sha(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _terms(value: str) -> set[str]:
    # Include the Devanagari block explicitly: Python's default \w class
    # drops combining vowel signs (matras), fragmenting Hindi words.
    return {
        token for token in re.findall(r"[\w\u0900-\u097F]+", normalize_text(value), flags=re.UNICODE)
        if len(token) > 1
    }


@dataclass(frozen=True)
class KnowledgeNode:
    node_id: str
    label: str
    node_type: str
    aliases: tuple[str, ...]
    properties: Mapping[str, Any]
    confidence: float
    created_at: float
    updated_at: float


@dataclass(frozen=True)
class KnowledgeEdge:
    edge_id: str
    source_id: str
    target_id: str
    relation_type: str
    confidence: float
    evidence_id: str
    extraction_method: str
    created_at: float
    metadata: Mapping[str, Any]


class KnowledgeGraphStore:
    """SQLite graph with transactional updates and evidence for every asserted edge."""

    def __init__(self, database: str | Path):
        self.database = str(Path(database).expanduser().resolve())
        Path(self.database).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database, timeout=30, isolation_level=None)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys=ON")
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA synchronous=FULL")
        return connection

    def _initialize(self) -> None:
        with self._lock, self._connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS nodes (
                    node_id TEXT PRIMARY KEY,
                    label TEXT NOT NULL,
                    normalized_label TEXT NOT NULL,
                    node_type TEXT NOT NULL,
                    aliases_json TEXT NOT NULL,
                    properties_json TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_nodes_normalized ON nodes(normalized_label);
                CREATE INDEX IF NOT EXISTS idx_nodes_type ON nodes(node_type);
                CREATE TABLE IF NOT EXISTS evidence (
                    evidence_id TEXT PRIMARY KEY,
                    source_id TEXT NOT NULL,
                    source_label TEXT NOT NULL,
                    source_sha256 TEXT,
                    excerpt TEXT NOT NULL,
                    extraction_method TEXT NOT NULL,
                    verified INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL,
                    metadata_json TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_evidence_source ON evidence(source_id);
                CREATE TABLE IF NOT EXISTS edges (
                    edge_id TEXT PRIMARY KEY,
                    source_id TEXT NOT NULL REFERENCES nodes(node_id),
                    target_id TEXT NOT NULL REFERENCES nodes(node_id),
                    relation_type TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    evidence_id TEXT NOT NULL REFERENCES evidence(evidence_id),
                    created_at REAL NOT NULL,
                    metadata_json TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_edges_source ON edges(source_id, relation_type);
                CREATE INDEX IF NOT EXISTS idx_edges_target ON edges(target_id, relation_type);
                CREATE INDEX IF NOT EXISTS idx_edges_relation ON edges(relation_type);
            """)

    @staticmethod
    def make_node_id(label: str, node_type: str = "concept") -> str:
        normalized = normalize_text(label)
        if not normalized:
            raise ValueError("node label cannot be empty")
        if node_type not in NODE_TYPES:
            raise ValueError(f"unsupported node_type: {node_type}")
        return _sha(f"{node_type}:{normalized}")[:32]

    def add_node(
        self,
        label: str,
        *,
        node_type: str = "concept",
        aliases: Sequence[str] = (),
        properties: Mapping[str, Any] | None = None,
        confidence: float = 0.75,
    ) -> KnowledgeNode:
        if node_type not in NODE_TYPES:
            raise ValueError(f"unsupported node_type: {node_type}")
        if not 0 <= float(confidence) <= 1:
            raise ValueError("confidence must be between 0 and 1")
        normalized = normalize_text(label)
        if not normalized:
            raise ValueError("node label cannot be empty")
        node_id = self.make_node_id(label, node_type)
        now = time.time()
        with self._lock, self._connect() as db:
            row = db.execute("SELECT * FROM nodes WHERE node_id=?", (node_id,)).fetchone()
            if row:
                old_aliases = set(json.loads(row["aliases_json"]))
                old_aliases.update(str(x).strip() for x in aliases if str(x).strip())
                old_props = json.loads(row["properties_json"])
                old_props.update(dict(properties or {}))
                db.execute(
                    "UPDATE nodes SET aliases_json=?,properties_json=?,confidence=?,updated_at=? WHERE node_id=?",
                    (_json(sorted(old_aliases)), _json(old_props), max(float(row["confidence"]), float(confidence)), now, node_id),
                )
            else:
                db.execute(
                    "INSERT INTO nodes VALUES (?,?,?,?,?,?,?,?,?)",
                    (node_id, label.strip(), normalized, node_type, _json(sorted(set(aliases))),
                     _json(dict(properties or {})), float(confidence), now, now),
                )
            row = db.execute("SELECT * FROM nodes WHERE node_id=?", (node_id,)).fetchone()
            return self._node_from_row(row)

    @staticmethod
    def _node_from_row(row: sqlite3.Row) -> KnowledgeNode:
        return KnowledgeNode(
            node_id=row["node_id"], label=row["label"], node_type=row["node_type"],
            aliases=tuple(json.loads(row["aliases_json"])),
            properties=json.loads(row["properties_json"]),
            confidence=float(row["confidence"]),
            created_at=float(row["created_at"]), updated_at=float(row["updated_at"]),
        )

    @staticmethod
    def _edge_from_row(row: sqlite3.Row) -> KnowledgeEdge:
        return KnowledgeEdge(
            edge_id=row["edge_id"], source_id=row["source_id"], target_id=row["target_id"],
            relation_type=row["relation_type"], confidence=float(row["confidence"]),
            evidence_id=row["evidence_id"], extraction_method=row["extraction_method"],
            created_at=float(row["created_at"]), metadata=json.loads(row["metadata_json"]),
        )

    def add_relation(
        self,
        source: str | KnowledgeNode,
        relation_type: str,
        target: str | KnowledgeNode,
        *,
        evidence_text: str,
        source_id: str,
        source_label: str,
        source_sha256: str | None = None,
        extraction_method: str = "rule_extracted",
        confidence: float = 0.65,
        source_node_type: str = "concept",
        target_node_type: str = "concept",
        verified: bool = False,
        metadata: Mapping[str, Any] | None = None,
    ) -> KnowledgeEdge:
        if relation_type not in RELATION_TYPES:
            raise ValueError(f"unsupported relation type: {relation_type}")
        if extraction_method not in EXTRACTION_METHODS:
            raise ValueError(f"unsupported extraction method: {extraction_method}")
        if not evidence_text.strip() or not source_id.strip() or not source_label.strip():
            raise ValueError("every relation requires evidence and source provenance")
        if not 0 <= float(confidence) <= 1:
            raise ValueError("confidence must be between 0 and 1")
        src_node = source if isinstance(source, KnowledgeNode) else self.add_node(source, node_type=source_node_type)
        dst_node = target if isinstance(target, KnowledgeNode) else self.add_node(target, node_type=target_node_type)
        now = time.time()
        excerpt_sha = _sha(evidence_text)
        evidence_id = _sha(f"{source_id}:{source_sha256 or ''}:{excerpt_sha}:{extraction_method}")[:32]
        edge_id = _sha(f"{src_node.node_id}:{relation_type}:{dst_node.node_id}:{evidence_id}")[:32]
        with self._lock, self._connect() as db:
            db.execute(
                """INSERT OR IGNORE INTO evidence
                   (evidence_id,source_id,source_label,source_sha256,excerpt,extraction_method,verified,created_at,metadata_json)
                   VALUES (?,?,?,?,?,?,?,?,?)""",
                (evidence_id, source_id, source_label, source_sha256, evidence_text[:4000],
                 extraction_method, int(bool(verified)), now, _json(dict(metadata or {}))),
            )
            db.execute(
                """INSERT OR IGNORE INTO edges
                   (edge_id,source_id,target_id,relation_type,confidence,evidence_id,created_at,metadata_json)
                   VALUES (?,?,?,?,?,?,?,?)""",
                (edge_id, src_node.node_id, dst_node.node_id, relation_type, float(confidence),
                 evidence_id, now, _json(dict(metadata or {}))),
            )
            row = db.execute(
                """SELECT edges.*, evidence.extraction_method FROM edges
                   JOIN evidence ON evidence.evidence_id=edges.evidence_id WHERE edges.edge_id=?""",
                (edge_id,),
            ).fetchone()
            return self._edge_from_row(row)

    def get_node(self, node_id: str) -> KnowledgeNode | None:
        with self._lock, self._connect() as db:
            row = db.execute("SELECT * FROM nodes WHERE node_id=?", (node_id,)).fetchone()
            return self._node_from_row(row) if row else None

    def find_nodes(self, query: str, *, limit: int = 12) -> list[dict[str, Any]]:
        if not query.strip() or limit < 1:
            return []
        query_terms = _terms(query)
        if not query_terms:
            return []
        with self._lock, self._connect() as db:
            rows = db.execute("SELECT * FROM nodes ORDER BY updated_at DESC LIMIT 5000").fetchall()
        scored = []
        for row in rows:
            node = self._node_from_row(row)
            all_terms = _terms(node.label + " " + " ".join(node.aliases))
            if node.node_id == self.make_node_id(query, node.node_type):
                score = 2.0
            else:
                overlap = len(query_terms & all_terms)
                score = overlap / max(len(query_terms), 1)
                if normalize_text(query) in normalize_text(node.label):
                    score += 0.75
            if score > 0:
                scored.append((score, node.updated_at, node))
        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [
            {"node_id": n.node_id, "label": n.label, "node_type": n.node_type,
             "confidence": n.confidence, "match_score": round(score, 4),
             "aliases": list(n.aliases), "properties": dict(n.properties)}
            for score, _updated, n in scored[:limit]
        ]

    def get_relations(
        self,
        node_ids: Sequence[str],
        *,
        limit: int = 40,
        include_evidence: bool = True,
    ) -> list[dict[str, Any]]:
        unique_ids = list(dict.fromkeys(node_ids))
        if not unique_ids:
            return []
        placeholders = ",".join("?" for _ in unique_ids)
        sql = f"""SELECT e.*, ev.source_id AS evidence_source_id, ev.source_label,
                         ev.source_sha256, ev.excerpt, ev.extraction_method,
                         ev.verified, ev.metadata_json AS evidence_metadata
                  FROM edges e JOIN evidence ev ON ev.evidence_id=e.evidence_id
                  WHERE e.source_id IN ({placeholders}) OR e.target_id IN ({placeholders})
                  ORDER BY e.confidence DESC, e.created_at DESC LIMIT ?"""
        with self._lock, self._connect() as db:
            rows = db.execute(sql, (*unique_ids, *unique_ids, int(limit))).fetchall()
            nodes = {
                row["node_id"]: self._node_from_row(row)
                for row in db.execute(f"SELECT * FROM nodes WHERE node_id IN ({placeholders})", unique_ids).fetchall()
            }
        results = []
        for row in rows:
            src = nodes.get(row["source_id"]) or self.get_node(row["source_id"])
            dst = nodes.get(row["target_id"]) or self.get_node(row["target_id"])
            item = {
                "edge_id": row["edge_id"],
                "source": {"id": src.node_id, "label": src.label} if src else {"id": row["source_id"]},
                "relation": row["relation_type"],
                "target": {"id": dst.node_id, "label": dst.label} if dst else {"id": row["target_id"]},
                "confidence": float(row["confidence"]),
                "extraction_method": row["extraction_method"],
                "verified": bool(row["verified"]),
                "created_at": float(row["created_at"]),
                "metadata": json.loads(row["metadata_json"]),
            }
            if include_evidence:
                item["evidence"] = {
                    "source_id": row["evidence_source_id"],
                    "source_label": row["source_label"],
                    "source_sha256": row["source_sha256"],
                    "excerpt": row["excerpt"],
                }
            results.append(item)
        return results

    def retrieve_related(
        self,
        query: str,
        *,
        max_hops: int = 2,
        max_nodes: int = 16,
        max_edges: int = 32,
        min_confidence: float = 0.35,
    ) -> dict[str, Any]:
        if not 0 <= max_hops <= 3 or max_nodes < 1 or max_edges < 1:
            raise ValueError("invalid graph retrieval bounds")
        matches = self.find_nodes(query, limit=max_nodes)
        frontier = [item["node_id"] for item in matches]
        seen = set(frontier)
        relations = []
        for _depth in range(max_hops + 1):
            if not frontier or len(relations) >= max_edges:
                break
            edges = self.get_relations(frontier, limit=max_edges - len(relations))
            next_frontier = []
            for edge in edges:
                if edge["confidence"] < min_confidence:
                    continue
                if edge["edge_id"] not in {item["edge_id"] for item in relations}:
                    edge["hop"] = _depth + 1
                    relations.append(edge)
                for endpoint in (edge["source"]["id"], edge["target"]["id"]):
                    if endpoint not in seen and len(seen) < max_nodes:
                        seen.add(endpoint)
                        next_frontier.append(endpoint)
            frontier = next_frontier
        relation_groups = {
            "logical": [r for r in relations if r["relation"] in {"supports", "contradicts", "causes", "enables", "inhibits", "depends_on", "prerequisite_of", "requires"}],
            "similarity_and_difference": [r for r in relations if r["relation"] in {"similar_to", "differs_from", "analogous_to", "part_of", "example_of"}],
            "temporal": [r for r in relations if r["relation"] in {"temporal_before", "temporal_after"}],
            "affective": [r for r in relations if r["relation"] in {"expresses_emotion", "has_goal"}],
            "other": [r for r in relations if r["relation"] not in {
                "supports", "contradicts", "causes", "enables", "inhibits", "depends_on",
                "prerequisite_of", "requires", "similar_to", "differs_from", "analogous_to",
                "part_of", "example_of", "temporal_before", "temporal_after",
                "expresses_emotion", "has_goal",
            }],
        }
        contradictions = [r for r in relation_groups["logical"] if r["relation"] == "contradicts"]
        return {
            "matched_nodes": matches,
            "relations": relations[:max_edges],
            "relation_groups": relation_groups,
            "contradictions": contradictions,
            "retrieval_status": "GRAPH_CONTEXT_FOUND" if matches or relations else "NO_GRAPH_MATCH",
            "method": "bounded_provenance_aware_symbolic_graph_retrieval",
            "not_a_semantic_truth_proof": True,
        }

    def ingest_document(
        self,
        text: str,
        *,
        source_id: str,
        source_label: str,
        source_sha256: str | None = None,
        max_sentences: int = 5000,
    ) -> dict[str, Any]:
        if not text.strip():
            raise ValueError("document text cannot be empty")
        document = self.add_node(
            source_label, node_type="document",
            properties={"source_id": source_id, "source_sha256": source_sha256},
            confidence=1.0,
        )
        sentences = [
            part.strip() for part in re.split(r"(?<=[.!?।])\s+|\n+", text)
            if part.strip()
        ][:max_sentences]
        edge_count = 0
        for index, sentence in enumerate(sentences):
            sentence_node = self.add_node(
                sentence[:220], node_type="sentence",
                properties={"sentence_index": index, "source_id": source_id},
                confidence=0.9,
            )
            self.add_relation(
                document, "contains", sentence_node,
                evidence_text=sentence, source_id=source_id, source_label=source_label,
                source_sha256=source_sha256, extraction_method="source_document", confidence=1.0,
                metadata={"sentence_index": index},
            )
            edge_count += 1
            for relation in extract_explicit_relations(sentence):
                edge = self.add_relation(
                    relation["source"], relation["relation"], relation["target"],
                    evidence_text=sentence, source_id=source_id, source_label=source_label,
                    source_sha256=source_sha256, extraction_method="rule_extracted",
                    confidence=relation["confidence"],
                    metadata={"sentence_index": index, "rule_id": relation["rule_id"]},
                )
                edge_count += 1
        return {
            "document_node_id": document.node_id,
            "sentences_indexed": len(sentences),
            "edges_created_or_reused": edge_count,
            "source_id": source_id,
            "source_sha256": source_sha256,
            "status": "GRAPH_INGESTION_COMPLETED_WITH_PROVENANCE",
        }

    def stats(self) -> dict[str, int]:
        with self._lock, self._connect() as db:
            node_count = int(db.execute("SELECT COUNT(*) FROM nodes").fetchone()[0])
            edge_count = int(db.execute("SELECT COUNT(*) FROM edges").fetchone()[0])
            evidence_count = int(db.execute("SELECT COUNT(*) FROM evidence").fetchone()[0])
        return {"nodes": node_count, "edges": edge_count, "evidence_records": evidence_count}


def extract_explicit_relations(sentence: str) -> list[dict[str, Any]]:
    """Conservative high-precision relation patterns; no unrestricted claim invention."""
    patterns = [
        ("causes", r"^(?P<left>.+?)\s+(?:causes|leads to|results in|produces|कारण बनता है|के कारण उत्पन्न होता है)\s+(?P<right>.+?)\.?$", 0.68, "explicit_causal"),
        ("similar_to", r"^(?P<left>.+?)\s+(?:is similar to|resembles|के समान है|जैसा है)\s+(?P<right>.+?)\.?$", 0.66, "explicit_similarity"),
        ("differs_from", r"^(?P<left>.+?)\s+(?:differs from|is different from|से अलग है|से भिन्न है)\s+(?P<right>.+?)\.?$", 0.68, "explicit_difference"),
        ("analogous_to", r"^(?P<left>.+?)\s+(?:is analogous to|is an analogy for|का सादृश्य है)\s+(?P<right>.+?)\.?$", 0.63, "explicit_analogy"),
        ("prerequisite_of", r"^(?P<left>.+?)\s+(?:is a prerequisite for|must be learned before|के लिए पहले आवश्यक है)\s+(?P<right>.+?)\.?$", 0.68, "explicit_prerequisite"),
        ("temporal_before", r"^(?P<left>.+?)\s+(?:happened before|occurred before|से पहले हुआ)\s+(?P<right>.+?)\.?$", 0.68, "explicit_temporal"),
    ]
    normalized = " ".join(sentence.split())
    output = []
    for relation, pattern, confidence, rule_id in patterns:
        match = re.match(pattern, normalized, flags=re.IGNORECASE)
        if match:
            left = match.group("left").strip(" ,:;।")
            right = match.group("right").strip(" ,:;।")
            if 1 < len(left) < 160 and 1 < len(right) < 160 and normalize_text(left) != normalize_text(right):
                output.append({
                    "source": left,
                    "relation": relation,
                    "target": right,
                    "confidence": confidence,
                    "rule_id": rule_id,
                })
    return output


def propose_lexical_links(
    nodes: Sequence[Mapping[str, Any]],
    *,
    minimum_overlap: float = 0.5,
    limit: int = 20,
) -> list[dict[str, Any]]:
    """Suggest candidate links from lexical overlap; suggestions are not graph facts."""
    if not 0 < minimum_overlap <= 1 or limit < 1:
        raise ValueError("invalid lexical link limits")
    items = list(nodes)
    proposals = []
    for i, left in enumerate(items):
        left_terms = _terms(str(left.get("label", "")) + " " + " ".join(left.get("aliases", [])))
        if not left_terms:
            continue
        for right in items[i + 1:]:
            right_terms = _terms(str(right.get("label", "")) + " " + " ".join(right.get("aliases", [])))
            union = left_terms | right_terms
            if not union:
                continue
            score = len(left_terms & right_terms) / len(union)
            if score >= minimum_overlap:
                proposals.append({
                    "source": left.get("label"),
                    "target": right.get("label"),
                    "candidate_relation": "similarity_review_candidate",
                    "lexical_jaccard": round(score, 4),
                    "status": "PROPOSED_NOT_ASSERTED",
                    "requires_evidence_or_review": True,
                })
    proposals.sort(key=lambda item: item["lexical_jaccard"], reverse=True)
    return proposals[:limit]
