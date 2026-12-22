"""Evidence-grounded knowledge awareness for NeuroCore.

This is a memory/retrieval and learner-state subsystem, not model training.
Reading material creates reusable references, never automatic mastery.
Only assessed outcomes with provenance can change concept mastery.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import threading
import time
import unicodedata
import uuid
from pathlib import Path
from typing import Any, Iterable

_WORD = re.compile(r"[^\\W_]+", re.UNICODE)
_SENTENCE = re.compile(r"(?<=[.!?।؟])\\s+|\\n+")
_WEIGHTS = {"sentence": 4.0, "phrase": 3.0, "word": 1.0, "character": 0.15}
_OUTCOMES = {"demonstrated_correct", "partially_correct", "incorrect", "unassessed"}
_VIRAMA = {"\u094d", "\u09cd", "\u0a4d", "\u0acd", "\u0b4d", "\u0bcd", "\u0c4d", "\u0ccd", "\u0d4d"}


def _norm(value: str) -> str:
    value = unicodedata.normalize("NFKC", str(value)).casefold()
    return " ".join(value.split())


def _words(text: str) -> list[str]:
    return [_norm(x) for x in _WORD.findall(unicodedata.normalize("NFC", text)) if _norm(x)]


def _characters(text: str) -> set[str]:
    """Approximate grapheme units; preserve combining marks and virama conjuncts."""
    clusters: list[str] = []
    current = ""
    previous = ""
    for char in unicodedata.normalize("NFC", text):
        category = unicodedata.category(char)
        joins = bool(current) and (
            category in {"Mn", "Mc", "Me"}
            or previous in _VIRAMA
            or char == "\u200d"
            or previous == "\u200d"
        )
        if not current:
            current = char
        elif joins:
            current += char
        else:
            if not current.isspace():
                clusters.append(_norm(current))
            current = char
        previous = char
    if current and not current.isspace():
        clusters.append(_norm(current))
    return {x for x in clusters if x}


def _units(text: str) -> dict[str, set[str]]:
    sentences = [_norm(x) for x in _SENTENCE.split(text) if _norm(x)]
    groups = [_words(x) for x in sentences]
    phrases: set[str] = set()
    for group in groups:
        for n in (2, 3, 4, 5):
            phrases.update(" ".join(group[i:i+n]) for i in range(max(0, len(group)-n+1)))
    # Preserve whole normalized sentence phrases as phrase-level reference keys too.
    phrases.update(sentences)
    return {
        "sentence": set(sentences),
        "phrase": phrases,
        "word": set(_words(text)),
        "character": _characters(text),
    }


def _sha(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


class KnowledgeAwarenessEngine:
    """Tenant-bound knowledge/reference ledger with evidence-aware mastery state."""

    def __init__(self, database: str | Path, *, tenant_id: str):
        self.tenant_id = str(tenant_id).strip()
        if not self.tenant_id or len(self.tenant_id) > 128:
            raise ValueError("tenant_id must contain 1..128 characters")
        self.path = str(Path(database).expanduser().resolve())
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._initialize()

    def _tenant(self, tenant_id: str | None = None) -> str:
        value = self.tenant_id if tenant_id is None else str(tenant_id).strip()
        if value != self.tenant_id:
            raise PermissionError("knowledge awareness tenant mismatch")
        return value

    def _connect(self):
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("PRAGMA synchronous=FULL")
        return db

    def _initialize(self):
        with self._lock, self._connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS refs(
                    tenant TEXT NOT NULL, source TEXT NOT NULL, label TEXT NOT NULL,
                    digest TEXT NOT NULL, body TEXT NOT NULL, created_at REAL NOT NULL,
                    PRIMARY KEY(tenant, source, digest)
                );
                CREATE TABLE IF NOT EXISTS units(
                    tenant TEXT NOT NULL, source TEXT NOT NULL, digest TEXT NOT NULL,
                    kind TEXT NOT NULL, unit TEXT NOT NULL,
                    PRIMARY KEY(tenant, source, digest, kind, unit)
                );
                CREATE INDEX IF NOT EXISTS idx_units_lookup ON units(tenant, kind, unit);
                CREATE TABLE IF NOT EXISTS concepts(
                    tenant TEXT NOT NULL, key TEXT NOT NULL, label TEXT NOT NULL,
                    exposures INTEGER NOT NULL DEFAULT 0,
                    attempts INTEGER NOT NULL DEFAULT 0,
                    correct INTEGER NOT NULL DEFAULT 0,
                    partial INTEGER NOT NULL DEFAULT 0,
                    incorrect INTEGER NOT NULL DEFAULT 0,
                    mastery REAL NOT NULL DEFAULT 0.5,
                    last_at REAL, due_at REAL,
                    PRIMARY KEY(tenant, key)
                );
                CREATE TABLE IF NOT EXISTS events(
                    id TEXT PRIMARY KEY, tenant TEXT NOT NULL, key TEXT NOT NULL,
                    outcome TEXT NOT NULL, assessor TEXT NOT NULL,
                    source TEXT, observed_at REAL NOT NULL, details_json TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_events_concept ON events(tenant,key,observed_at);
            """)

    def ingest_reference(
        self, content: str, *, source_id: str, source_label: str,
        persistence_consent: bool = False, tenant_id: str | None = None,
    ) -> dict[str, Any]:
        tenant = self._tenant(tenant_id)
        text = str(content).strip()
        source, label = str(source_id).strip(), str(source_label).strip()
        if persistence_consent is not True:
            raise PermissionError("explicit persistence_consent=True is required")
        if not text or len(text) > 1_000_000 or not source or not label:
            raise ValueError("reference content and provenance are required and bounded")
        digest = _sha(text)
        units = _units(text)
        with self._lock, self._connect() as db:
            db.execute(
                "INSERT OR IGNORE INTO refs VALUES(?,?,?,?,?,?)",
                (tenant, source, label, digest, text, time.time()),
            )
            db.executemany(
                "INSERT OR IGNORE INTO units VALUES(?,?,?,?,?)",
                [(tenant, source, digest, kind, unit)
                 for kind, values in units.items() for unit in values],
            )
        return {
            "status": "REFERENCE_INDEXED_NOT_TRAINED",
            "source_id": source, "source_label": label,
            "content_sha256": digest,
            "reference_units": {key: len(value) for key, value in units.items()},
            "reference_levels": ["character", "word", "phrase", "sentence"],
            "weights_modified": False,
        }

    def search_references(
        self, query: str, *, top_k: int = 5, tenant_id: str | None = None,
    ) -> list[dict[str, Any]]:
        tenant = self._tenant(tenant_id)
        if not isinstance(query, str) or not query.strip() or not 1 <= int(top_k) <= 20:
            return []
        query_units = _units(query)
        with self._lock, self._connect() as db:
            rows = db.execute(
                """SELECT r.source,r.label,r.digest,r.body,u.kind,u.unit
                   FROM refs r JOIN units u
                   ON r.tenant=u.tenant AND r.source=u.source AND r.digest=u.digest
                   WHERE r.tenant=?""", (tenant,),
            ).fetchall()
        grouped: dict[tuple[str, str, str], dict[str, Any]] = {}
        for row in rows:
            key = (row["source"], row["label"], row["digest"])
            item = grouped.setdefault(key, {
                "source_id": row["source"], "source_label": row["label"],
                "content_sha256": row["digest"], "body": row["body"],
                "hits": {kind: set() for kind in _WEIGHTS},
            })
            if row["unit"] in query_units.get(row["kind"], set()):
                item["hits"][row["kind"]].add(row["unit"])
        results = []
        for item in grouped.values():
            hits = item["hits"]
            denominator = sum(_WEIGHTS[k] * len(v) for k, v in query_units.items())
            numerator = sum(_WEIGHTS[k] * len(hits[k]) for k in _WEIGHTS)
            score = numerator / max(denominator, 1.0)
            if score < 0.12:
                continue
            matched = [kind for kind in ("sentence", "phrase", "word", "character") if hits[kind]]
            sentences = [x.strip() for x in _SENTENCE.split(item["body"]) if x.strip()]
            excerpts = []
            for sentence in sentences:
                norm_sentence = _norm(sentence)
                if any(unit in norm_sentence for unit in hits["phrase"] | hits["sentence"]):
                    excerpts.append(sentence[:320])
                if len(excerpts) >= 3:
                    break
            if not excerpts and hits["word"]:
                for sentence in sentences:
                    if len(set(_words(sentence)) & hits["word"]) >= min(2, len(hits["word"])):
                        excerpts.append(sentence[:320])
                        if len(excerpts) >= 3:
                            break
            results.append({
                "source_id": item["source_id"], "source_label": item["source_label"],
                "content_sha256": item["content_sha256"],
                "reference_score": round(min(1.0, score), 4),
                "matched_reference_levels": matched,
                "matched_units": {k: sorted(v)[:12] for k, v in hits.items() if v},
                "reference_excerpts": excerpts,
            })
        return sorted(results, key=lambda x: x["reference_score"], reverse=True)[:int(top_k)]

    def _key(self, concept: str) -> str:
        key = _norm(concept)
        if not key or len(key) > 240:
            raise ValueError("concept label must contain 1..240 normalized characters")
        return key

    def _ensure_concept(self, db, tenant: str, concept: str):
        key = self._key(concept)
        row = db.execute(
            "SELECT * FROM concepts WHERE tenant=? AND key=?", (tenant, key)
        ).fetchone()
        if row is None:
            db.execute(
                "INSERT INTO concepts(tenant,key,label) VALUES(?,?,?)",
                (tenant, key, str(concept).strip()),
            )
            row = db.execute(
                "SELECT * FROM concepts WHERE tenant=? AND key=?", (tenant, key)
            ).fetchone()
        return key, row

    def record_learning_outcome(
        self, concept: str, *, outcome: str, assessor: str,
        evidence_source_id: str | None = None, details: dict[str, Any] | None = None,
        tenant_id: str | None = None, observed_at: float | None = None,
    ) -> dict[str, Any]:
        tenant = self._tenant(tenant_id)
        label, evaluator = str(concept).strip(), str(assessor).strip()
        if outcome not in _OUTCOMES:
            raise ValueError("unsupported learning outcome")
        if not evaluator:
            raise ValueError("an assessor is required")
        source = str(evidence_source_id).strip() if evidence_source_id else None
        if outcome != "unassessed" and not source:
            raise ValueError("assessed outcomes require evidence_source_id")
        now = time.time() if observed_at is None else float(observed_at)
        if not math.isfinite(now) or now <= 0:
            raise ValueError("invalid assessment timestamp")
        with self._lock, self._connect() as db:
            key, row = self._ensure_concept(db, tenant, label)
            exposures, attempts = int(row["exposures"]), int(row["attempts"])
            if outcome == "unassessed":
                exposures += 1
            correct, partial, incorrect = int(row["correct"]), int(row["partial"]), int(row["incorrect"])
            mastery = float(row["mastery"])
            due_at = row["due_at"]
            if outcome != "unassessed":
                attempts += 1
                correct += int(outcome == "demonstrated_correct")
                partial += int(outcome == "partially_correct")
                incorrect += int(outcome == "incorrect")
                mastery = (1.0 + correct + 0.5 * partial) / (2.0 + attempts)
                if outcome == "incorrect":
                    interval_days = 1
                elif outcome == "partially_correct":
                    interval_days = 2
                else:
                    interval_days = min(30, 2 ** min(correct, 5))
                due_at = now + interval_days * 86400
            db.execute(
                """UPDATE concepts SET exposures=?,attempts=?,correct=?,partial=?,incorrect=?,
                   mastery=?,last_at=?,due_at=? WHERE tenant=? AND key=?""",
                (exposures, attempts, correct, partial, incorrect, mastery,
                 now if outcome != "unassessed" else row["last_at"], due_at, tenant, key),
            )
            db.execute(
                "INSERT INTO events VALUES(?,?,?,?,?,?,?,?)",
                (uuid.uuid4().hex, tenant, key, outcome, evaluator, source, now,
                 json.dumps(details or {}, ensure_ascii=False, sort_keys=True)),
            )
        return self.knowledge_state(label, tenant_id=tenant, now=now)

    def knowledge_state(
        self, concept: str, *, tenant_id: str | None = None, now: float | None = None,
    ) -> dict[str, Any]:
        tenant = self._tenant(tenant_id)
        key = self._key(concept)
        clock = time.time() if now is None else float(now)
        with self._lock, self._connect() as db:
            row = db.execute(
                "SELECT * FROM concepts WHERE tenant=? AND key=?", (tenant, key)
            ).fetchone()
            sources = db.execute(
                "SELECT COUNT(DISTINCT source) FROM events WHERE tenant=? AND key=? AND outcome!='unassessed' AND source IS NOT NULL",
                (tenant, key),
            ).fetchone()[0]
        if row is None:
            return {
                "concept": str(concept), "status": "unknown_not_yet_assessed",
                "mastery_estimate": 0.5, "exposure_count": 0,
                "assessed_count": 0, "needs_learning": True,
                "due_for_review": False, "evidence_source_count": 0,
            }
        attempts, mastery = int(row["attempts"]), float(row["mastery"])
        due = row["due_at"] is not None and float(row["due_at"]) <= clock
        if attempts >= 5 and int(sources) >= 2 and mastery >= 0.85:
            status = "demonstrated_mastery"
        elif due and attempts:
            status = "needs_relearning"
        elif attempts and mastery >= 0.65:
            status = "familiar_but_not_mastered"
        elif attempts and mastery >= 0.35:
            status = "developing_needs_practice"
        elif attempts:
            status = "needs_relearning"
        elif int(row["exposures"]) > 0:
            status = "exposed_not_assessed"
        else:
            status = "unknown_not_yet_assessed"
        return {
            "concept": row["label"], "status": status,
            "mastery_estimate": round(mastery, 4),
            "exposure_count": int(row["exposures"]),
            "assessed_count": attempts,
            "correct_count": int(row["correct"]),
            "partial_count": int(row["partial"]),
            "incorrect_count": int(row["incorrect"]),
            "needs_learning": status in {
                "unknown_not_yet_assessed", "exposed_not_assessed",
                "developing_needs_practice", "needs_relearning",
            },
            "due_for_review": bool(due),
            "evidence_source_count": int(sources),
            "last_assessed_at": row["last_at"],
            "next_review_at": row["due_at"],
        }

    def due_for_review(
        self, *, tenant_id: str | None = None, now: float | None = None,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        """Return due concepts without changing attempts, mastery, or deadlines."""
        tenant = self._tenant(tenant_id)
        if not 1 <= int(limit) <= 100:
            raise ValueError("limit must be between 1 and 100")
        clock = time.time() if now is None else float(now)
        if not math.isfinite(clock) or clock <= 0:
            raise ValueError("now must be a positive finite timestamp")
        with self._lock, self._connect() as db:
            rows = db.execute(
                """SELECT label FROM concepts
                   WHERE tenant=? AND due_at IS NOT NULL AND due_at<=?
                   ORDER BY due_at ASC, key ASC LIMIT ?""",
                (tenant, clock, int(limit)),
            ).fetchall()
        return [
            self.knowledge_state(row["label"], tenant_id=tenant, now=clock)
            for row in rows
        ]

    def analyze_learning_need(
        self, material: str, *, concepts: Iterable[str] = (),
        top_k: int = 5, tenant_id: str | None = None,
        mark_exposure: bool = True,
    ) -> dict[str, Any]:
        tenant = self._tenant(tenant_id)
        refs = self.search_references(material, top_k=top_k, tenant_id=tenant)
        states = []
        for concept in concepts:
            state = self.knowledge_state(str(concept), tenant_id=tenant)
            states.append(state)
            if mark_exposure and state["status"] in {"unknown_not_yet_assessed", "exposed_not_assessed"}:
                # Exposure is tracked separately and never increments assessed mastery.
                with self._lock, self._connect() as db:
                    key, _ = self._ensure_concept(db, tenant, str(concept))
                    db.execute(
                        "UPDATE concepts SET exposures=exposures+1 WHERE tenant=? AND key=?",
                        (tenant, key),
                    )
                state = self.knowledge_state(str(concept), tenant_id=tenant)
                state["status"] = "exposed_not_assessed"
                state["needs_learning"] = True
            states[-1] = state
        known = [x for x in states if x["status"] in {
            "demonstrated_mastery", "familiar_but_not_mastered"
        }]
        needs = [x for x in states if x not in known]
        known_units = set()
        with self._lock, self._connect() as db:
            known_units = {
                row[0] for row in db.execute(
                    "SELECT unit FROM units WHERE tenant=? AND kind='word'", (tenant,)
                ).fetchall()
            }
        unseen = sorted(set(_words(material)) - known_units)[:40]
        return {
            "status": "KNOWLEDGE_AWARENESS_ASSESSED",
            "reference_status": (
                "PRIOR_REFERENCE_FOUND_REUSE_AND_EXTEND" if refs
                else "NO_PRIOR_REFERENCE_NEW_MATERIAL_TO_LEARN"
            ),
            "reference_matches": refs,
            "known_concepts_to_build_on": known,
            "concepts_to_learn_or_revisit": needs,
            "unseen_word_units": unseen,
            "automatic_mastery_promotion": False,
            "automatic_weight_update": False,
        }

    def learn_material(
        self, content: str, *, source_id: str, source_label: str,
        persistence_consent: bool = False, concepts: Iterable[str] = (),
        tenant_id: str | None = None,
    ) -> dict[str, Any]:
        before = self.analyze_learning_need(content, concepts=concepts, tenant_id=tenant_id)
        saved = self.ingest_reference(
            content, source_id=source_id, source_label=source_label,
            persistence_consent=persistence_consent, tenant_id=tenant_id,
        )
        after = self.analyze_learning_need(
            content, concepts=concepts, tenant_id=tenant_id, mark_exposure=False
        )
        return {
            "status": "NEW_MATERIAL_STORED_AS_RETRIEVABLE_REFERENCE",
            "before_learning": before,
            "reference_ingestion": saved,
            "after_learning": after,
            "concept_mastery_changed": False,
            "model_weights_modified": False,
            "training_performed": False,
        }

    def forget_source(self, source_id: str, *, tenant_id: str | None = None) -> int:
        tenant = self._tenant(tenant_id)
        source = str(source_id).strip()
        if not source:
            raise ValueError("source_id is required")
        with self._lock, self._connect() as db:
            db.execute("DELETE FROM units WHERE tenant=? AND source=?", (tenant, source))
            cur = db.execute("DELETE FROM refs WHERE tenant=? AND source=?", (tenant, source))
            return int(cur.rowcount)
