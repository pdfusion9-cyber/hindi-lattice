#!/usr/bin/env python3
"""Fail-closed readiness audit for NeuroCore's bilingual reasoning SFT candidate.

This audit is evidence-only: it never edits permissions, approves reviewers, loads a
model, creates an optimizer, or starts training. Exit 0 means the configured release
gates have evidence; exit 2 means one or more blockers remain.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "reasoning_sft_candidate_v2"
MANIFEST_PATH = DATA / "manifest.json"
REVIEW_PATH = DATA / "human_review_template.json"
REVIEW_GUIDE_PATH = DATA / "REVIEW_INSTRUCTIONS.md"
REQUIRED_SCORES = (
    "factual_accuracy", "reasoning_validity", "language_quality",
    "task_coverage", "privacy_rights_safety",
)
EXPECTED_TOKENIZER_VOCAB_SHA256 = (
    "cff9e969e05108763f796df6dafd614ee8159"
    "ebbf3cc165594265fa0ea02ee9c9"
)
EXPECTED_CHAT_TEMPLATE_SHA256 = (
    "4bc9a0aac3faabc9a7399b1df253929f73d0448329f55d6700a73a0fff7c2305"
)
EXPECTED_SAVED_TOKENIZER_FILES_SHA256 = (
    "cbbca2da083dfc8a5975263bcedf6a580b9db01ba26b5dd622ac7b8f5a5b8056"
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path.name}:{number}: invalid JSON: {exc}") from exc
    return rows


def check_review_rows(rows: list[dict[str, Any]], label: str, blockers: list[str]) -> dict[str, int]:
    complete = 0
    pending = 0
    for row in rows:
        rid = row.get("id", "<missing-id>")
        reviews = [row.get("reviewer_1", {}), row.get("reviewer_2", {})]
        reviewer_ids = [str(r.get("reviewer_id", "")).strip() for r in reviews]
        if not all(reviewer_ids):
            pending += 1
            continue
        if reviewer_ids[0] == reviewer_ids[1]:
            blockers.append(f"{label} row {rid}: reviewers must be distinct independent people")
            continue
        valid = True
        decisions = []
        for idx, review in enumerate(reviews, 1):
            scores = [review.get(key) for key in REQUIRED_SCORES]
            if any(type(score) is not int or score not in (0, 1, 2) for score in scores):
                valid = False
                blockers.append(f"{label} row {rid}: reviewer {idx} has missing/invalid scores")
            if review.get("decision") != "APPROVED":
                valid = False
                blockers.append(f"{label} row {rid}: reviewer {idx} decision is not APPROVED")
            if not str(review.get("reviewed_at", "")).strip():
                valid = False
                blockers.append(f"{label} row {rid}: reviewer {idx} date missing")
            if any(score == 0 for score in scores if type(score) is int):
                valid = False
                blockers.append(f"{label} row {rid}: zero score requires correction and re-review")
            decisions.append(review.get("decision"))
        if valid and decisions == ["APPROVED", "APPROVED"]:
            complete += 1
    return {"rows": len(rows), "complete_dual_reviews": complete, "pending_or_incomplete": len(rows) - complete}


def audit() -> dict[str, Any]:
    blockers: list[str] = []
    warnings: list[str] = []
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    review = json.loads(REVIEW_PATH.read_text(encoding="utf-8"))
    train_path, validation_path = DATA / "train.jsonl", DATA / "validation.jsonl"
    train_rows, val_rows = load_jsonl(train_path), load_jsonl(validation_path)

    actual_hashes = {"train_sha256": sha256(train_path), "validation_sha256": sha256(validation_path)}
    for key, actual in actual_hashes.items():
        if manifest.get("internal_training_approval", {}).get(key) != actual:
            blockers.append(f"manifest approval {key} is absent or does not match current file")
        if review.get("hashes", {}).get(key) != actual:
            blockers.append(f"review template {key} is absent or stale")

    for permission in ("internal_training_allowed", "scale_training_approved",
                       "production_merge_approved", "commercial_training_allowed",
                       "public_redistribution_allowed"):
        if manifest.get("permissions", {}).get(permission) is not True:
            blockers.append(f"manifest permission {permission} is not explicitly true")

    approval = manifest.get("internal_training_approval", {})
    for field in ("approved", "approval_id", "reviewer", "reviewed_at",
                  "train_sha256", "validation_sha256", "tokenizer_vocab_sha256"):
        if not approval.get(field):
            blockers.append(f"internal_training_approval.{field} is missing")
    if approval.get("approved") is not True:
        blockers.append("manifest internal_training_approval.approved is not true")

    if manifest.get("requires_independent_review_before_optimizer_steps") is not True:
        blockers.append("independent review requirement must remain explicitly enabled")
    if manifest.get("optimizer_steps_performed") != 0:
        warnings.append("manifest reports prior optimizer steps; inspect experiment provenance")

    expected_counts = (manifest.get("train_rows"), manifest.get("validation_rows"))
    if expected_counts != (len(train_rows), len(val_rows)):
        blockers.append(f"row counts mismatch: manifest {expected_counts}, actual {(len(train_rows), len(val_rows))}")
    train_scenarios = {row.get("scenario_id") for row in train_rows}
    val_scenarios = {row.get("scenario_id") for row in val_rows}
    if None in train_scenarios or None in val_scenarios:
        blockers.append("one or more dataset rows lack scenario_id")
    if train_scenarios & val_scenarios:
        blockers.append("training and validation scenario IDs overlap")

    total = train_rows + val_rows
    counts = {}
    for row in total:
        counts[row.get("language", "missing")] = counts.get(row.get("language", "missing"), 0) + 1
    if counts != manifest.get("languages"):
        blockers.append(f"language counts mismatch: manifest {manifest.get('languages')}, actual {counts}")

    all_rows = review.get("training_rows", []) + review.get("held_out_validation_rows", [])
    expected_ids = {row.get("id") for row in total}
    review_ids = [row.get("id") for row in all_rows]
    if set(review_ids) != expected_ids or len(review_ids) != len(expected_ids):
        blockers.append("review template row inventory is missing, duplicated, or out of sync with dataset")
    train_review = check_review_rows(review.get("training_rows", []), "training", blockers)
    val_review = check_review_rows(review.get("held_out_validation_rows", []), "validation", blockers)
    if train_review["complete_dual_reviews"] != len(train_rows):
        blockers.append("all training rows require two completed independent reviews")
    if val_review["complete_dual_reviews"] != len(val_rows):
        blockers.append("all held-out validation rows require two completed independent reviews")

    guide = REVIEW_GUIDE_PATH.read_text(encoding="utf-8")
    for key, actual in actual_hashes.items():
        if actual not in guide:
            blockers.append(f"REVIEW_INSTRUCTIONS.md does not record current {key}")
    if "50017652936" not in guide:
        warnings.append("review guide does not mention the latest tokenizer-only candidate dry-run")

    vocab_sha = review.get("hashes", {}).get("dhir_tokenizer_vocab_sha256")
    chat_sha = review.get("hashes", {}).get("dhir_tokenizer_chat_template_sha256")
    files_sha = review.get("hashes", {}).get("dhir_tokenizer_saved_files_sha256")
    if vocab_sha != EXPECTED_TOKENIZER_VOCAB_SHA256:
        blockers.append("tokenizer vocabulary hash is missing or differs from verified fingerprint")
    if chat_sha != EXPECTED_CHAT_TEMPLATE_SHA256:
        blockers.append("chat-template hash is missing or differs from verified fingerprint")
    if files_sha != EXPECTED_SAVED_TOKENIZER_FILES_SHA256:
        blockers.append("saved tokenizer files hash is missing or differs from verified fingerprint")
    if review.get("hashes", {}).get("candidate_tokenizer_dryrun_status") != "CANDIDATE_TOKENIZER_DRYRUN_PASSED_NO_MODEL_WEIGHTS_NO_TRAINING":
        blockers.append("candidate tokenizer dry-run evidence is missing or not passed")
    if review.get("verification_evidence", {}).get("candidate_tokenizer_dryrun", {}).get("optimizer_steps") != 0:
        blockers.append("tokenizer dry-run evidence must state zero optimizer steps")

    repo_license = ROOT.parent.parent / "LICENSE"
    repo_notice = ROOT.parent.parent / "NOTICE"
    if not repo_license.is_file():
        blockers.append("repository-level LICENSE file is missing (project code licensing unresolved)")
    if not repo_notice.is_file():
        warnings.append("repository-level NOTICE file is missing; audit upstream notices/attributions and add one if required")

    rights_summary = {
        "status": "MISSING",
        "entries": 0,
        "rows_covered": 0,
        "rows_missing_author_or_owner": 0,
        "rows_missing_license_or_permission": 0,
        "rows_missing_evidence_reference": 0,
        "rows_commercial_training_allowed": 0,
        "rows_redistribution_allowed": 0,
        "rows_attribution_required": 0,
        "rows_missing_attribution_text": 0,
    }
    provenance = DATA / "RIGHTS_PROVENANCE.json"
    if not provenance.is_file():
        blockers.append("dataset RIGHTS_PROVENANCE.json missing: record author/source, license/rights, commercial training, redistribution and attribution per row or batch")
    else:
        p = json.loads(provenance.read_text(encoding="utf-8"))
        rights_summary["status"] = p.get("status", "PENDING")
        entries = p.get("entries", [])
        rights_summary["entries"] = len(entries)
        for field in ("dataset_id", "entries", "reviewed_by", "reviewed_at"):
            if not p.get(field):
                blockers.append(f"rights provenance field {field} is missing")
        if p.get("status") != "VERIFIED":
            blockers.append("rights provenance status must be VERIFIED after evidence review")
        covered_ids = []
        missing_fields = {
            "author_or_owner": 0, "license_or_permission": 0, "evidence_reference": 0,
        }
        for entry in entries:
            row_ids = entry.get("row_ids", [])
            covered_ids.extend(row_ids)
            n = len(row_ids)
            rights_summary["rows_covered"] += n
            for field in missing_fields:
                if not isinstance(entry.get(field), str) or not entry.get(field).strip():
                    missing_fields[field] += n
            if type(entry.get("commercial_training_allowed")) is not bool:
                rights_summary["rows_commercial_training_allowed"] += 0
            elif entry.get("commercial_training_allowed") is True:
                rights_summary["rows_commercial_training_allowed"] += n
            if type(entry.get("redistribution_allowed")) is bool and entry.get("redistribution_allowed") is True:
                rights_summary["rows_redistribution_allowed"] += n
            if type(entry.get("attribution_required")) is bool and entry.get("attribution_required") is True:
                rights_summary["rows_attribution_required"] += n
                if not entry.get("attribution_text"):
                    rights_summary["rows_missing_attribution_text"] += n
        rights_summary["rows_missing_author_or_owner"] = missing_fields["author_or_owner"]
        rights_summary["rows_missing_license_or_permission"] = missing_fields["license_or_permission"]
        rights_summary["rows_missing_evidence_reference"] = missing_fields["evidence_reference"]
        if set(covered_ids) != expected_ids or len(covered_ids) != len(expected_ids):
            blockers.append("rights provenance row coverage is missing, duplicated, or includes unknown IDs")
        if rights_summary["rows_missing_author_or_owner"]:
            blockers.append(f"rights provenance author/owner missing for {rights_summary['rows_missing_author_or_owner']} rows")
        if rights_summary["rows_missing_license_or_permission"]:
            blockers.append(f"rights/license evidence missing for {rights_summary['rows_missing_license_or_permission']} rows")
        if rights_summary["rows_missing_evidence_reference"]:
            blockers.append(f"rights evidence references missing for {rights_summary['rows_missing_evidence_reference']} rows")
        if rights_summary["rows_commercial_training_allowed"] != len(expected_ids):
            blockers.append("commercial training permission is not explicitly verified for every dataset row")
        if rights_summary["rows_redistribution_allowed"] != len(expected_ids):
            blockers.append("redistribution permission is not explicitly verified for every dataset row")
        if rights_summary["rows_missing_attribution_text"]:
            blockers.append(f"attribution text missing for {rights_summary['rows_missing_attribution_text']} rows where attribution is required")

    unique_blockers = list(dict.fromkeys(blockers))
    return {
        "audit_status": "READY" if not unique_blockers else "BLOCKED",
        "scope": "evidence-only; no model load, forward pass, optimizer construction, training, or permission mutation",
        "dataset_id": manifest.get("dataset_id"),
        "base_model": manifest.get("base_model_id"),
        "base_model_revision": manifest.get("base_model_revision"),
        "dataset_hashes": actual_hashes,
        "row_review_status": {"training": train_review, "validation": val_review},
        "blocker_count": len(unique_blockers),
        "raw_check_failures": len(blockers),
        "blockers": unique_blockers,
        "rights_provenance_summary": rights_summary,
        "warnings": warnings,
        "current_permissions": manifest.get("permissions", {}),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, help="write JSON report to this path")
    args = parser.parse_args()
    report = audit()
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    print(rendered)
    if args.output:
        args.output.write_text(rendered + "\n", encoding="utf-8")
    raise SystemExit(0 if report["audit_status"] == "READY" else 2)


if __name__ == "__main__":
    main()
