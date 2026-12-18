"""Fail-closed validation of the filled NeuroCore v3 human-review workbook.

This tool verifies worksheet completeness, dataset binding, two distinct reviewer
identities, per-row reviewer agreement, and rights evidence. It cannot prove that
humans are independent, authenticate identities, or grant training approval.
A successful run means only that the evidence is ready for manual governance review.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import date, datetime
from pathlib import Path
from typing import Any

try:
    from openpyxl import load_workbook
except ImportError as exc:  # pragma: no cover - exercised by CLI environments
    raise SystemExit(
        "Missing dependency: install models/neurocore_edge/requirements-review-v3.txt"
    ) from exc


DIMENSIONS = (
    "factual accuracy (0–2)",
    "reasoning validity (0–2)",
    "language quality (0–2)",
    "task coverage (0–2)",
    "privacy-rights-safety (0–2)",
)
REVIEW_HEADERS = {
    "Dataset row ID", "Scenario ID", "Split", "Language", "Task",
    "Prompt / प्रश्न", "Candidate response / प्रस्तावित उत्तर",
    "Expected points / जाँच संकेत", "Reviewer 1 ID", "R1 reviewed date",
    "R1 factual accuracy (0–2)", "R1 reasoning validity (0–2)",
    "R1 language quality (0–2)", "R1 task coverage (0–2)",
    "R1 privacy-rights-safety (0–2)", "R1 decision",
    "R1 comments / correction notes", "Reviewer 2 ID", "R2 reviewed date",
    "R2 factual accuracy (0–2)", "R2 reasoning validity (0–2)",
    "R2 language quality (0–2)", "R2 task coverage (0–2)",
    "R2 privacy-rights-safety (0–2)", "R2 decision",
    "R2 comments / correction notes",
}
RIGHTS_HEADERS = {
    "Dataset row ID", "Scenario ID", "Split", "Language",
    "Actual author / rightsholder", "Original source / creation record",
    "License or written permission", "Evidence URL / document reference",
    "Attribution required? (YES/NO/UNVERIFIED)",
    "Commercial training allowed? (YES/NO/UNVERIFIED)",
    "Redistribution allowed? (YES/NO/UNVERIFIED)",
    "Reviewed by", "Review date", "Rights status", "Notes / restrictions",
}


def _text(value: Any) -> str:
    return "" if value is None else str(value).strip()


def _date_present(value: Any) -> bool:
    if isinstance(value, (datetime, date)):
        return True
    raw = _text(value)
    if not raw:
        return False
    try:
        date.fromisoformat(raw[:10])
        return True
    except ValueError:
        return False


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path.name}:{line_no}: invalid JSON: {exc}") from exc
    return rows


def _sheet_rows(ws) -> tuple[list[str], list[dict[str, Any]]]:
    headers = [_text(cell.value) for cell in ws[1]]
    if not headers or not any(headers):
        return [], []
    records = []
    for row in ws.iter_rows(min_row=2, values_only=True):
        if not any(value is not None and _text(value) for value in row):
            continue
        record = {
            headers[index]: row[index] if index < len(row) else None
            for index in range(len(headers))
            if headers[index]
        }
        records.append(record)
    return headers, records


def _score(record: dict[str, Any], header: str) -> int | None:
    value = record.get(header)
    if isinstance(value, bool) or value is None or _text(value) == "":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not number.is_integer() or int(number) not in (0, 1, 2):
        return None
    return int(number)


def _error(errors: list[dict[str, str]], code: str, row_id: str, message: str) -> None:
    errors.append({"code": code, "row_id": row_id, "message": message})


def validate_review_workbook(workbook_path: Path, data_dir: Path) -> dict[str, Any]:
    errors: list[dict[str, str]] = []
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    train_rows = _load_jsonl(data_dir / "train.jsonl")
    validation_rows = _load_jsonl(data_dir / "validation.jsonl")
    expected_rows = {
        row["id"]: (row, "TRAIN") for row in train_rows
    }
    expected_rows.update({
        row["id"]: (row, "VALIDATION - HELD OUT") for row in validation_rows
    })

    actual_hashes = {
        "train_sha256": hashlib.sha256((data_dir / "train.jsonl").read_bytes()).hexdigest(),
        "validation_sha256": hashlib.sha256((data_dir / "validation.jsonl").read_bytes()).hexdigest(),
    }
    frozen_hashes = manifest.get("content_hashes", {})
    for key, actual in actual_hashes.items():
        if frozen_hashes.get(key) != actual:
            _error(errors, "DATASET_HASH_MISMATCH", "", f"{key} does not match manifest.")

    workbook = load_workbook(workbook_path, data_only=True, read_only=True)
    try:
        required_sheets = {"Start Here", "Review Matrix", "Rights Ledger"}
        missing_sheets = required_sheets.difference(workbook.sheetnames)
        if missing_sheets:
            _error(errors, "MISSING_SHEETS", "", "Missing sheets: " + ", ".join(sorted(missing_sheets)))
            return _report(errors, actual_hashes, len(train_rows), len(validation_rows))

        review_headers, review_records = _sheet_rows(workbook["Review Matrix"])
        rights_headers, rights_records = _sheet_rows(workbook["Rights Ledger"])
        missing_review_headers = REVIEW_HEADERS.difference(review_headers)
        missing_rights_headers = RIGHTS_HEADERS.difference(rights_headers)
        if missing_review_headers:
            _error(errors, "REVIEW_SCHEMA_MISMATCH", "", "Missing Review Matrix columns: " + ", ".join(sorted(missing_review_headers)))
        if missing_rights_headers:
            _error(errors, "RIGHTS_SCHEMA_MISMATCH", "", "Missing Rights Ledger columns: " + ", ".join(sorted(missing_rights_headers)))

        # Verify the workbook is bound to the exact dataset build.
        start_headers, start_records = _sheet_rows(workbook["Start Here"])
        start_hash_map = {}
        for record in start_records:
            label = _text(record.get("सेट का सार"))
            # Start Here uses the first two columns as key/value, not a table header.
            if label:
                start_hash_map[label] = _text(record.get("विवरण"))
        start_ws = workbook["Start Here"]
        key_value_pairs = {
            _text(start_ws.cell(row, 1).value): _text(start_ws.cell(row, 2).value)
            for row in range(1, start_ws.max_row + 1)
        }
        for filename, key in (("train.jsonl", "train_sha256"), ("validation.jsonl", "validation_sha256")):
            embedded = key_value_pairs.get(filename, "")
            if embedded != actual_hashes[key]:
                _error(errors, "WORKBOOK_HASH_MISMATCH", "", f"Start Here hash for {filename} is missing or stale.")

        # Validate the example rows and both reviewer records.
        seen_ids: set[str] = set()
        reviewer_1_ids: set[str] = set()
        reviewer_2_ids: set[str] = set()
        reviewer_pairs: set[tuple[str, str]] = set()
        review_by_id: dict[str, dict[str, Any]] = {}

        score_pairs = [
            ("R1 factual accuracy (0–2)", "R2 factual accuracy (0–2)"),
            ("R1 reasoning validity (0–2)", "R2 reasoning validity (0–2)"),
            ("R1 language quality (0–2)", "R2 language quality (0–2)"),
            ("R1 task coverage (0–2)", "R2 task coverage (0–2)"),
            ("R1 privacy-rights-safety (0–2)", "R2 privacy-rights-safety (0–2)"),
        ]

        for record in review_records:
            row_id = _text(record.get("Dataset row ID"))
            if not row_id:
                _error(errors, "EMPTY_ROW_ID", "", "A populated Review Matrix row has no dataset row ID.")
                continue
            if row_id in seen_ids:
                _error(errors, "DUPLICATE_REVIEW_ROW", row_id, "Dataset row ID appears more than once.")
                continue
            seen_ids.add(row_id)
            review_by_id[row_id] = record
            if row_id not in expected_rows:
                _error(errors, "UNKNOWN_REVIEW_ROW", row_id, "Row ID does not belong to the frozen v3 dataset.")
                continue

            source, expected_split = expected_rows[row_id]
            expected_values = {
                "Scenario ID": source["scenario_id"],
                "Split": expected_split,
                "Language": source["language"],
                "Task": source["task"],
                "Prompt / प्रश्न": source["prompt"],
                "Candidate response / प्रस्तावित उत्तर": source["response"],
                "Expected points / जाँच संकेत": " • ".join(source["expected_points"]),
            }
            for header, expected_value in expected_values.items():
                if _text(record.get(header)) != expected_value:
                    _error(errors, "DATASET_CONTENT_MISMATCH", row_id, f"{header} differs from the frozen source dataset.")

            r1_id = _text(record.get("Reviewer 1 ID"))
            r2_id = _text(record.get("Reviewer 2 ID"))
            if not r1_id or not r2_id:
                _error(errors, "REVIEWER_ID_MISSING", row_id, "Both reviewer IDs are required.")
            else:
                reviewer_1_ids.add(r1_id.casefold())
                reviewer_2_ids.add(r2_id.casefold())
                reviewer_pairs.add((r1_id.casefold(), r2_id.casefold()))
                if r1_id.casefold() == r2_id.casefold():
                    _error(errors, "REVIEWERS_NOT_DISTINCT", row_id, "Reviewer 1 and Reviewer 2 IDs must be different.")

            for reviewer_prefix, date_header, decision_header in (
                ("R1", "R1 reviewed date", "R1 decision"),
                ("R2", "R2 reviewed date", "R2 decision"),
            ):
                if not _date_present(record.get(date_header)):
                    _error(errors, "REVIEW_DATE_MISSING", row_id, f"{reviewer_prefix} review date is missing or invalid.")
                if _text(record.get(decision_header)).upper() != "APPROVE":
                    _error(errors, "REVIEW_NOT_APPROVED", row_id, f"{reviewer_prefix} decision must be APPROVE.")

            for header in (
                "R1 factual accuracy (0–2)", "R1 reasoning validity (0–2)",
                "R1 language quality (0–2)", "R1 task coverage (0–2)",
                "R1 privacy-rights-safety (0–2)",
                "R2 factual accuracy (0–2)", "R2 reasoning validity (0–2)",
                "R2 language quality (0–2)", "R2 task coverage (0–2)",
                "R2 privacy-rights-safety (0–2)",
            ):
                value = _score(record, header)
                if value is None:
                    _error(errors, "INVALID_OR_MISSING_SCORE", row_id, f"{header} must be 0, 1, or 2.")
                elif value == 0:
                    _error(errors, "ZERO_SCORE_BLOCKS_APPROVAL", row_id, f"{header} is 0; correct the example and obtain a fresh review.")

            for r1_header, r2_header in score_pairs:
                r1_value = _score(record, r1_header)
                r2_value = _score(record, r2_header)
                if r1_value is not None and r2_value is not None and r1_value != r2_value:
                    _error(errors, "UNRESOLVED_SCORE_DISAGREEMENT", row_id, f"Reviewers disagree on {r1_header.removeprefix('R1 ')} ({r1_value} vs {r2_value}).")

        expected_ids = set(expected_rows)
        missing_ids = expected_ids.difference(seen_ids)
        extra_count = len(seen_ids.difference(expected_ids))
        for row_id in sorted(missing_ids):
            _error(errors, "REVIEW_ROW_MISSING", row_id, "No review row exists for this dataset example.")
        if extra_count:
            _error(errors, "UNKNOWN_REVIEW_ROWS_PRESENT", "", f"{extra_count} unknown row(s) were supplied.")

        if len(reviewer_1_ids) != 1 or len(reviewer_2_ids) != 1:
            _error(errors, "REVIEWER_IDENTITY_INCONSISTENT", "", "Each reviewer slot must use one consistent reviewer ID across all 36 rows.")
        if len(reviewer_pairs) > 1:
            _error(errors, "REVIEWER_PAIR_INCONSISTENT", "", "The same Reviewer 1 / Reviewer 2 pairing must be used for every row.")

        # Rights ledger: one evidence record per row; no assumptions from repo authorship.
        rights_seen: set[str] = set()
        rights_by_id: dict[str, dict[str, Any]] = {}
        for record in rights_records:
            row_id = _text(record.get("Dataset row ID"))
            if not row_id:
                _error(errors, "RIGHTS_ROW_ID_MISSING", "", "A populated Rights Ledger row has no dataset row ID.")
                continue
            if row_id in rights_seen:
                _error(errors, "DUPLICATE_RIGHTS_ROW", row_id, "Rights record appears more than once.")
                continue
            rights_seen.add(row_id)
            rights_by_id[row_id] = record
            if row_id not in expected_rows:
                _error(errors, "UNKNOWN_RIGHTS_ROW", row_id, "Rights row ID does not belong to v3 dataset.")
                continue
            source, expected_split = expected_rows[row_id]
            if _text(record.get("Scenario ID")) != source["scenario_id"]:
                _error(errors, "RIGHTS_SCENARIO_MISMATCH", row_id, "Scenario ID does not match dataset.")
            if _text(record.get("Split")) != expected_split or _text(record.get("Language")) != source["language"]:
                _error(errors, "RIGHTS_PARTITION_MISMATCH", row_id, "Split or language does not match dataset.")

            for header in (
                "Actual author / rightsholder",
                "Original source / creation record",
                "License or written permission",
                "Evidence URL / document reference",
                "Reviewed by",
            ):
                if not _text(record.get(header)):
                    _error(errors, "RIGHTS_EVIDENCE_MISSING", row_id, f"{header} is required.")
            if not _date_present(record.get("Review date")):
                _error(errors, "RIGHTS_REVIEW_DATE_MISSING", row_id, "A valid rights review date is required.")
            if _text(record.get("Rights status")).upper() != "VERIFIED":
                _error(errors, "RIGHTS_NOT_VERIFIED", row_id, "Rights status must be VERIFIED after evidence inspection.")
            for header in (
                "Attribution required? (YES/NO/UNVERIFIED)",
                "Commercial training allowed? (YES/NO/UNVERIFIED)",
                "Redistribution allowed? (YES/NO/UNVERIFIED)",
            ):
                if _text(record.get(header)).upper() not in {"YES", "NO"}:
                    _error(errors, "RIGHTS_PERMISSION_UNRESOLVED", row_id, f"{header} must be explicitly YES or NO.")

        for row_id in sorted(expected_ids.difference(rights_seen)):
            _error(errors, "RIGHTS_ROW_MISSING", row_id, "No rights provenance record exists for this row.")

        # These are reviewer-entered declarations, not model-training or release
        # authorization. Preserve them as evidence fields only; governance approval
        # remains a separate, explicit decision outside this validator.
        commercial_yes_declared = all(
            _text(rights_by_id.get(row_id, {}).get("Commercial training allowed? (YES/NO/UNVERIFIED)")).upper() == "YES"
            for row_id in expected_ids if row_id in rights_by_id
        ) and expected_ids.issubset(rights_seen)
        redistribution_yes_declared = all(
            _text(rights_by_id.get(row_id, {}).get("Redistribution allowed? (YES/NO/UNVERIFIED)")).upper() == "YES"
            for row_id in expected_ids if row_id in rights_by_id
        ) and expected_ids.issubset(rights_seen)

    finally:
        workbook.close()

    return _report(
        errors, actual_hashes, len(train_rows), len(validation_rows),
        commercial_training_yes_declared=commercial_yes_declared if "commercial_yes_declared" in locals() else False,
        redistribution_yes_declared=redistribution_yes_declared if "redistribution_yes_declared" in locals() else False,
    )


def _report(
    errors: list[dict[str, str]],
    hashes: dict[str, str],
    train_count: int,
    validation_count: int,
    commercial_training_yes_declared: bool = False,
    redistribution_yes_declared: bool = False,
) -> dict[str, Any]:
    blocking_codes = {item["code"] for item in errors}
    review_blockers = {
        "MISSING_SHEETS", "REVIEW_SCHEMA_MISMATCH", "EMPTY_ROW_ID",
        "DUPLICATE_REVIEW_ROW", "UNKNOWN_REVIEW_ROW", "DATASET_CONTENT_MISMATCH",
        "REVIEWER_ID_MISSING", "REVIEWERS_NOT_DISTINCT", "REVIEW_DATE_MISSING",
        "REVIEW_NOT_APPROVED", "INVALID_OR_MISSING_SCORE", "ZERO_SCORE_BLOCKS_APPROVAL",
        "UNRESOLVED_SCORE_DISAGREEMENT", "REVIEW_ROW_MISSING",
        "UNKNOWN_REVIEW_ROWS_PRESENT", "REVIEWER_IDENTITY_INCONSISTENT",
        "REVIEWER_PAIR_INCONSISTENT", "WORKBOOK_HASH_MISMATCH", "DATASET_HASH_MISMATCH",
    }
    rights_blockers = {
        "MISSING_SHEETS", "RIGHTS_SCHEMA_MISMATCH", "RIGHTS_ROW_ID_MISSING",
        "DUPLICATE_RIGHTS_ROW", "UNKNOWN_RIGHTS_ROW", "RIGHTS_SCENARIO_MISMATCH",
        "RIGHTS_PARTITION_MISMATCH", "RIGHTS_EVIDENCE_MISSING",
        "RIGHTS_REVIEW_DATE_MISSING", "RIGHTS_NOT_VERIFIED",
        "RIGHTS_PERMISSION_UNRESOLVED", "RIGHTS_ROW_MISSING",
    }
    review_gate_passed = not bool(blocking_codes.intersection(review_blockers))
    rights_evidence_complete = not bool(blocking_codes.intersection(rights_blockers))
    ready_for_governance = review_gate_passed and rights_evidence_complete
    return {
        "schema_version": 1,
        "dataset_id": "neurocore_advanced_reasoning_candidate_v3",
        "review_gate_passed": review_gate_passed,
        "rights_evidence_complete": rights_evidence_complete,
        # Keep legacy "allowed" fields false: a workbook declaration is not
        # governance authorization. The *_yes_declared fields expose the ledger
        # contents without granting permission to train or redistribute.
        "commercial_training_allowed_in_rights_ledger": False,
        "public_redistribution_allowed_in_rights_ledger": False,
        "commercial_training_yes_declared_for_all_rows": commercial_training_yes_declared,
        "public_redistribution_yes_declared_for_all_rows": redistribution_yes_declared,
        "commercial_training_authorized_by_governance": False,
        "public_redistribution_authorized_by_governance": False,
        "recommendation": (
            "READY_FOR_MANUAL_GOVERNANCE_REVIEW"
            if ready_for_governance
            else "BLOCKED_PENDING_REVIEW_OR_RIGHTS_REMEDIATION"
        ),
        "manual_governance_approval_still_required": True,
        "human_independence_authenticated_by_script": False,
        "optimizer_steps_authorized": False,
        "model_training_authorized": False,
        "train_rows_expected": train_count,
        "validation_rows_expected": validation_count,
        "total_rows_expected": train_count + validation_count,
        "dataset_sha256": hashes,
        "error_count": len(errors),
        "errors": errors,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workbook", required=True, type=Path, help="Completed NeuroCore v3 review workbook (.xlsx)")
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent / "reasoning_sft_candidate_v3")
    parser.add_argument("--output", type=Path, help="Optional JSON report path")
    args = parser.parse_args()

    if not args.workbook.is_file():
        parser.error(f"workbook does not exist: {args.workbook}")
    report = validate_review_workbook(args.workbook, args.data_dir)
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    if report["recommendation"] != "READY_FOR_MANUAL_GOVERNANCE_REVIEW":
        return 2
    print(
        "Review and rights evidence are complete. This is NOT model-training approval; "
        "manual governance approval remains mandatory.",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
