#!/usr/bin/env python3
"""Prepare a pinned, MIT-licensed GSM8K corpus for NeuroCore full-dense research.

Downloads only the official train.jsonl and test.jsonl files at an immutable
Git commit. It preserves the test split as held-out validation, checks every
calculator annotation with a restricted arithmetic parser, deduplicates by
normalized question, and writes a provenance manifest with SHA-256 hashes.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import re
import urllib.request
import unicodedata
from pathlib import Path
from typing import Any

SOURCE_REPO = "openai/grade-school-math"
SOURCE_REVISION = "3101c7d5072418e28b9008a6636bde82a006892c"
BASE_URL = f"https://raw.githubusercontent.com/{SOURCE_REPO}/{SOURCE_REVISION}"
TRAIN_SOURCE = "grade_school_math/data/train.jsonl"
TEST_SOURCE = "grade_school_math/data/test.jsonl"
LICENSE_SOURCE = "LICENSE"
DATASET_ID = "openai_gsm8k_mit_full_weight_v1"
FINAL_ANSWER = re.compile(r"####\s*[-+]?\d[\d,]*(?:\.\d+)?\s*$")
ANNOTATION = re.compile(r"<<([^<>]+)>>")
ALLOWED_BINOPS = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
    ast.FloorDiv: lambda a, b: a // b,
    ast.Mod: lambda a, b: a % b,
    ast.Pow: lambda a, b: a ** b,
}


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def download(path: str) -> bytes:
    request = urllib.request.Request(
        f"{BASE_URL}/{path}",
        headers={"User-Agent": "NeuroCore-GSM8K-Research-Importer/1.0"},
    )
    with urllib.request.urlopen(request, timeout=90) as response:
        if response.status != 200:
            raise RuntimeError(f"download failed for {path}: HTTP {response.status}")
        return response.read()


def arithmetic_value(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return arithmetic_value(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        value = float(node.value)
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        inner = arithmetic_value(node.operand)
        value = inner if isinstance(node.op, ast.UAdd) else -inner
    elif isinstance(node, ast.BinOp) and type(node.op) in ALLOWED_BINOPS:
        left = arithmetic_value(node.left)
        right = arithmetic_value(node.right)
        if isinstance(node.op, ast.Pow) and (abs(right) > 8 or abs(left) > 1e6):
            raise ValueError("unsafe exponent")
        value = float(ALLOWED_BINOPS[type(node.op)](left, right))
    else:
        raise ValueError(f"unsupported arithmetic syntax: {type(node).__name__}")
    if not math.isfinite(value) or abs(value) > 1e12:
        raise ValueError("arithmetic result outside safe validation bounds")
    return value


def validate_annotations(answer: str) -> tuple[bool, int, str | None]:
    matches = ANNOTATION.findall(answer)
    for annotation in matches:
        if annotation.count("=") != 1:
            return False, len(matches), "malformed equality annotation"
        left, right = annotation.split("=", 1)
        try:
            lhs = arithmetic_value(ast.parse(left.replace(",", ""), mode="eval"))
            rhs = arithmetic_value(ast.parse(right.replace(",", ""), mode="eval"))
        except (SyntaxError, ValueError, ZeroDivisionError, OverflowError) as exc:
            return False, len(matches), f"invalid calculation annotation: {exc}"
        if not math.isclose(lhs, rhs, rel_tol=1e-7, abs_tol=1e-7):
            return False, len(matches), "calculator annotation arithmetic mismatch"
    return True, len(matches), None


def normalized_question(question: str) -> str:
    value = unicodedata.normalize("NFKC", question).casefold()
    return " ".join(value.split())


def convert_split(raw: bytes, split_name: str) -> tuple[list[dict[str, Any]], dict[str, int]]:
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    stats = {
        "source_rows": 0,
        "kept_rows": 0,
        "duplicate_questions_removed": 0,
        "invalid_rows_removed": 0,
        "calculator_annotations_checked": 0,
    }
    # JSONL uses LF record boundaries; splitlines() would also split
    # Unicode line/paragraph separators that may legally occur inside JSON strings.
    for line_number, line in enumerate(raw.decode("utf-8").split("\n"), 1):
        if not line.strip():
            continue
        stats["source_rows"] += 1
        try:
            original = json.loads(line)
            question = original.get("question")
            answer = original.get("answer")
            if not isinstance(question, str) or not question.strip():
                raise ValueError("empty question")
            if not isinstance(answer, str) or not answer.strip():
                raise ValueError("empty answer")
            if not FINAL_ANSWER.search(answer):
                raise ValueError("missing final #### numeric answer")
            valid, annotations, reason = validate_annotations(answer)
            stats["calculator_annotations_checked"] += annotations
            if not valid:
                raise ValueError(reason or "annotation validation failed")
            key = normalized_question(question)
            if key in seen:
                stats["duplicate_questions_removed"] += 1
                continue
            seen.add(key)
            row_id = hashlib.sha256(key.encode("utf-8")).hexdigest()[:20]
            rows.append({
                "id": f"gsm8k_{split_name}_{row_id}",
                "prompt": question.strip(),
                "response": ANNOTATION.sub("", answer).strip(),
                "source_dataset": DATASET_ID,
                "source_split": split_name,
                "question_sha256": hashlib.sha256(key.encode("utf-8")).hexdigest(),
                "source_row": line_number,
            })
            stats["kept_rows"] += 1
        except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as exc:
            stats["invalid_rows_removed"] += 1
            if stats["invalid_rows_removed"] > 100:
                raise RuntimeError(
                    f"more than 100 invalid rows in {split_name}; stop for manual investigation"
                ) from exc
    if not rows:
        raise RuntimeError(f"no valid rows produced for {split_name}")
    return rows, stats


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    payload = "".join(
        json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
        for row in rows
    ).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return sha256_bytes(payload)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default=str(Path(__file__).resolve().parent / "gsm8k_openai_mit"))
    args = parser.parse_args()
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)

    license_bytes = download(LICENSE_SOURCE)
    license_text = license_bytes.decode("utf-8")
    if "MIT License" not in license_text or "Permission is hereby granted" not in license_text:
        raise PermissionError("pinned source repository no longer exposes the expected MIT license text")
    train_raw = download(TRAIN_SOURCE)
    test_raw = download(TEST_SOURCE)

    train_rows, train_stats = convert_split(train_raw, "train")
    validation_rows, validation_stats = convert_split(test_raw, "test")
    if {row["question_sha256"] for row in train_rows} & {row["question_sha256"] for row in validation_rows}:
        raise RuntimeError("normalized question leakage between train and test splits detected")

    train_sha = write_jsonl(output / "train.jsonl", train_rows)
    validation_sha = write_jsonl(output / "validation.jsonl", validation_rows)
    (output / "LICENSE").write_bytes(license_bytes)

    manifest = {
        "schema_version": 1,
        "dataset_id": DATASET_ID,
        "source": {
            "repository": SOURCE_REPO,
            "revision": SOURCE_REVISION,
            "train_path": TRAIN_SOURCE,
            "validation_path": TEST_SOURCE,
            "validation_split_name": "test",
            "license_id": "MIT",
            "license_path": LICENSE_SOURCE,
            "license_sha256": sha256_bytes(license_bytes),
            "license_url": f"https://github.com/{SOURCE_REPO}/blob/{SOURCE_REVISION}/{LICENSE_SOURCE}",
            "dataset_url": f"https://github.com/{SOURCE_REPO}/tree/{SOURCE_REVISION}/grade_school_math/data",
        },
        "train": {**train_stats, "sha256": train_sha},
        "validation": {**validation_stats, "sha256": validation_sha},
        "deduplication": "NFKC + casefold + whitespace normalization of question",
        "calculation_validation": "restricted AST arithmetic check for every source <<lhs=rhs>> annotation; calculator markers removed from model targets while natural-language arithmetic is retained",
        "validation_policy": "original upstream test split; never used for optimizer updates",
        "generated_at_utc": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(),
        "training_approval": "owner-directed internal research only; commercial training and public redistribution disabled",
    }
    (output / "dataset_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "status": "GSM8K_PREPARED",
        "dataset_id": DATASET_ID,
        "train_rows": len(train_rows),
        "validation_rows": len(validation_rows),
        "train_sha256": train_sha,
        "validation_sha256": validation_sha,
        "train_stats": train_stats,
        "validation_stats": validation_stats,
        "license": "MIT",
        "source_revision": SOURCE_REVISION,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
