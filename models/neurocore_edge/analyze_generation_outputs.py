#!/usr/bin/env python3
"""Read-only, format-tolerant audit of paired GSM8K generation reports.

Preserves strict GSM8K-marker metrics and reports secondary candidates from
LaTeX boxes or explicit final-answer sentences. It intentionally does not
guess from arbitrary numbers in a response.
"""
from __future__ import annotations

import argparse
import json
import re
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

NUMBER = r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
NUMBER_RE = re.compile(rf"(?<![A-Za-z0-9_])({NUMBER})(?![A-Za-z0-9_])")
STRICT_RE = re.compile(rf"####\s*({NUMBER})\s*$")
BOXED_RE = re.compile(rf"\\boxed\s*\{{\s*({NUMBER})\s*\}}")
ANSWER_CUES = re.compile(
    r"\b(?:therefore|thus|hence|so|in conclusion|final answer|the answer|"
    r"answer is|in total|altogether|together|remaining|left|total|"
    r"needs?|uses?|got|gets?|there (?:are|is)|there (?:were|was))\b",
    re.IGNORECASE,
)


def norm(value: str) -> Decimal:
    try:
        parsed = Decimal(value.replace(",", "").strip())
    except InvalidOperation as exc:
        raise ValueError(f"not a decimal number: {value!r}") from exc
    if not parsed.is_finite():
        raise ValueError("non-finite number")
    return parsed.normalize()


def split_segments(text: str) -> list[str]:
    pieces: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if line:
            pieces.extend(x.strip() for x in re.split(r"(?<=[.!?])\s+", line) if x.strip())
    return pieces


def extract_candidate(text: str) -> dict[str, Any]:
    source = text or ""
    strict = list(STRICT_RE.finditer(source.strip()))
    if strict:
        return {"candidate": strict[-1].group(1).replace(",", ""),
                "method": "strict_gsm8k_marker", "confidence": "high"}
    boxed = list(BOXED_RE.finditer(source))
    if boxed:
        return {"candidate": boxed[-1].group(1).replace(",", ""),
                "method": "latex_boxed", "confidence": "high"}

    segments = split_segments(source)
    if segments:
        last = segments[-1]
        cues = list(ANSWER_CUES.finditer(last))
        nums = list(NUMBER_RE.finditer(last))
        if cues and nums:
            preceding = [cue for cue in cues if cue.end() <= nums[-1].start()]
            if preceding and nums[-1].start() - preceding[-1].end() <= 120:
                return {"candidate": nums[-1].group(1).replace(",", ""),
                        "method": "answer_cue_statement", "confidence": "medium",
                        "evidence": last[-280:]}
        if "=" in last:
            rhs = last.rsplit("=", 1)[-1]
            rhs_nums = NUMBER_RE.findall(rhs)
            if rhs_nums:
                return {"candidate": rhs_nums[-1].replace(",", ""),
                        "method": "terminal_equation_rhs", "confidence": "medium",
                        "evidence": last[-280:]}

    return {"candidate": None, "method": "unparsed", "confidence": "none",
            "evidence": segments[-1][-280:] if segments else ""}


def audit_pair(base: dict[str, Any], pilot: dict[str, Any]) -> dict[str, Any]:
    base_examples = {item["id"]: item for item in base["examples"]}
    pilot_examples = {item["id"]: item for item in pilot["examples"]}
    if list(base_examples) != list(pilot_examples):
        raise ValueError("base and pilot evaluated IDs/order differ")
    if base.get("validation_sha256") != pilot.get("validation_sha256"):
        raise ValueError("base and pilot validation hashes differ")
    if base.get("tokenizer_vocab_sha256") != pilot.get("tokenizer_vocab_sha256"):
        raise ValueError("base and pilot tokenizer fingerprints differ")

    rows = []
    for example_id, b in base_examples.items():
        p = pilot_examples[example_id]
        if b.get("prompt_sha256") != p.get("prompt_sha256"):
            raise ValueError(f"prompt hash mismatch for {example_id}")
        if norm(str(b["gold_answer"])) != norm(str(p["gold_answer"])):
            raise ValueError(f"gold answer mismatch for {example_id}")
        bc = extract_candidate(b.get("generated_text", ""))
        pc = extract_candidate(p.get("generated_text", ""))
        gold = norm(str(b["gold_answer"]))
        bc_ok = bc["candidate"] is not None and norm(bc["candidate"]) == gold
        pc_ok = pc["candidate"] is not None and norm(pc["candidate"]) == gold
        rows.append({
            "id": example_id, "gold_answer": str(b["gold_answer"]),
            "base_strict_candidate": b.get("predicted_answer"),
            "base_flexible_candidate": bc["candidate"],
            "base_extraction_method": bc["method"],
            "base_flexible_exact": bool(bc_ok), "base_evidence": bc.get("evidence", ""),
            "pilot_strict_candidate": p.get("predicted_answer"),
            "pilot_flexible_candidate": pc["candidate"],
            "pilot_extraction_method": pc["method"],
            "pilot_flexible_exact": bool(pc_ok), "pilot_evidence": pc.get("evidence", ""),
            "base_tokens": b.get("generated_tokens"),
            "pilot_tokens": p.get("generated_tokens"),
            "pilot_hit_budget": p.get("hit_generation_token_limit", False),
        })

    n = len(rows)
    bp = sum(r["base_flexible_candidate"] is not None for r in rows)
    pp = sum(r["pilot_flexible_candidate"] is not None for r in rows)
    bc = sum(r["base_flexible_exact"] for r in rows)
    pc = sum(r["pilot_flexible_exact"] for r in rows)
    return {
        "status": "READ_ONLY_FORMAT_TOLERANT_REANALYSIS_COMPLETED",
        "source_validation_sha256": base.get("validation_sha256"),
        "source_tokenizer_fingerprint": base.get("tokenizer_vocab_sha256"),
        "examples_evaluated": n,
        "strict_original": {
            "base_correct": base.get("examples_with_exact_match"),
            "pilot_correct": pilot.get("examples_with_exact_match"),
            "base_parse_rate": base.get("answer_parse_rate"),
            "pilot_parse_rate": pilot.get("answer_parse_rate"),
        },
        "format_tolerant_secondary": {
            "base_parseable": bp, "pilot_parseable": pp,
            "base_exact_matches": bc, "pilot_exact_matches": pc,
            "base_accuracy_on_all_examples": bc / n if n else 0,
            "pilot_accuracy_on_all_examples": pc / n if n else 0,
            "base_accuracy_when_parsed": bc / bp if bp else None,
            "pilot_accuracy_when_parsed": pc / pp if pp else None,
        },
        "interpretation": (
            "Secondary heuristic extraction, not a replacement for strict GSM8K scoring. "
            "Medium-confidence candidates require manual spot-checking. This 16-example "
            "diagnostic is not statistically powered. No model inference or training "
            "was performed by this reanalysis."
        ),
        "examples": rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-report", required=True)
    ap.add_argument("--pilot-report", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    base = json.loads(Path(args.base_report).read_text(encoding="utf-8"))
    pilot = json.loads(Path(args.pilot_report).read_text(encoding="utf-8"))
    report = audit_pair(base, pilot)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "examples"}, indent=2))
    for row in report["examples"]:
        print(f"{row['id']}: gold={row['gold_answer']} base={row['base_flexible_candidate']} "
              f"({row['base_extraction_method']}, correct={row['base_flexible_exact']}) "
              f"pilot={row['pilot_flexible_candidate']} ({row['pilot_extraction_method']}, "
              f"correct={row['pilot_flexible_exact']})")


if __name__ == "__main__":
    main()
