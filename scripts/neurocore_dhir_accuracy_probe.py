#!/usr/bin/env python3
"""Accuracy-focused Dhīr-2B CPU A/B test: original prompt vs evidence-first prompting."""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import tempfile
import time
import unicodedata
from pathlib import Path

from transformers import AutoTokenizer

CASES = [
    {"id":"hi_capital","note":"संदर्भ तथ्य: भारत की राजधानी नई दिल्ली है।","question":"भारत की राजधानी क्या है? केवल शहर का नाम लिखें।","pattern":r"(?:नई दिल्ली|दिल्ली)"},
    {"id":"hi_arithmetic","note":"गणना संदर्भ: गोदाम में 20 डिब्बे थे, 5 हटाए गए और 8 नए डिब्बे रखे गए।","question":"अब कुल कितने डिब्बे हैं? केवल संख्या लिखें।","pattern":r"(?:23|उत्तर 23 है|कुल 23 डिब्बे)"},
    {"id":"hi_water_formula","note":"विज्ञान संदर्भ: जल के प्रत्येक अणु में दो हाइड्रोजन परमाणु और एक ऑक्सीजन परमाणु होता है।","question":"जल का रासायनिक सूत्र क्या है? केवल सूत्र लिखें।","pattern":r"(?:h2o|जल का रासायनिक सूत्र h2o है)"},
    {"id":"hi_mars","note":"खगोल विज्ञान संदर्भ: मंगल की सतह पर लौह ऑक्साइड के कारण इसे लाल ग्रह कहा जाता है।","question":"किस ग्रह को लाल ग्रह कहा जाता है? केवल ग्रह का नाम लिखें।","pattern":r"(?:मंगल|मंगल को लाल ग्रह कहा जाता है)"},
    {"id":"en_photosynthesis","note":"Reference: During photosynthesis, green plants absorb carbon dioxide from the atmosphere.","question":"Which gas do plants absorb during photosynthesis? Give only the gas name.","pattern":r"carbon dioxide"},
    {"id":"en_water_formula","note":"Reference: A water molecule contains two hydrogen atoms bonded to one oxygen atom.","question":"What is the chemical formula of water? Reply with only the formula.","pattern":r"h2o"},
    {"id":"en_pacific","note":"Reference: The Pacific Ocean is the largest ocean on Earth.","question":"Which is the largest ocean on Earth? Give only its name.","pattern":r"(?:the )?pacific ocean(?: is the largest ocean on earth)?"},
    {"id":"en_oxygen_symbol","note":"Reference: Oxygen has the chemical symbol O and atomic number 8.","question":"What is the chemical symbol for oxygen? Give only the symbol.","pattern":r"(?:o|oxygen has the chemical symbol o|oxygen is represented by the symbol o)"},
]

ACCURACY_SYSTEM = (
    "You are a careful, evidence-grounded assistant. Use only the facts in the reference. "
    "Answer the exact question, not a nearby question. For arithmetic, identify the starting "
    "amount, subtract what was removed, add what was added, and verify the result once before "
    "answering. Do not guess. Do not repeat the question or reference. Return only the requested "
    "answer, in the requested language and format. If the reference is insufficient, say so briefly."
)


def normalize_answer(value: str) -> str:
    """Preserve Unicode combining marks, including Devanagari matras."""
    value = unicodedata.normalize("NFKC", value).casefold()
    kept = []
    for char in value:
        category = unicodedata.category(char)
        kept.append(char if category[0] in {"L", "M", "N"} or char.isspace() else " ")
    return " ".join("".join(kept).split())


def render_prompt(tokenizer, note: str, question: str, improved: bool) -> str:
    label = "\nप्रश्न: " if not question.isascii() else "\nQuestion: "
    messages = []
    if improved:
        messages.append({"role": "system", "content": ACCURACY_SYSTEM})
    messages.append({"role": "user", "content": note + label + question})
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def extract_generation(stdout: str) -> str:
    clean = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", stdout)
    generated = clean.split(" [end of text]", 1)[0].strip()
    generated = re.sub(r"(?m)^Loading model\.\.\.\s*", "", generated).strip()
    if not generated:
        raise RuntimeError("llama-completion returned no generated text")
    return generated


def timed_generation(command: list[str], timeout: int) -> tuple[str, float, int]:
    with tempfile.NamedTemporaryFile(mode="w+", encoding="utf-8", delete=False) as timing:
        timing_path = Path(timing.name)
    started = time.perf_counter()
    try:
        proc = subprocess.run(
            ["/usr/bin/time", "-f", "%M", "-o", str(timing_path), *command],
            text=True, encoding="utf-8", errors="replace",
            capture_output=True, timeout=timeout, check=False,
        )
        elapsed = time.perf_counter() - started
        raw = timing_path.read_text(encoding="utf-8").strip()
        peak_rss_kb = int(raw.splitlines()[-1]) if raw else 0
        if proc.returncode != 0:
            raise RuntimeError(f"Dhīr generation failed (exit {proc.returncode}): {proc.stderr[-2500:]}")
        return extract_generation(proc.stdout), elapsed, peak_rss_kb
    finally:
        timing_path.unlink(missing_ok=True)


def run_variant(args, tokenizer, improved: bool) -> dict:
    rows = []
    for case in CASES:
        prompt = render_prompt(tokenizer, case["note"], case["question"], improved)
        prompt_tokens = len(tokenizer(prompt, add_special_tokens=True)["input_ids"])
        context = min(args.max_context, prompt_tokens + args.output_tokens + 64)
        command = [
            args.llama_completion, "-m", args.gguf, "-p", prompt,
            "-n", str(args.output_tokens), "-t", str(args.threads),
            "--ctx-size", str(context), "-b", "256", "-ub", "64",
            "--temp", "0", "--seed", "42", "--simple-io",
            "--no-display-prompt", "-no-cnv", "--single-turn",
        ]
        samples = []
        for _ in range(args.repeats):
            generated, elapsed, rss = timed_generation(command, args.timeout)
            normalized = normalize_answer(generated)
            passed = bool(re.fullmatch(case["pattern"], normalized))
            samples.append({
                "raw_answer": generated,
                "normalized_answer": normalized,
                "strict_match": passed,
                "elapsed_seconds": round(elapsed, 3),
                "peak_rss_kb": rss,
            })
        rows.append({
            "case": case["id"],
            "prompt_tokens": prompt_tokens,
            "context_limit": context,
            "expected_pattern": case["pattern"],
            "samples": samples,
            "stable_answer": len({x["normalized_answer"] for x in samples}) == 1,
            "strict_passes": sum(x["strict_match"] for x in samples),
        })
    total = sum(row["strict_passes"] for row in rows)
    return {
        "variant": "accuracy_system_prompt" if improved else "original_user_only_prompt",
        "strict_correct": total,
        "strict_total": len(rows) * args.repeats,
        "cases": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--gguf", required=True)
    parser.add_argument("--llama-completion", required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--output-tokens", type=int, default=32)
    parser.add_argument("--max-context", type=int, default=16384)
    parser.add_argument("--timeout", type=int, default=7200)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.repeats < 1 or args.output_tokens < 8:
        parser.error("repeats must be positive and output-tokens must be at least 8")

    checks = {
        "नई दिल्ली": "नई दिल्ली",
        "मंगल को लाल ग्रह कहा जाता है।": "मंगल को लाल ग्रह कहा जाता है",
        "जल का रासायनिक सूत्र H2O है।": "जल का रासायनिक सूत्र h2o है",
    }
    for source, expected in checks.items():
        actual = normalize_answer(source)
        if actual != expected:
            raise RuntimeError(f"Unicode normalization self-test failed: {source!r} -> {actual!r}")

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=False)
    if not getattr(tokenizer, "chat_template", None):
        raise RuntimeError("Dhīr tokenizer has no chat template")
    baseline = run_variant(args, tokenizer, improved=False)
    accuracy = run_variant(args, tokenizer, improved=True)
    report = {
        "status": "DHIR2B_ACCURACY_AB_COMPLETE",
        "model": "zenteiq-ai/Dhir-2B",
        "revision": "7cbe444cd1e45e25197cfa0f683b2cb575858169",
        "hardware": "GitHub-hosted ubuntu-24.04 CPU runner; no GPU",
        "threads": args.threads,
        "repeats_per_case": args.repeats,
        "output_token_budget": args.output_tokens,
        "method": (
            "Same immutable BF16 Dhīr-2B GGUF, tokenizer, decoding settings and eight QA cases. "
            "Only the prompt role/instruction changes. Strict match preserves Unicode combining "
            "marks and uses case-specific complete-answer patterns. No weights are trained or changed."
        ),
        "scoring_self_tests": "passed",
        "summary": {
            "original_prompt": f"{baseline['strict_correct']}/{baseline['strict_total']}",
            "accuracy_system_prompt": f"{accuracy['strict_correct']}/{accuracy['strict_total']}",
        },
        "original": baseline,
        "accuracy_prompt": accuracy,
        "decision_rule": (
            "Adopt the accuracy prompt only if it improves correct answers without introducing "
            "new failures on the eight-case suite; otherwise keep the original prompt. "
            "This small suite is diagnostic, not a broad capability claim."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
