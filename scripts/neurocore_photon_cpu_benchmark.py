#!/usr/bin/env python3
"""Reproducible cold-start CPU comparison: Dhīr GGUF vs PHOTON portable bundle."""
from __future__ import annotations

import argparse
import difflib
import json
import re
import subprocess
import sys
import tempfile
import time
import unicodedata
from pathlib import Path

from transformers import AutoTokenizer

FILLER = (
    "यह पृष्ठभूमि अभिलेख केवल संदर्भ के लिए है। पुराने रिकॉर्ड में मौसम, "
    "कृषि, पुस्तकालय, परिवहन, ऊर्जा, जल प्रबंधन और स्थानीय प्रशासन से जुड़ी "
    "सामान्य सूचनाएँ दी गई हैं। इस अनुच्छेद में प्रश्न का उत्तर नहीं बदला गया है। "
)
CASES = [
    {
        "id": "hi_capital_256", "target": 256,
        "note": "दस्तावेज़ की मुख्य सूचना: भारत की राजधानी नई दिल्ली है।",
        "question": "दस्तावेज़ के अनुसार भारत की राजधानी क्या है? केवल शहर का नाम लिखें।",
        "aliases": ["नई दिल्ली", "दिल्ली", "New Delhi"],
    },
    {
        "id": "hi_capital_1024", "target": 1024,
        "note": "दस्तावेज़ की मुख्य सूचना: भारत की राजधानी नई दिल्ली है।",
        "question": "दस्तावेज़ के अनुसार भारत की राजधानी क्या है? केवल शहर का नाम लिखें।",
        "aliases": ["नई दिल्ली", "दिल्ली", "New Delhi"],
    },
    {
        "id": "hi_capital_4096", "target": 4096,
        "note": "दस्तावेज़ की मुख्य सूचना: भारत की राजधानी नई दिल्ली है।",
        "question": "दस्तावेज़ के अनुसार भारत की राजधानी क्या है? केवल शहर का नाम लिखें।",
        "aliases": ["नई दिल्ली", "दिल्ली", "New Delhi"],
    },
    {
        "id": "hi_arithmetic_1024", "target": 1024,
        "note": "गणना अभिलेख: एक गोदाम में 20 डिब्बे थे। 5 डिब्बे हटाए गए और फिर 8 नए डिब्बे रखे गए।",
        "question": "अब गोदाम में कुल कितने डिब्बे हैं? केवल संख्या लिखें।",
        "aliases": ["23"],
    },
    {
        "id": "en_photosynthesis_1024", "target": 1024,
        "note": "Reference note: During photosynthesis, green plants absorb carbon dioxide from the atmosphere and use light energy.",
        "question": "Which gas do plants absorb from the atmosphere during photosynthesis? Give a short answer.",
        "aliases": ["carbon dioxide", "co2"],
    },
    {
        "id": "en_water_formula_1024", "target": 1024,
        "note": "Science reference note: A water molecule contains two hydrogen atoms chemically bonded to one oxygen atom.",
        "question": "What is the chemical formula of water? Reply with only the formula.",
        "aliases": ["h2o"],
    },
]

CAL_TRAIN = [
    ("हिंदी संदर्भ: जल संरक्षण में वर्षा जल संचयन, रिसाव की मरम्मत और पानी का पुन: उपयोग शामिल हैं।", "जल संरक्षण के तीन उपाय वर्षा जल संचयन, रिसाव की मरम्मत और पानी का पुन: उपयोग हैं।"),
    ("हिंदी संदर्भ: पौधे प्रकाश संश्लेषण में सूर्य के प्रकाश, पानी और कार्बन डाइऑक्साइड का उपयोग करते हैं।", "प्रकाश संश्लेषण में पौधे प्रकाश ऊर्जा को रासायनिक ऊर्जा में बदलते हैं।"),
    ("हिंदी संदर्भ: पृथ्वी सूर्य की परिक्रमा लगभग 365 दिन और छह घंटे में पूरी करती है।", "पृथ्वी सूर्य की एक परिक्रमा लगभग 365 दिन और छह घंटे में पूरी करती है।"),
    ("हिंदी संदर्भ: भारत का संविधान 26 जनवरी 1950 को लागू हुआ था।", "भारत का संविधान 26 जनवरी 1950 को लागू हुआ था।"),
    ("English reference: The Pacific Ocean is the largest and deepest ocean on Earth.", "The Pacific Ocean is the largest ocean on Earth."),
    ("English reference: Water freezes at zero degrees Celsius under standard atmospheric pressure.", "Water freezes at zero degrees Celsius under standard atmospheric pressure."),
    ("English reference: The human heart circulates blood through the body's blood vessels.", "The heart pumps blood through the body."),
    ("English reference: A triangle has three sides and the sum of its interior angles is 180 degrees in Euclidean geometry.", "A triangle has three sides and its interior angles sum to 180 degrees."),
]
CAL_VALIDATION = [
    ("हिंदी संदर्भ: सौर ऊर्जा सूर्य से प्राप्त होती है और सौर पैनल इसे विद्युत ऊर्जा में बदल सकते हैं।", "सौर पैनल सूर्य के प्रकाश को विद्युत ऊर्जा में बदलते हैं।"),
    ("हिंदी संदर्भ: भारत की राजधानी नई दिल्ली है और यह राष्ट्रीय राजधानी क्षेत्र में स्थित है।", "भारत की राजधानी नई दिल्ली है।"),
    ("English reference: The boiling point of pure water is 100 degrees Celsius at standard sea-level pressure.", "Pure water boils at 100 degrees Celsius at standard sea-level pressure."),
    ("English reference: Mars is often called the Red Planet because iron minerals in its soil oxidize.", "Mars is called the Red Planet because of iron oxide on its surface."),
]


def token_count(tokenizer, text: str) -> int:
    return len(tokenizer(text, add_special_tokens=True)["input_ids"])


def make_prompt(tokenizer, note: str, question: str, target: int) -> tuple[str, int]:
    prompt = note + "\n"
    tail = "\nQuestion: " + question if question.isascii() else "\nप्रश्न: " + question
    filler = FILLER if not question.isascii() else (
        "This background record contains general notes about weather, agriculture, "
        "libraries, transport, energy, water management and local administration. "
        "It does not change the fact stated in the reference note. "
    )
    # Estimate with tokenizer in batches, then verify the assembled prompt.
    filler_tokens = max(1, token_count(tokenizer, filler))
    missing = max(0, target - token_count(tokenizer, prompt + tail))
    repetitions = missing // filler_tokens
    candidate = prompt + filler * repetitions + tail
    while token_count(tokenizer, candidate) < target:
        repetitions += 1
        candidate = prompt + filler * repetitions + tail
    return candidate, token_count(tokenizer, candidate)


def normalized(text: str) -> str:
    value = unicodedata.normalize("NFKC", text).casefold()
    value = re.sub(r"[^\w\s]+", " ", value, flags=re.UNICODE)
    return " ".join(value.split())


def timed(command: list[str], *, input_text: str | None, timeout: int) -> tuple[subprocess.CompletedProcess, float, int]:
    with tempfile.NamedTemporaryFile(mode="w+", encoding="utf-8", delete=False) as timing:
        timing_path = Path(timing.name)
    started = time.perf_counter()
    try:
        proc = subprocess.run(
            ["/usr/bin/time", "-f", "%M", "-o", str(timing_path), *command],
            input=input_text, text=True, encoding="utf-8", errors="replace",
            capture_output=True, timeout=timeout, check=False,
        )
        elapsed = time.perf_counter() - started
        raw = timing_path.read_text(encoding="utf-8").strip()
        peak_rss_kb = int(raw.splitlines()[-1]) if raw else 0
        return proc, elapsed, peak_rss_kb
    finally:
        timing_path.unlink(missing_ok=True)


def read_calibration(bundle_path: str, report_path: str) -> dict:
    report = Path(report_path)
    if report.is_file():
        return json.loads(report.read_text(encoding="utf-8"))
    import struct
    with Path(bundle_path).open("rb") as stream:
        prefix = stream.read(16)
        if len(prefix) != 16 or prefix[:8] != b"PHOTON1\n":
            raise ValueError("Invalid PHOTON v1 bundle header")
        header_size = struct.unpack("<Q", prefix[8:])[0]
        if not 1 <= header_size <= 128 * 1024:
            raise ValueError("Invalid PHOTON bundle manifest length")
        manifest = json.loads(stream.read(header_size))
    runtime = manifest.get("runtime", {})
    calibration = runtime.get("calibration")
    if not calibration:
        raise ValueError("PHOTON bundle contains no calibration metadata")
    return {
        "source": "embedded PHOTON bundle manifest",
        "calibration": calibration,
        "hierarchy": {
            key: runtime.get("hierarchy", {}).get(key)
            for key in ("chunk", "tail", "prefix", "rank", "retrieval_tokens",
                        "source_sha256", "weights_sha256")
        },
        "source_model": runtime.get("source", {}),
    }


def run_benchmark(args) -> dict:
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=False)
    rows = []
    for case in CASES:
        prompt, actual_prompt_tokens = make_prompt(
            tokenizer, case["note"], case["question"], case["target"]
        )
        context = min(args.max_context, actual_prompt_tokens + args.output_tokens + 32)
        base_command = [
            args.llama_cli, "-m", args.gguf, "-p", prompt,
            "-n", str(args.output_tokens), "-t", str(args.threads),
            "--ctx-size", str(context), "-b", "256", "-ub", "64",
            "--temp", "0", "--seed", "42", "--simple-io", "--no-display-prompt",
        ]
        base, base_seconds, base_rss = timed(base_command, input_text=None, timeout=args.timeout)
        if base.returncode != 0:
            raise RuntimeError(f"Dhīr baseline failed for {case['id']}: {base.stderr[-3000:]}")
        base_text = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", base.stdout).strip()
        base_tokens = len(tokenizer.encode(base_text, add_special_tokens=False))

        photon_command = [
            sys.executable, args.converter, "--worker", args.worker, "run",
            args.bundle, "--device", "cpu", "--threads", str(args.threads),
            "--max-tokens", str(args.output_tokens),
        ]
        photon, photon_seconds, photon_rss = timed(
            photon_command, input_text=prompt, timeout=args.timeout
        )
        if photon.returncode != 0:
            raise RuntimeError(f"PHOTON generation failed for {case['id']}: {photon.stderr[-3000:]}")
        try:
            photon_result = json.loads(photon.stdout.strip().splitlines()[-1])
        except Exception as exc:
            raise RuntimeError(f"PHOTON returned malformed JSON for {case['id']}: {photon.stdout[-2000:]}") from exc
        photon_text = str(photon_result.get("text", "")).strip()
        photon_tokens = len(photon_result.get("tokens", []))
        if photon_tokens < 1:
            raise RuntimeError(f"PHOTON generated no tokens for {case['id']}")

        base_norm, photon_norm = normalized(base_text), normalized(photon_text)
        aliases = [normalized(x) for x in case["aliases"]]
        rows.append({
            "case": case["id"],
            "target_prompt_tokens": case["target"],
            "actual_prompt_tokens": actual_prompt_tokens,
            "context_limit": context,
            "output_budget": args.output_tokens,
            "dhir_baseline": {
                "wall_seconds_cold_start_including_load": round(base_seconds, 3),
                "peak_rss_kb": base_rss,
                "output_tokens_from_tokenizer": base_tokens,
                "text": base_text,
                "expected_answer_substring_found": any(x in base_norm for x in aliases),
            },
            "photon_hiergen": {
                "wall_seconds_cold_start_including_load": round(photon_seconds, 3),
                "peak_rss_kb": photon_rss,
                "generated_tokens": photon_tokens,
                "prefill_chunks": photon_result.get("prefill_chunks"),
                "recursive_updates": photon_result.get("recursive_updates"),
                "max_local_positions": photon_result.get("max_local_positions"),
                "text": photon_text,
                "expected_answer_substring_found": any(x in photon_norm for x in aliases),
            },
            "photon_to_dhir_wall_speed_ratio": round(base_seconds / max(photon_seconds, 1e-9), 4),
            "normalized_output_similarity": round(
                difflib.SequenceMatcher(None, base_norm, photon_norm).ratio(), 4
            ),
        })

    speed_ratios = [row["photon_to_dhir_wall_speed_ratio"] for row in rows]
    base_correct = sum(row["dhir_baseline"]["expected_answer_substring_found"] for row in rows)
    photon_correct = sum(row["photon_hiergen"]["expected_answer_substring_found"] for row in rows)
    return {
        "status": "DHIR2B_PHOTON_CPU_GENERATION_BENCHMARK_COMPLETE",
        "model": args.model_id,
        "revision": args.revision,
        "hardware": "GitHub-hosted ubuntu-24.04 CPU runner; no GPU",
        "threads": args.threads,
        "method": "same unsplit BF16 GGUF and raw prompts; cold-start wall time includes process startup and model loading; peak RSS measured per process with /usr/bin/time",
        "important_limit": "This is a small controlled diagnostic, not a broad capability benchmark or proof of production performance.",
        "calibration": read_calibration(args.bundle, args.calibration_report),
        "summary": {
            "cases": len(rows),
            "mean_photon_to_dhir_cold_wall_speed_ratio": round(sum(speed_ratios) / len(speed_ratios), 4),
            "dhir_expected_answer_substring_hits": base_correct,
            "photon_expected_answer_substring_hits": photon_correct,
            "quality_rule": "Substring hits are a loose diagnostic only; output similarity and manual review are also required.",
        },
        "cases_detail": rows,
    }


def prepare_calibration(args) -> None:
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=False)
    filler_hi = "इस अनुच्छेद में अतिरिक्त सामान्य जानकारी है और यह ऊपर दिए गए तथ्य को नहीं बदलती। "
    filler_en = "This additional background paragraph does not change the reference fact stated above. "
    def write(path: Path, rows):
        data = []
        for note, response in rows:
            filler = filler_en if note.isascii() else filler_hi
            prompt = note + "\n"
            while token_count(tokenizer, prompt) < 96:
                prompt += filler
            prompt += "\nAnswer briefly using the reference information.\n" if note.isascii() else "\nऊपर दी गई जानकारी के आधार पर संक्षिप्त उत्तर दें।\n"
            count = token_count(tokenizer, prompt)
            if not 64 <= count < 512:
                raise ValueError(f"Calibration prompt outside allowed token range: {count}")
            data.append({"prompt": prompt, "response": response + "\n"})
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in data), encoding="utf-8")
        return len(data)
    print(json.dumps({
        "train_examples": write(args.train, CAL_TRAIN),
        "validation_examples": write(args.validation, CAL_VALIDATION),
    }, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare-calibration")
    prep.add_argument("--tokenizer", required=True)
    prep.add_argument("--train", type=Path, required=True)
    prep.add_argument("--validation", type=Path, required=True)
    bench = sub.add_parser("benchmark")
    bench.add_argument("--tokenizer", required=True)
    bench.add_argument("--model-id", default="zenteiq-ai/Dhir-2B")
    bench.add_argument("--revision", default="7cbe444cd1e45e25197cfa0f683b2cb575858169")
    bench.add_argument("--gguf", required=True)
    bench.add_argument("--bundle", required=True)
    bench.add_argument("--converter", required=True)
    bench.add_argument("--worker", required=True)
    bench.add_argument("--llama-cli", required=True)
    bench.add_argument("--calibration-report", required=True)
    bench.add_argument("--threads", type=int, default=4)
    bench.add_argument("--output-tokens", type=int, default=24)
    bench.add_argument("--max-context", type=int, default=16384)
    bench.add_argument("--timeout", type=int, default=7200)
    bench.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare-calibration":
        prepare_calibration(args)
        return
    report = run_benchmark(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
