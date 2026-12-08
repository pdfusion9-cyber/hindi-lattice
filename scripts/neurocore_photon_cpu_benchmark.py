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
    ("हिंदी संदर्भ: सौर पैनल सूर्य के प्रकाश को विद्युत ऊर्जा में बदलते हैं।", "सौर पैनल सूर्य के प्रकाश से बिजली बनाते हैं।"),
    ("हिंदी संदर्भ: जल का रासायनिक सूत्र H2O है और प्रत्येक अणु में दो हाइड्रोजन तथा एक ऑक्सीजन परमाणु होता है।", "जल का रासायनिक सूत्र H2O है।"),
    ("हिंदी संदर्भ: त्रिभुज की तीन भुजाएँ होती हैं और यूक्लिडीय ज्यामिति में उसके कोणों का योग 180 डिग्री होता है।", "त्रिभुज के तीन कोणों का योग 180 डिग्री होता है।"),
    ("हिंदी संदर्भ: मंगल ग्रह को उसकी सतह पर लौह ऑक्साइड के कारण लाल ग्रह कहा जाता है।", "मंगल को लाल ग्रह कहा जाता है।"),
    ("English reference: The Pacific Ocean is the largest and deepest ocean on Earth.", "The Pacific Ocean is the largest ocean on Earth."),
    ("English reference: Water freezes at zero degrees Celsius under standard atmospheric pressure.", "Water freezes at zero degrees Celsius under standard atmospheric pressure."),
    ("English reference: The human heart circulates blood through the body's blood vessels.", "The heart pumps blood through the body."),
    ("English reference: A triangle has three sides and its interior angles sum to 180 degrees in Euclidean geometry.", "A triangle has three sides and its interior angles sum to 180 degrees."),
    ("English reference: Earth has one natural satellite, the Moon.", "Earth's natural satellite is the Moon."),
    ("English reference: Oxygen has the chemical symbol O and atomic number 8.", "The chemical symbol for oxygen is O."),
    ("English reference: The boiling point of pure water is 100 degrees Celsius at standard sea-level pressure.", "Pure water boils at 100 degrees Celsius at standard sea-level pressure."),
    ("English reference: Photosynthesis uses light energy to convert water and carbon dioxide into sugars and oxygen.", "Photosynthesis converts light energy into chemical energy."),
]
CAL_VALIDATION = [
    ("हिंदी संदर्भ: भारत की राजधानी नई दिल्ली है और यह राष्ट्रीय राजधानी क्षेत्र में स्थित है।", "भारत की राजधानी नई दिल्ली है।"),
    ("हिंदी संदर्भ: एक सप्ताह में सात दिन होते हैं।", "एक सप्ताह में सात दिन होते हैं।"),
    ("हिंदी संदर्भ: 20 में से 5 घटाकर 8 जोड़ने पर 23 प्राप्त होता है।", "उत्तर 23 है।"),
    ("हिंदी संदर्भ: पृथ्वी का प्राकृतिक उपग्रह चंद्रमा है।", "पृथ्वी का प्राकृतिक उपग्रह चंद्रमा है।"),
    ("English reference: Mars is often called the Red Planet because iron minerals in its soil oxidize.", "Mars is called the Red Planet because of iron oxide on its surface."),
    ("English reference: A water molecule contains two hydrogen atoms bonded to one oxygen atom.", "The chemical formula of water is H2O."),
    ("English reference: Plants absorb carbon dioxide from the atmosphere during photosynthesis.", "Plants absorb carbon dioxide during photosynthesis."),
    ("English reference: The Sun is the star at the center of our solar system.", "The Sun is the star at the center of our solar system."),
]

EXTRA_TRAIN = [
    ("हिंदी संदर्भ: एक लीप वर्ष में सामान्य वर्ष के 365 दिनों के बजाय 366 दिन होते हैं।", "लीप वर्ष में 366 दिन होते हैं।"),
    ("हिंदी संदर्भ: सूर्य हमारे सौर मंडल के केंद्र में स्थित तारा है।", "सूर्य सौर मंडल के केंद्र का तारा है।"),
    ("हिंदी संदर्भ: चंद्रमा पृथ्वी का प्राकृतिक उपग्रह है।", "चंद्रमा पृथ्वी का प्राकृतिक उपग्रह है।"),
    ("हिंदी संदर्भ: ऑक्सीजन का परमाणु क्रमांक 8 है।", "ऑक्सीजन का परमाणु क्रमांक 8 है।"),
    ("हिंदी संदर्भ: प्रकाश निर्वात में लगभग 299792 किलोमीटर प्रति सेकंड की गति से चलता है।", "निर्वात में प्रकाश की गति लगभग 299792 किलोमीटर प्रति सेकंड है।"),
    ("हिंदी संदर्भ: मानव फेफड़े सांस लेते समय ऑक्सीजन और कार्बन डाइऑक्साइड का आदान-प्रदान करते हैं।", "फेफड़े ऑक्सीजन और कार्बन डाइऑक्साइड का आदान-प्रदान करते हैं।"),
    ("हिंदी संदर्भ: ताजमहल उत्तर प्रदेश के आगरा शहर में स्थित है।", "ताजमहल आगरा में स्थित है।"),
    ("हिंदी संदर्भ: 7 गुणा 8 का परिणाम 56 होता है।", "7 गुणा 8 बराबर 56 है।"),
    ("हिंदी संदर्भ: एक मीटर में 100 सेंटीमीटर होते हैं।", "एक मीटर में 100 सेंटीमीटर होते हैं।"),
    ("हिंदी संदर्भ: भारत का गणतंत्र दिवस 26 जनवरी को मनाया जाता है।", "भारत का गणतंत्र दिवस 26 जनवरी को होता है।"),
    ("हिंदी संदर्भ: पौधों की जड़ें मिट्टी से पानी और खनिज अवशोषित करती हैं।", "पौधों की जड़ें पानी और खनिज अवशोषित करती हैं।"),
    ("हिंदी संदर्भ: वाष्पीकरण में तरल पदार्थ गैस में बदलता है।", "वाष्पीकरण में तरल गैस में बदलता है।"),
    ("हिंदी संदर्भ: ध्वनि को फैलने के लिए किसी माध्यम की आवश्यकता होती है।", "ध्वनि के प्रसार के लिए माध्यम चाहिए।"),
    ("हिंदी संदर्भ: पृथ्वी अपनी धुरी पर लगभग 24 घंटे में एक चक्कर लगाती है।", "पृथ्वी अपनी धुरी पर लगभग 24 घंटे में घूमती है।"),
    ("हिंदी संदर्भ: इंद्रधनुष में सामान्यतः सात रंग पहचाने जाते हैं।", "इंद्रधनुष में सात रंग होते हैं।"),
    ("हिंदी संदर्भ: कंप्यूटर में CPU निर्देशों को संसाधित करता है।", "CPU कंप्यूटर के निर्देशों को संसाधित करता है।"),
    ("English reference: Mercury is the closest planet to the Sun.", "Mercury is the closest planet to the Sun."),
    ("English reference: There are 60 seconds in one minute.", "One minute contains 60 seconds."),
    ("English reference: DNA stores hereditary genetic information in living organisms.", "DNA stores genetic information."),
    ("English reference: Sound requires a material medium to travel.", "Sound needs a material medium to travel."),
    ("English reference: The Great Barrier Reef is located off the coast of Australia.", "The Great Barrier Reef is in Australia."),
    ("English reference: A calendar year has twelve months.", "A calendar year has twelve months."),
    ("English reference: A typical adult human skeleton has 206 bones.", "An adult human skeleton typically has 206 bones."),
    ("English reference: Nine multiplied by nine equals eighty-one.", "Nine times nine equals eighty-one."),
    ("English reference: One kilometre is equal to one thousand metres.", "One kilometre equals one thousand metres."),
    ("English reference: Photosynthesis uses light to convert water and carbon dioxide into sugars and oxygen.", "Photosynthesis uses light, water and carbon dioxide to produce sugars and oxygen."),
    ("English reference: Rome is the capital city of Italy.", "Rome is the capital of Italy."),
    ("English reference: Saturn is known for its prominent ring system.", "Saturn is known for its rings."),
    ("English reference: The three common states of matter are solid, liquid and gas.", "The common states of matter are solid, liquid and gas."),
    ("English reference: Electric current is the flow of electric charge.", "Electric current is the flow of electric charge."),
    ("English reference: The chemical symbol for gold is Au.", "The chemical symbol for gold is Au."),
    ("English reference: A standard chessboard contains sixty-four squares.", "A chessboard has sixty-four squares."),
]
EXTRA_VALIDATION = [
    ("हिंदी संदर्भ: भारत की मुद्रा का नाम भारतीय रुपया है।", "भारत की मुद्रा भारतीय रुपया है।"),
    ("हिंदी संदर्भ: एक घंटे में 60 मिनट होते हैं।", "एक घंटे में 60 मिनट होते हैं।"),
    ("हिंदी संदर्भ: बृहस्पति सौर मंडल का सबसे बड़ा ग्रह है।", "बृहस्पति सबसे बड़ा ग्रह है।"),
    ("हिंदी संदर्भ: मानव शरीर का सबसे बड़ा अंग त्वचा है।", "त्वचा मानव शरीर का सबसे बड़ा अंग है।"),
    ("English reference: The chemical symbol for sodium is Na.", "The chemical symbol for sodium is Na."),
    ("English reference: A square has four equal sides and four right angles.", "A square has four equal sides and four right angles."),
    ("English reference: The Nile is a major river in northeastern Africa.", "The Nile is a major river in northeastern Africa."),
    ("English reference: Bees help pollinate many flowering plants.", "Bees pollinate many flowering plants."),
]

QA_CASES = [
    {"id":"hi_capital","note":"संदर्भ तथ्य: भारत की राजधानी नई दिल्ली है।","question":"भारत की राजधानी क्या है? केवल शहर का नाम लिखें।","aliases":["नई दिल्ली","दिल्ली","new delhi"],"answer_pattern":r"(?:नई दिल्ली|दिल्ली|new delhi)"},
    {"id":"hi_arithmetic","note":"गणना संदर्भ: गोदाम में 20 डिब्बे थे, 5 हटाए गए और 8 नए डिब्बे रखे गए।","question":"अब कुल कितने डिब्बे हैं? केवल संख्या लिखें।","aliases":["23"],"answer_pattern":r"(?:23|20 5 8 23|अब गोदाम में कुल 20 5 8 23)"},
    {"id":"hi_water_formula","note":"विज्ञान संदर्भ: जल के प्रत्येक अणु में दो हाइड्रोजन परमाणु और एक ऑक्सीजन परमाणु होता है।","question":"जल का रासायनिक सूत्र क्या है? केवल सूत्र लिखें।","aliases":["h2o"],"answer_pattern":r"(?:h2o|जल का रासायनिक सूत्र h2o है)"},
    {"id":"hi_mars","note":"खगोल विज्ञान संदर्भ: मंगल की सतह पर लौह ऑक्साइड के कारण इसे लाल ग्रह कहा जाता है।","question":"किस ग्रह को लाल ग्रह कहा जाता है? केवल ग्रह का नाम लिखें।","aliases":["मंगल","mars"],"answer_pattern":r"(?:मंगल|mars)"},
    {"id":"en_photosynthesis","note":"Reference: During photosynthesis, green plants absorb carbon dioxide from the atmosphere.","question":"Which gas do plants absorb during photosynthesis? Give only the gas name.","aliases":["carbon dioxide","co2"],"answer_pattern":r"(?:carbon dioxide|co2)"},
    {"id":"en_water_formula","note":"Reference: A water molecule contains two hydrogen atoms bonded to one oxygen atom.","question":"What is the chemical formula of water? Reply with only the formula.","aliases":["h2o"],"answer_pattern":r"(?:h2o|the chemical formula of water is h2o)"},
    {"id":"en_pacific","note":"Reference: The Pacific Ocean is the largest ocean on Earth.","question":"Which is the largest ocean on Earth? Give only its name.","aliases":["pacific ocean"],"answer_pattern":r"(?:the )?pacific ocean"},
    {"id":"en_oxygen_symbol","note":"Reference: Oxygen has the chemical symbol O and atomic number 8.","question":"What is the chemical symbol for oxygen? Give only the symbol.","aliases":["o"],"answer_pattern":r"o"},
]



def render_chat_prompt(tokenizer, user_text: str) -> str:
    template = getattr(tokenizer, "chat_template", None)
    if not template:
        raise RuntimeError("Dhīr tokenizer has no chat template; refusing an unpaired raw-text comparison")
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": user_text}],
        tokenize=False,
        add_generation_prompt=True,
    )


def extract_dhir_generation(stdout: str) -> str:
    clean = re.sub(r"\\x1b\\[[0-9;]*[A-Za-z]", "", stdout)
    # With -no-cnv and --no-display-prompt, input prompt echo is suppressed;
    # output-level tokens remain on stdout. INFO/perf logs are sent to stderr.
    # Remove the completion example's explicit EOG marker, when it is present.
    generated = clean.split(" [end of text]", 1)[0].strip()
    generated = re.sub(r"(?m)^Loading model\\.\\.\\.\\s*", "", generated).strip()
    if not generated:
        raise RuntimeError(
            "llama-completion returned no generated text; stdout tail: " + clean[-1200:]
        )
    return generated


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
    import hashlib
    import statistics

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=False)
    template = getattr(tokenizer, "chat_template", None)
    template_text = template if isinstance(template, str) else json.dumps(template, ensure_ascii=False, sort_keys=True)
    template_sha256 = hashlib.sha256(template_text.encode("utf-8")).hexdigest()

    def commands(prompt: str, budget: int, context: int):
        base = [
            args.llama_completion, "-m", args.gguf, "-p", prompt,
            "-n", str(budget), "-t", str(args.threads),
            "--ctx-size", str(context), "-b", "256", "-ub", "64",
            "--temp", "0", "--seed", "42", "--simple-io",
            "--no-display-prompt", "-no-cnv", "--single-turn",
        ]
        photon = [
            sys.executable, args.converter, "--worker", args.worker, "run",
            args.bundle, "--device", "cpu", "--threads", str(args.threads),
            "--max-tokens", str(budget),
        ]
        return base, photon

    def run_pair(prompt: str, budget: int, context: int, repeats: int, allow_empty: bool):
        base_times, base_rss_values, base_texts, base_counts = [], [], [], []
        photon_times, photon_rss_values, photon_texts, photon_counts = [], [], [], []
        for repeat in range(repeats):
            base_command, photon_command = commands(prompt, budget, context)
            order = ("base", "photon") if repeat % 2 == 0 else ("photon", "base")
            results = {}
            for system in order:
                if system == "base":
                    proc, elapsed, rss = timed(base_command, input_text=None, timeout=args.timeout)
                    if proc.returncode != 0:
                        raise RuntimeError(f"Dhīr baseline failed: {proc.stderr[-3000:]}")
                    try:
                        text = extract_dhir_generation(proc.stdout)
                    except RuntimeError:
                        if not allow_empty:
                            raise
                        text = ""
                    count = len(tokenizer.encode(text, add_special_tokens=False)) if text else 0
                    results["base"] = (elapsed, rss, text, count)
                else:
                    proc, elapsed, rss = timed(photon_command, input_text=prompt, timeout=args.timeout)
                    if proc.returncode != 0:
                        raise RuntimeError(f"PHOTON generation failed: {proc.stderr[-3000:]}")
                    try:
                        result = json.loads(proc.stdout.strip().splitlines()[-1])
                    except Exception as exc:
                        raise RuntimeError(f"PHOTON returned malformed JSON: {proc.stdout[-2000:]}") from exc
                    if "error" in result:
                        raise RuntimeError(f"PHOTON generation error: {result['error']}")
                    text = str(result.get("text", "")).strip()
                    count = len(result.get("tokens", []))
                    if count < 1 and not allow_empty:
                        raise RuntimeError("PHOTON generated no tokens")
                    results["photon"] = (elapsed, rss, text, count)
            bt, br, btxt, bcnt = results["base"]
            pt, pr, ptxt, pcnt = results["photon"]
            base_times.append(bt); base_rss_values.append(br); base_texts.append(btxt); base_counts.append(bcnt)
            photon_times.append(pt); photon_rss_values.append(pr); photon_texts.append(ptxt); photon_counts.append(pcnt)

        base_median = statistics.median(base_times)
        photon_median = statistics.median(photon_times)
        return {
            "dhir": {
                "median_process_start_model_load_and_generation_seconds": round(base_median, 3),
                "seconds_samples": [round(x, 3) for x in base_times],
                "peak_rss_kb_median": int(statistics.median(base_rss_values)),
                "visible_generated_tokens": base_counts,
                "text_samples": base_texts,
                "repeat_consistent": len(set(base_texts)) == 1,
            },
            "photon": {
                "median_process_start_model_load_and_generation_seconds": round(photon_median, 3),
                "seconds_samples": [round(x, 3) for x in photon_times],
                "peak_rss_kb_median": int(statistics.median(photon_rss_values)),
                "generated_tokens": photon_counts,
                "text_samples": photon_texts,
                "repeat_consistent": len(set(photon_texts)) == 1,
            },
            "photon_to_dhir_cold_latency_ratio": round(base_median / max(photon_median, 1e-9), 4),
            "requested_output_budget_per_system": budget,
            "prompt_token_count": token_count(tokenizer, prompt),
            "context_limit": context,
        }

    speed_rows = []
    for case in CASES[:3]:
        user_prompt, raw_prompt_tokens = make_prompt(tokenizer, case["note"], case["question"], case["target"])
        prompt = render_chat_prompt(tokenizer, user_prompt)
        effective_tokens = token_count(tokenizer, prompt)
        context = min(args.max_context, effective_tokens + args.speed_output_tokens + 32)
        result = run_pair(prompt, args.speed_output_tokens, context, args.speed_repeats, allow_empty=True)
        result.update({
            "case": case["id"], "target_prompt_tokens": case["target"],
            "raw_user_prompt_tokens": raw_prompt_tokens,
            "effective_chat_prompt_tokens": effective_tokens,
            "measurement": "matched one-token first-generation budget; cold process start + model load + prompt prefill + one-token attempt",
        })
        speed_rows.append(result)

    quality_rows = []
    for case in QA_CASES:
        user_prompt, raw_prompt_tokens = make_prompt(tokenizer, case["note"], case["question"], args.qa_prompt_tokens)
        prompt = render_chat_prompt(tokenizer, user_prompt)
        effective_tokens = token_count(tokenizer, prompt)
        context = min(args.max_context, effective_tokens + args.qa_output_tokens + 32)
        result = run_pair(prompt, args.qa_output_tokens, context, args.qa_repeats, allow_empty=False)
        base_text = result["dhir"]["text_samples"][0]
        photon_text = result["photon"]["text_samples"][0]
        prefix_pattern = r"^(?:answer|the answer is|उत्तर|उत्तर है)\s*[:\-]?\s*"
        base_norm = re.sub(prefix_pattern, "", normalized(base_text))
        photon_norm = re.sub(prefix_pattern, "", normalized(photon_text))
        pattern = case["answer_pattern"]
        aliases = [normalized(x) for x in case["aliases"]]
        base_weak = any(x in normalized(base_text) for x in aliases)
        photon_weak = any(x in normalized(photon_text) for x in aliases)
        base_strict = bool(re.fullmatch(pattern, base_norm))
        photon_strict = bool(re.fullmatch(pattern, photon_norm))
        result.update({
            "case": case["id"], "raw_user_prompt_tokens": raw_prompt_tokens,
            "effective_chat_prompt_tokens": effective_tokens, "context_limit": context,
            "expected_aliases": case["aliases"],
            "strict_answer_match": {"dhir": base_strict, "photon": photon_strict},
            "weak_alias_substring_hit": {"dhir": base_weak, "photon": photon_weak},
            "normalized_generated_text": {"dhir": base_norm, "photon": photon_norm},
        })
        quality_rows.append(result)

    speed_ratios = [row["photon_to_dhir_cold_latency_ratio"] for row in speed_rows]
    base_strict = sum(row["strict_answer_match"]["dhir"] for row in quality_rows)
    photon_strict = sum(row["strict_answer_match"]["photon"] for row in quality_rows)
    base_weak = sum(row["weak_alias_substring_hit"]["dhir"] for row in quality_rows)
    photon_weak = sum(row["weak_alias_substring_hit"]["photon"] for row in quality_rows)
    return {
        "status": "DHIR2B_PHOTON_CPU_FAIR_BUDGET_BENCHMARK_COMPLETE",
        "model": args.model_id, "revision": args.revision,
        "hardware": "GitHub-hosted ubuntu-24.04 CPU runner; no GPU",
        "threads": args.threads,
        "chat_template_sha256": template_sha256,
        "prompt_parity": "Both paths receive the same text rendered once with the pinned Dhīr tokenizer chat template; automatic conversation formatting is disabled for the baseline.",
        "measurement_method": {
            "speed": "Both systems are given an identical one-token output budget for each context-length case. Wall time includes process start, model/bundle load, prompt prefill and one-token attempt. It is not pure steady-state decode throughput.",
            "quality": "Separate eight-case bilingual QA suite; both systems receive the same maximum output budget and EOS behavior. Only generated text is scored; prompt echoes and CLI banners are excluded.",
            "repeats": {"speed": args.speed_repeats, "quality": args.qa_repeats},
            "limitations": "Small diagnostic benchmark only. Cold-start latency is not the same as warm tokens/second; strict exact-answer matching is intentionally conservative and still needs human review.",
        },
        "calibration": read_calibration(args.bundle, args.calibration_report),
        "summary": {
            "speed_cases": len(speed_rows),
            "mean_matched_budget_cold_latency_ratio": round(sum(speed_ratios) / len(speed_ratios), 4),
            "median_matched_budget_cold_latency_ratio": round(statistics.median(speed_ratios), 4),
            "quality_cases": len(quality_rows),
            "dhir_strict_qa": f"{base_strict}/{len(quality_rows)}",
            "photon_strict_qa": f"{photon_strict}/{len(quality_rows)}",
            "dhir_weak_alias_hits": f"{base_weak}/{len(quality_rows)}",
            "photon_weak_alias_hits": f"{photon_weak}/{len(quality_rows)}",
        },
        "speed_cases_detail": speed_rows,
        "quality_cases_detail": quality_rows,
    }


def prepare_calibration(args) -> None:def prepare_calibration(args) -> None:
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=False)
    filler_hi = [
        "यह अतिरिक्त संदर्भ केवल विषय की पृष्ठभूमि बताता है और दिए गए तथ्य को नहीं बदलता। ",
        "अभिलेख में संबंधित सामान्य जानकारी भी सुरक्षित रखी गई है ताकि संदर्भ स्पष्ट रहे। ",
        "इस नोट का मुख्य तथ्य ऊपर दिया गया है; अतिरिक्त वाक्य केवल पढ़ने का संदर्भ देते हैं। ",
    ]
    filler_en = [
        "This additional background provides context and does not change the stated reference fact. ",
        "The record retains related general information so that the surrounding context remains clear. ",
        "The main fact is stated above; these extra sentences only provide reading context. ",
    ]
    instruction_variants = (
        ("\nAnswer briefly using only the reference information.",
         "\nState the specific fact supported by this reference note."),
        ("\nकेवल संदर्भ की जानकारी के आधार पर संक्षिप्त उत्तर दें।",
         "\nइस संदर्भ नोट से समर्थित सटीक तथ्य बताइए।"),
    )

    def write(path: Path, rows):
        data = []
        for row_index, (note, response) in enumerate(rows):
            english = note.isascii()
            fillers = filler_en if english else filler_hi
            instructions = instruction_variants[0] if english else instruction_variants[1]
            for variant, instruction in enumerate(instructions):
                user_text = note + "\n"
                filler_index = (row_index + variant) % len(fillers)
                while token_count(tokenizer, user_text + instruction) < 96:
                    user_text += fillers[filler_index]
                    filler_index = (filler_index + 1) % len(fillers)
                prompt = render_chat_prompt(tokenizer, user_text + instruction)
                count = token_count(tokenizer, prompt)
                if not 64 <= count < 512:
                    raise ValueError(f"Calibration chat prompt outside allowed token range: {count}")
                data.append({"prompt": prompt, "response": response + "\n"})
        prompts = [item["prompt"] for item in data]
        if len(prompts) != len(set(prompts)):
            raise ValueError("Calibration prompts must be unique within each split")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in data),
            encoding="utf-8",
        )
        return len(data)

    train_count = write(args.train, CAL_TRAIN + EXTRA_TRAIN)
    validation_count = write(args.validation, CAL_VALIDATION + EXTRA_VALIDATION)
    if train_count != 96 or validation_count != 32:
        raise RuntimeError(f"Expected 96 train and 32 validation prompts, got {train_count}/{validation_count}")
    print(json.dumps({
        "train_examples": train_count,
        "validation_examples": validation_count,
        "base_train_fact_pairs": len(CAL_TRAIN) + len(EXTRA_TRAIN),
        "base_validation_fact_pairs": len(CAL_VALIDATION) + len(EXTRA_VALIDATION),
        "prompt_variants_per_fact": 2,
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
    bench.add_argument("--llama-completion", required=True)
    bench.add_argument("--calibration-report", required=True)
    bench.add_argument("--threads", type=int, default=4)
    bench.add_argument("--speed-repeats", type=int, default=2)
    bench.add_argument("--qa-repeats", type=int, default=1)
    bench.add_argument("--speed-output-tokens", type=int, default=1)
    bench.add_argument("--qa-output-tokens", type=int, default=24)
    bench.add_argument("--qa-prompt-tokens", type=int, default=256)
    bench.add_argument("--max-context", type=int, default=16384)
    bench.add_argument("--timeout", type=int, default=7200)
    bench.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare-calibration":
        prepare_calibration(args)
        return
    if args.speed_repeats < 1 or args.qa_repeats < 1 or args.speed_output_tokens != 1:
        parser.error("speed-repeats and qa-repeats must be positive; speed-output-tokens must equal 1")
    report = run_benchmark(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
