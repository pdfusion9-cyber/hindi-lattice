"""Explicit multilingual support registry and conservative language inference.

Dhīr-2B's published native support set is English plus ten Indian languages.
Script detection is not treated as proof of language identity: Devanagari is
ambiguous between Hindi and Marathi, and Latin text may be English or
romanized Indic input. Caller-provided BCP-47 tags always take precedence.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Any


SUPPORTED_LANGUAGES: dict[str, dict[str, str]] = {
    "en": {"name": "English", "native_name": "English", "script": "Latn"},
    "hi": {"name": "Hindi", "native_name": "हिन्दी", "script": "Deva"},
    "bn": {"name": "Bengali", "native_name": "বাংলা", "script": "Beng"},
    "ta": {"name": "Tamil", "native_name": "தமிழ்", "script": "Taml"},
    "te": {"name": "Telugu", "native_name": "తెలుగు", "script": "Telu"},
    "mr": {"name": "Marathi", "native_name": "मराठी", "script": "Deva"},
    "gu": {"name": "Gujarati", "native_name": "ગુજરાતી", "script": "Gujr"},
    "kn": {"name": "Kannada", "native_name": "ಕನ್ನಡ", "script": "Knda"},
    "ml": {"name": "Malayalam", "native_name": "മലയാളം", "script": "Mlym"},
    "pa": {"name": "Punjabi", "native_name": "ਪੰਜਾਬੀ", "script": "Guru"},
    "or": {"name": "Odia", "native_name": "ଓଡ଼ିଆ", "script": "Orya"},
}
SUPPORTED_LANGUAGE_CODES = tuple(SUPPORTED_LANGUAGES)
SCRIPT_TO_LANGUAGE_CANDIDATES = {
    "beng": ("bn",),
    "taml": ("ta",),
    "telu": ("te",),
    "gujr": ("gu",),
    "knda": ("kn",),
    "mlym": ("ml",),
    "guru": ("pa",),
    "orya": ("or",),
    "deva": ("hi", "mr"),
    "latn": ("en",),
}

# Conservative lexical cues are used only to resolve ambiguous scripts or
# romanized text; they are not a substitute for a trained language-ID model.
LEXICAL_CUES = {
    "en": {
        "the", "and", "is", "are", "was", "were", "what", "how", "why",
        "when", "where", "please", "explain", "describe", "calculate",
        "solve", "with", "from", "this", "that", "you", "your", "for",
        "can", "could", "would", "should", "about", "into", "because",
    },
    "hi": {
        "है", "हैं", "था", "थी", "और", "नहीं", "क्या", "कैसे", "क्यों",
        "मुझे", "आप", "हम", "यह", "वह", "में", "से", "को", "का", "की",
        "के", "करें", "करना", "बताइए", "समझाइए", "कृपया",
    },
    "mr": {
        "आहे", "आणि", "नाही", "काय", "कसे", "कशी", "मला", "तुम्ही",
        "आम्ही", "माझे", "माझा", "माझी", "यासाठी", "करा", "करावे",
        "सांगा", "समजावून", "मध्ये", "पासून", "त्यामुळे", "होते",
    },
    "bn": {
        "এবং", "এই", "সেই", "কী", "কেন", "কিভাবে", "আমার", "আপনি",
        "আমরা", "নয়", "হয়", "করুন", "বলুন", "ব্যাখ্যা",
    },
    "ta": {
        "மற்றும்", "இது", "அது", "என்ன", "ஏன்", "எப்படி", "நான்",
        "நீங்கள்", "நாம்", "இல்லை", "உள்ளது", "சொல்லுங்கள்", "விளக்கவும்",
    },
    "te": {
        "మరియు", "ఇది", "అది", "ఏమి", "ఎందుకు", "ఎలా", "నేను",
        "మీరు", "మేము", "కాదు", "ఉంది", "చెప్పండి", "వివరించండి",
    },
    "gu": {
        "અને", "આ", "તે", "શું", "શા", "કેવી", "મને", "તમે",
        "અમે", "નથી", "છે", "કરો", "કહો", "સમજાવો",
    },
    "kn": {
        "ಮತ್ತು", "ಇದು", "ಅದು", "ಏನು", "ಏಕೆ", "ಹೇಗೆ", "ನಾನು",
        "ನೀವು", "ನಾವು", "ಇಲ್ಲ", "ಇದೆ", "ಹೇಳಿ", "ವಿವರಿಸಿ",
    },
    "ml": {
        "മറ്റും", "ഇത്", "അത്", "എന്ത്", "എന്തിന്", "എങ്ങനെ", "ഞാൻ",
        "നിങ്ങൾ", "നമ്മൾ", "അല്ല", "ഉണ്ട്", "പറയുക", "വിശദീകരിക്കുക",
    },
    "pa": {
        "ਅਤੇ", "ਇਹ", "ਉਹ", "ਕੀ", "ਕਿਉਂ", "ਕਿਵੇਂ", "ਮੈਨੂੰ",
        "ਤੁਸੀਂ", "ਅਸੀਂ", "ਨਹੀਂ", "ਹੈ", "ਦੱਸੋ", "ਸਮਝਾਓ",
    },
    "or": {
        "ଏବଂ", "ଏହି", "ସେହି", "କଣ", "କାହିଁକି", "କିପରି", "ମୁଁ",
        "ଆପଣ", "ଆମେ", "ନାହିଁ", "ଅଛି", "କୁହନ୍ତୁ", "ବୁଝାନ୍ତୁ",
    },
}

ROMANIZED_CUES = {
    "hi": {
        "hai", "hain", "tha", "thi", "aur", "nahi", "nahin", "kya",
        "kaise", "kyon", "kyu", "mujhe", "aap", "hum", "mein", "me",
        "se", "ko", "ka", "ki", "ke", "batao", "samjhao", "kripya",
    },
    "mr": {
        "aahe", "ahe", "ani", "nahi", "kay", "kase", "kashi", "mala",
        "tumhi", "aamhi", "majha", "majhi", "sanga", "samjavun",
        "madhye", "pasun", "kara", "karave",
    },
}

_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)
_TAG_RE = re.compile(r"^[A-Za-z]{2,8}(?:-[A-Za-z0-9]{1,8})*$")


def normalize_language_tag(tag: str | None) -> str | None:
    if tag is None:
        return None
    if not isinstance(tag, str):
        raise TypeError("language tag must be a string or None")
    value = tag.strip()
    if not value or not _TAG_RE.fullmatch(value):
        raise ValueError("language tag must be a BCP-47-like tag, e.g. hi or hi-IN")
    parts = value.split("-")
    return "-".join([parts[0].lower()] + [
        part.upper() if len(part) == 2 and part.isalpha() else part
        for part in parts[1:]
    ])


def _script_counts(text: str) -> dict[str, int]:
    # Script block ranges relevant to the published supported language set.
    ranges = (
        ("deva", 0x0900, 0x097F), ("beng", 0x0980, 0x09FF),
        ("guru", 0x0A00, 0x0A7F), ("gujr", 0x0A80, 0x0AFF),
        ("orya", 0x0B00, 0x0B7F), ("taml", 0x0B80, 0x0BFF),
        ("telu", 0x0C00, 0x0C7F), ("knda", 0x0C80, 0x0CFF),
        ("mlym", 0x0D00, 0x0D7F), ("latn", 0x0041, 0x024F),
    )
    counts: dict[str, int] = {}
    for char in unicodedata.normalize("NFC", text):
        if not unicodedata.category(char).startswith("L"):
            continue
        point = ord(char)
        for code, low, high in ranges:
            if low <= point <= high:
                counts[code] = counts.get(code, 0) + 1
                break
    return counts


def _scores_for_words(words: list[str], cue_map: dict[str, set[str]]) -> dict[str, int]:
    word_set = set(words)
    return {
        lang: len(word_set.intersection(cues))
        for lang, cues in cue_map.items()
        if word_set.intersection(cues)
    }


def detect_supported_languages(
    text: str,
    *,
    language_tag: str | None = None,
) -> dict[str, Any]:
    """Return language candidate(s) without inventing certainty from script alone."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    explicit = normalize_language_tag(language_tag)
    explicit_base = explicit.split("-", 1)[0] if explicit else None
    if explicit_base and explicit_base in SUPPORTED_LANGUAGES:
        return {
            "language": explicit_base,
            "language_tag": explicit,
            "source": "caller_supplied",
            "confidence": 1.0,
            "candidates": [explicit_base],
            "candidate_names": [SUPPORTED_LANGUAGES[explicit_base]["name"]],
            "supported_language": True,
            "supported_language_codes": list(SUPPORTED_LANGUAGE_CODES),
            "script_counts": _script_counts(text),
        }

    scripts = _script_counts(text)
    total = sum(scripts.values())
    words = [word.casefold() for word in _WORD_RE.findall(unicodedata.normalize("NFC", text))]
    lexical = _scores_for_words(words, LEXICAL_CUES)
    romanized = _scores_for_words(words, ROMANIZED_CUES)
    candidates: list[str] = []
    language: str | None = None
    source = "undetermined"
    confidence = 0.0

    if scripts:
        dominant_script, dominant_count = sorted(
            scripts.items(), key=lambda item: (-item[1], item[0])
        )[0]
        script_candidates = list({
            "deva": ("hi", "mr"), "beng": ("bn",), "taml": ("ta",),
            "telu": ("te",), "gujr": ("gu",), "knda": ("kn",),
            "mlym": ("ml",), "guru": ("pa",), "orya": ("or",),
            "latn": ("en",),
        }.get(dominant_script, ()))
        share = dominant_count / max(total, 1)
        if share < 0.65:
            # Mixed-script/code-switched text: retain all plausible supported candidates.
            candidates = sorted({
                lang
                for code, count in scripts.items() if count / max(total, 1) >= 0.15
                for lang in {
                    "deva": ("hi", "mr"), "beng": ("bn",), "taml": ("ta",),
                    "telu": ("te",), "gujr": ("gu",), "knda": ("kn",),
                    "mlym": ("ml",), "guru": ("pa",), "orya": ("or",),
                    "latn": ("en",),
                }.get(code, ())
            })
            source = "mixed_script_candidates"
        elif dominant_script == "deva":
            candidates = ["hi", "mr"]
            local_scores = {key: lexical.get(key, 0) for key in ("hi", "mr")}
            ranked = sorted(local_scores, key=lambda key: (-local_scores[key], key))
            first, second = local_scores[ranked[0]], local_scores[ranked[1]]
            if first >= 2 and first >= second + 1:
                language = ranked[0]
                candidates = [language]
                confidence = min(0.96, 0.65 + 0.08 * first)
                source = "devanagari_lexical_cues"
            else:
                source = "ambiguous_devanagari_hindi_or_marathi"
        elif dominant_script == "latn":
            latin_scores = {
                "en": lexical.get("en", 0),
                "hi": romanized.get("hi", 0),
                "mr": romanized.get("mr", 0),
            }
            ranked = sorted(latin_scores, key=lambda key: (-latin_scores[key], key))
            first, second = latin_scores[ranked[0]], latin_scores[ranked[1]]
            candidates = [ranked[0]] if first >= 2 and first >= second + 1 else ["en", "hi", "mr"]
            if len(candidates) == 1:
                language = candidates[0]
                confidence = min(0.96, 0.62 + 0.08 * first)
                source = "latin_lexical_cues"
            else:
                source = "ambiguous_latin_english_or_romanized_indic"
        elif script_candidates:
            candidates = script_candidates
            language = script_candidates[0]
            confidence = min(0.94, 0.78 + 0.16 * share)
            source = "distinctive_script"
        else:
            source = "unsupported_detected_script"
    else:
        source = "no_supported_script_detected"

    return {
        "language": language,
        "language_tag": language,
        "source": source,
        "confidence": round(confidence, 3),
        "candidates": candidates,
        "candidate_names": [SUPPORTED_LANGUAGES[code]["name"] for code in candidates],
        "supported_language": language in SUPPORTED_LANGUAGES if language else bool(candidates),
        "supported_language_codes": list(SUPPORTED_LANGUAGE_CODES),
        "script_counts": scripts,
        "lexical_scores": lexical,
        "romanized_lexical_scores": romanized,
    }
