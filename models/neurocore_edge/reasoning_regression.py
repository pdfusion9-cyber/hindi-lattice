"""Conservative regression screens for known NeuroCore reasoning/science failures.

These lexical screens catch missing concepts and a few explicit contradictions.
They are not semantic fact-checkers and never replace independent human review.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Any


_CASES: dict[str, dict[str, Any]] = {
    "HI_SYLLOGISM_01": {
        "description": "Ravi's conclusion from three categorical premises",
        "required": [
            ("engineer_implies_mathematics", [
                r"रवि.{0,80}(?:गणित\s*(?:पढ़ता|का अध्ययन)|mathematics)",
                r"ravi.{0,80}(?:studies|study).{0,30}mathematics",
            ]),
            ("ravi_not_illiterate", [
                r"रवि.{0,60}(?:अशिक्षित नहीं|अनपढ़ नहीं|निरक्षर नहीं|साक्षर)",
                r"ravi.{0,60}(?:not illiterate|not uneducated|literate)",
            ]),
        ],
        "forbidden": [
            ("explicitly_rejects_valid_conclusion",
             r"(?:निष्कर्ष|नतीजा).{0,50}(?:नहीं निकलता|नहीं निकाला जा सकता|वैध नहीं)|"
             r"(?:conclusion|inference).{0,50}(?:does not follow|is invalid|cannot be drawn)"),
        ],
    },
    "HI_EARTH_MOTION_01": {
        "description": "Earth rotation, revolution and seasons",
        "required": [
            ("earth_rotation", [
                r"(?:पृथ्वी|धरती).{0,60}(?:अपने अक्ष|अपनी धुरी).{0,35}(?:घूम|घूर्णन)",
                r"(?:पृथ्वी|धरती).{0,35}घूर्णन",
                r"earth.{0,40}rotat",
            ]),
            ("approximately_one_day", [
                r"24\s*(?:घंटे|घंटों|hours)|एक दिन|one day|a day",
            ]),
            ("earth_orbits_sun", [
                r"(?:पृथ्वी|धरती).{0,80}(?:सूर्य की परिक्रमा|सूर्य के चारों ओर|सूर्य की कक्षा)",
                r"earth.{0,70}(?:orbits|revolves around).{0,30}sun",
            ]),
            ("approximately_one_year", [
                r"365(?:\.25)?\s*(?:दिन|days)|एक वर्ष|one year|a year",
            ]),
            ("seasons_and_axial_tilt", [
                r"अक्षीय झुकाव|धुरी का झुकाव|axial tilt",
            ]),
        ],
        "forbidden": [
            ("claims_sun_orbits_earth",
             r"sun\\s+(?:orbits|revolves around)\\s+earth"),
            ("attributes_seasons_to_daily_rotation",
             r"(?:ऋतुओं|मौसमों).{0,50}(?:दैनिक घूर्णन|रोजाना के घूर्णन)|"
             r"seasons.{0,50}daily rotation"),
        ],
    },
    "EN_PHOTOSYNTHESIS_01": {
        "description": "Photosynthesis: stomata, Calvin cycle and oxygen provenance",
        "required": [
            ("carbon_dioxide_enters_via_stomata", [
                r"carbon dioxide.{0,80}stomata|co2.{0,80}stomata|co₂.{0,80}stomata",
                r"(?:कार्बन डाइऑक्साइड|co2|co₂).{0,80}रंध्र",
            ]),
            ("calvin_cycle_regenerates_ruBP", [
                r"calvin.{0,100}rubp|rubp.{0,100}calvin",
                r"(?:कैल्विन चक्र|कैल्विन साइकिल).{0,100}rubp|rubp.{0,100}पुनर्जनित|rubp.{0,100}पुनः बन",
            ]),
            ("oxygen_released_from_water", [
                r"oxygen.{0,80}(?:comes from|originates from|is released from)\s+water|"
                r"oxygen.{0,120}(?:splitting|photolysis).{0,50}water",
                r"(?:ऑक्सीजन|oxygen).{0,80}(?:जल|पानी) से",
            ]),
            ("water_split_in_light_reactions", [
                r"(?:water splitting|photolysis|splitting of water|water is split)",
                r"(?:जल|पानी).{0,80}(?:विखंडन|टूटता|टूटने)",
            ]),
        ],
        "forbidden": [
            ("says_g3p_regenerates_rubisco",
             r"g3p.{0,60}(?:regenerates|rebuilds|produces).{0,35}rubisco|"
             r"g3p.{0,60}rubisco.{0,35}(?:पुनर्जनित|पुनः बनाता)"),
            ("says_roots_absorb_atmospheric_co2_for_leaves",
             r"(?:carbon dioxide|co2|co₂|कार्बन डाइऑक्साइड).{0,180}(?:absorbed by the roots|roots absorb|root absorption|जड़ों द्वारा अवशोषित|जड़ें.{0,30}(?:अवशोषित|सोख))|"
             r"(?:roots|जड़ें).{0,60}(?:absorb|अवशोषित).{0,60}(?:co2|co₂|carbon dioxide|कार्बन डाइऑक्साइड)"),
        ],
    },
}


def _normalize(text: str) -> str:
    value = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(value.split())


def list_regression_cases() -> list[dict[str, str]]:
    """Return public case IDs and descriptions without exposing scoring keys."""
    return [
        {"case_id": case_id, "description": config["description"]}
        for case_id, config in _CASES.items()
    ]


def _claims_sun_orbits_earth(text: str) -> bool:
    """Detect an explicit geocentric claim without flagging nearby negation.

    ASCII decimal points are retained inside numbers (for example 365.25);
    sentence punctuation still separates clauses. This is a narrow lexical
    contradiction alarm, not a general Hindi/English semantic parser.
    """
    clauses = re.split(r"[।!?;\\n]+|(?<!\\d)\\.(?!\\d)", text)
    hindi_negative = re.compile(
        r"सूर्य.{0,60}(?:पृथ्वी के चारों ओर|पृथ्वी की परिक्रमा)"
        r".{0,35}नहीं.{0,35}(?:घूमता|परिक्रमा करता|करता(?:\\s+है)?)"
    )
    hindi_positive = (
        re.compile(r"सूर्य.{0,60}पृथ्वी के चारों ओर.{0,25}(?:घूमता|परिक्रमा करता)"),
        re.compile(r"सूर्य.{0,60}पृथ्वी की परिक्रमा.{0,70}करता(?:\\s+है)?"),
    )
    english_negative = re.compile(
        r"sun.{0,25}(?:does not|doesn't|never).{0,25}(?:orbit|revolve around).{0,25}earth"
    )
    english_positive = re.compile(
        r"sun.{0,25}(?:orbits|revolves around).{0,25}earth"
    )

    for clause in clauses:
        if hindi_negative.search(clause) or english_negative.search(clause):
            continue
        if any(pattern.search(clause) for pattern in hindi_positive):
            return True
        if english_positive.search(clause):
            return True
    return False


def screen_regression_answer(case_id: str, answer: str) -> dict[str, Any]:
    """Run conservative lexical screens; a pass is not proof of correctness."""
    if case_id not in _CASES:
        raise KeyError(f"unknown reasoning regression case: {case_id}")
    if not isinstance(answer, str):
        raise TypeError("answer must be a string")

    normalized = _normalize(answer)
    config = _CASES[case_id]
    required_results = []
    missing = []
    for concept_id, alternatives in config["required"]:
        matched = any(re.search(pattern, normalized, flags=re.IGNORECASE | re.DOTALL)
                      for pattern in alternatives)
        required_results.append({"concept_id": concept_id, "matched": matched})
        if not matched:
            missing.append(concept_id)

    contradictions = []
    for contradiction_id, pattern in config["forbidden"]:
        if contradiction_id == "claims_sun_orbits_earth":
            matched = _claims_sun_orbits_earth(normalized)
        else:
            matched = re.search(pattern, normalized, flags=re.IGNORECASE | re.DOTALL) is not None
        if matched:
            contradictions.append(contradiction_id)

    if contradictions:
        status = "REGRESSION_SCREEN_FAIL"
    elif missing:
        status = "REGRESSION_SCREEN_INCOMPLETE"
    else:
        status = "REGRESSION_SCREEN_PASS"

    return {
        "case_id": case_id,
        "status": status,
        "required_concepts": required_results,
        "missing_concepts": missing,
        "flagged_contradictions": contradictions,
        "semantic_correctness": "NOT_ESTABLISHED",
        "human_review_required": True,
        "note": (
            "Lexical regression screen only. Passing means selected terms or "
            "patterns were found; it does not prove their meaning, entailment, "
            "scientific correctness, or completeness."
        ),
    }
