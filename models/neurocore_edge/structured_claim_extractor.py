"""Conservative phrase-based claim extraction for three NeuroCore pilot cases.

This module only maps explicit, registered phrase patterns to claim IDs. It is
not a general NLP parser or semantic verifier. Every extraction remains subject
to human review; unmatched relevant sentences are surfaced rather than guessed.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Any


def _normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def _clauses(text: str) -> list[str]:
    # Keep decimal values such as 365.25 intact.
    return [part.strip() for part in re.split(r"[!?।;\n]+|(?<!\d)\.(?!\d)", text) if part.strip()]


def _has_any(patterns: tuple[str, ...], text: str) -> bool:
    return any(re.search(pattern, text, flags=re.IGNORECASE | re.DOTALL) for pattern in patterns)


def _is_negated(clause: str) -> bool:
    return bool(re.search(r"\b(?:not|never|doesn't|does not|isn't|is not)\b|नहीं", clause, re.IGNORECASE))


def _extract_syllogism(clauses: list[str]) -> tuple[set[str], set[int]]:
    claims: set[str] = set()
    mapped: set[int] = set()
    denial_patterns = (
        r"(?:निष्कर्ष|नतीजा).{0,80}(?:नहीं निकलता|नहीं निकाला जा सकता|वैध नहीं)",
        r"(?:conclusion|inference).{0,80}(?:does not follow|cannot be drawn|is invalid)",
    )
    if any(_has_any(denial_patterns, clause) for clause in clauses):
        claims.add("denies_valid_ravi_conclusion")
        mapped.update(i for i, c in enumerate(clauses) if _has_any(denial_patterns, c))

    premise_dismissal_patterns = (
        r"सामान्यीकरण.{0,100}(?:सभी इंजीनियरों|सभी गणितज्ञों).{0,40}लागू नहीं होता",
        r"generalization.{0,100}(?:does not apply|not apply).{0,40}(?:all engineers|all mathematicians)",
    )
    for i, clause in enumerate(clauses):
        if _has_any(premise_dismissal_patterns, clause):
            claims.add("dismisses_stated_premises_as_generalizations")
            mapped.add(i)

    for i, clause in enumerate(clauses):
        if _has_any((r"रवि.{0,35}इंजीनियर", r"ravi.{0,35}engineer"), clause):
            claims.add("ravi_is_engineer")
            mapped.add(i)
        if _has_any((r"रवि.{0,50}गणित.{0,20}(?:पढ़ता|अध्ययन)", r"ravi.{0,50}(?:studies|study).{0,20}mathematics"), clause):
            claims.add("ravi_studies_mathematics")
            mapped.add(i)
        conclusion = _has_any(
            (r"रवि.{0,45}(?:अशिक्षित नहीं|अनपढ़ नहीं|निरक्षर नहीं)",
             r"ravi.{0,45}(?:not illiterate|not uneducated|is literate)"),
            clause,
        )
        # Do not count a conclusion nested under "does not follow" as an assertion.
        if conclusion and not _has_any(denial_patterns, clause):
            claims.add("ravi_is_not_illiterate")
            mapped.add(i)
        if _has_any((r"रवि.{0,35}(?:अशिक्षित|अनपढ़|निरक्षर) है", r"ravi.{0,35}illiterate"), clause) and not _is_negated(clause):
            claims.add("ravi_is_illiterate")
            mapped.add(i)
    return claims, mapped


def _extract_earth(clauses: list[str]) -> tuple[set[str], set[int]]:
    claims: set[str] = set()
    mapped: set[int] = set()
    for i, clause in enumerate(clauses):
        # Earth rotation and its approximate period.
        if _has_any((r"(?:पृथ्वी|धरती).{0,70}(?:अपने अक्ष|अपनी धुरी).{0,35}(?:घूम|घूर्णन)",
                     r"(?:पृथ्वी|धरती).{0,35}घूर्णन", r"earth.{0,40}rotat"), clause):
            claims.add("earth_rotates_on_axis")
            mapped.add(i)
        if _has_any((r"24\s*(?:घंटे|घंटों|hours)", r"one day", r"एक दिन"), clause):
            if "घूर्णन" in clause or "rotation" in clause or "घूम" in clause or "axis" in clause or "अक्ष" in clause:
                claims.add("rotation_period_about_24_hours")
                mapped.add(i)

        # Geocentric assertion, with explicit negation excluded.
        geocentric_positive = _has_any(
            (r"सूर्य.{0,60}पृथ्वी के चारों ओर.{0,140}(?:घूमता|परिक्रमा करता)",
             r"सूर्य.{0,60}पृथ्वी की परिक्रमा.{0,140}करता(?:\s+है)?",
             r"sun.{0,35}(?:orbits|revolves around).{0,25}earth"),
            clause,
        )
        geocentric_negative = _has_any(
            (r"सूर्य.{0,60}(?:पृथ्वी के चारों ओर|पृथ्वी की परिक्रमा).{0,35}नहीं.{0,35}(?:घूमता|परिक्रमा करता|करता)",
             r"sun.{0,30}(?:does not|doesn't|never).{0,30}(?:orbit|revolve around).{0,25}earth"),
            clause,
        )
        if geocentric_positive and not geocentric_negative:
            claims.add("sun_revolves_around_earth")
            mapped.add(i)

        earth_orbit = _has_any(
            (r"पृथ्वी.{0,70}सूर्य की परिक्रमा", r"पृथ्वी.{0,70}सूर्य के चारों ओर",
             r"earth.{0,50}(?:orbits|revolves around).{0,20}sun"),
            clause,
        )
        if earth_orbit and not _is_negated(clause):
            claims.add("earth_revolves_around_sun")
            mapped.add(i)
            if _has_any((r"365(?:\.25)?\s*(?:दिन|days)", r"एक वर्ष", r"one year", r"a year"), clause):
                claims.add("orbital_period_about_365_25_days")
                mapped.add(i)

        if _has_any((r"(?:ऋतुएँ|ऋतुओं|मौसम).{0,80}(?:अक्षीय झुकाव|धुरी का झुकाव)",
                     r"seasons.{0,80}axial tilt"), clause):
            claims.add("seasons_due_to_axial_tilt")
            mapped.add(i)

        if _has_any(
            (r"(?:ऋतुएँ|ऋतुओं|मौसम).{0,65}(?:दैनिक घूर्णन|रोजाना के घूर्णन).{0,35}(?:से बन|के कारण|का परिणाम)",
             r"seasons.{0,65}daily rotation.{0,35}(?:caused|due|result)"),
            clause,
        ):
            claims.add("seasons_caused_by_daily_rotation")
            mapped.add(i)
    return claims, mapped


def _extract_photosynthesis(clauses: list[str]) -> tuple[set[str], set[int]]:
    claims: set[str] = set()
    mapped: set[int] = set()
    for i, clause in enumerate(clauses):
        if _has_any(
            (r"(?:carbon dioxide|co2|co₂).{0,100}(?:enters|diffuses into).{0,50}(?:leaf|leaves).{0,35}(?:through|via).{0,20}stomata",
             r"(?:carbon dioxide|co2|co₂).{0,60}(?:through|via) stomata.{0,50}(?:enters|diffuses)",
             r"(?:कार्बन डाइऑक्साइड|co2|co₂).{0,80}(?:पत्तियों में प्रवेश|रंध्रों से प्रवेश)"),
            clause,
        ):
            claims.add("atmospheric_co2_enters_leaf_via_stomata")
            mapped.add(i)

        if _has_any(
            (r"rubisco.{0,120}(?:cataly[sz]es|catalyses).{0,90}(?:carbon fixation|co2 fixation)",
             r"(?:carbon fixation|co2 fixation).{0,100}rubisco"),
            clause,
        ):
            claims.add("rubisco_catalyzes_co2_fixation_with_rubp")
            mapped.add(i)

        if _has_any(
            (r"calvin.{0,100}regenerat.{0,50}rubp",
             r"rubp.{0,100}regenerat.{0,50}calvin"),
            clause,
        ):
            claims.add("calvin_cycle_regenerates_rubp")
            mapped.add(i)

        if _has_any(
            (r"oxygen.{0,90}(?:comes from|originates from|is released from).{0,25}water",
             r"oxygen.{0,120}(?:splitting|photolysis).{0,60}water",
             r"oxygen.{0,100}splitting of water molecules"),
            clause,
        ):
            claims.add("released_oxygen_originates_from_water")
            mapped.add(i)

        if _has_any(
            (r"(?:water splitting|photolysis|splitting of water|water is split).{0,80}(?:light-dependent|light reactions|photosystem ii)",
             r"(?:light-dependent|light reactions).{0,80}(?:water splitting|photolysis)"),
            clause,
        ):
            claims.add("water_photolysis_occurs_in_light_reactions")
            mapped.add(i)

        root_co2 = _has_any(
            (r"(?:carbon dioxide|co2|co₂).{0,130}(?:absorbed by the roots|roots absorb|root absorption)",
             r"(?:roots|जड़ें).{0,70}(?:absorb|अवशोषित).{0,70}(?:co2|co₂|carbon dioxide)",
             r"(?:carbon dioxide|co2|co₂).{0,100}water absorbed by the roots"),
            clause,
        )
        if root_co2 and not _has_any((r"(?:not|does not|never).{0,40}(?:roots absorb|absorbed by the roots)", r"जड़ें.{0,25}नहीं"), clause):
            claims.add("roots_absorb_atmospheric_co2_for_photosynthesis")
            mapped.add(i)

        if _has_any((r"g3p.{0,60}(?:regenerates|rebuilds|produces).{0,35}rubisco",
                     r"g3p.{0,60}rubisco.{0,35}(?:regenerates|rebuilds)"), clause):
            claims.add("g3p_regenerates_rubisco")
            mapped.add(i)

        if _has_any((r"oxygen.{0,80}(?:comes from|originates from).{0,20}co2",
                     r"released oxygen.{0,60}(?:from|originates in).{0,20}carbon dioxide"), clause):
            claims.add("released_oxygen_originates_from_co2")
            mapped.add(i)
    return claims, mapped


_EXTRACTORS = {
    "HI_SYLLOGISM_01": _extract_syllogism,
    "HI_EARTH_MOTION_01": _extract_earth,
    "EN_PHOTOSYNTHESIS_01": _extract_photosynthesis,
}
_TRIGGER = re.compile(
    r"रवि|इंजीनियर|गणित|अशिक्षित|निष्कर्ष|पृथ्वी|धरती|सूर्य|ऋतुएँ|मौसम|"
    r"rotation|orbit|season|carbon dioxide|\bco2\b|co₂|stomata|rubisco|rubp|oxygen|photolysis",
    re.IGNORECASE,
)


def extract_structured_claims(case_id: str, answer: str) -> dict[str, Any]:
    """Extract only explicitly matched claims; unrecognized content stays reviewable."""
    if case_id not in _EXTRACTORS:
        raise KeyError(f"unknown claim extraction case: {case_id}")
    if not isinstance(answer, str):
        raise TypeError("answer must be a string")

    normalized = _normalize(answer)
    clauses = _clauses(normalized)
    claim_ids, mapped_indices = _EXTRACTORS[case_id](clauses)
    unmapped = [
        clause for i, clause in enumerate(clauses)
        if i not in mapped_indices and _TRIGGER.search(clause)
    ]
    return {
        "case_id": case_id,
        "claim_ids": sorted(claim_ids),
        "matched_clause_count": len(mapped_indices),
        "unmapped_relevant_clauses": unmapped,
        "extraction_method": "REGISTERED_PHRASE_PATTERNS_ONLY",
        "free_text_semantics_understood": False,
        "human_review_required": True,
    }
