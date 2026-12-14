"""Transparent structured-claim audit for selected NeuroCore benchmark cases.

The caller must supply claim IDs annotated by a human or a separately validated
extractor. This module does not parse free text and does not claim general
semantic understanding.
"""
from __future__ import annotations

from collections.abc import Iterable
from typing import Any


_SYLLOGISM_RULES = (
    ("ravi_is_engineer", "ravi_studies_mathematics"),
    ("ravi_studies_mathematics", "ravi_is_not_illiterate"),
)

_CASES: dict[str, dict[str, Any]] = {
    "HI_SYLLOGISM_01": {
        "description": "Ravi syllogism from the three stated premises",
        "premises": {"ravi_is_engineer"},
        "required": {"ravi_is_not_illiterate"},
        "forbidden": {
            "ravi_is_illiterate",
            "denies_valid_ravi_conclusion",
            "dismisses_stated_premises_as_generalizations",
        },
        "known": {
            "ravi_is_engineer", "ravi_studies_mathematics",
            "ravi_is_not_illiterate", "ravi_is_illiterate",
            "denies_valid_ravi_conclusion",
            "dismisses_stated_premises_as_generalizations",
        },
    },
    "HI_EARTH_MOTION_01": {
        "description": "Earth rotation, orbit and seasons",
        "premises": set(),
        "required": {
            "earth_rotates_on_axis", "rotation_period_about_24_hours",
            "earth_revolves_around_sun", "orbital_period_about_365_25_days",
            "seasons_due_to_axial_tilt",
        },
        "forbidden": {
            "sun_revolves_around_earth", "seasons_caused_by_daily_rotation",
        },
        "known": {
            "earth_rotates_on_axis", "rotation_period_about_24_hours",
            "earth_revolves_around_sun", "orbital_period_about_365_25_days",
            "seasons_due_to_axial_tilt", "sun_revolves_around_earth",
            "seasons_caused_by_daily_rotation",
        },
    },
    "EN_PHOTOSYNTHESIS_01": {
        "description": "Photosynthesis gas exchange, Calvin cycle and oxygen source",
        "premises": set(),
        "required": {
            "atmospheric_co2_enters_leaf_via_stomata",
            "rubisco_catalyzes_co2_fixation_with_rubp",
            "calvin_cycle_regenerates_rubp",
            "released_oxygen_originates_from_water",
            "water_photolysis_occurs_in_light_reactions",
        },
        "forbidden": {
            "roots_absorb_atmospheric_co2_for_photosynthesis",
            "g3p_regenerates_rubisco",
            "released_oxygen_originates_from_co2",
        },
        "known": {
            "atmospheric_co2_enters_leaf_via_stomata",
            "rubisco_catalyzes_co2_fixation_with_rubp",
            "calvin_cycle_regenerates_rubp",
            "released_oxygen_originates_from_water",
            "water_photolysis_occurs_in_light_reactions",
            "roots_absorb_atmospheric_co2_for_photosynthesis",
            "g3p_regenerates_rubisco",
            "released_oxygen_originates_from_co2",
        },
    },
}


def list_structured_claim_cases() -> list[dict[str, str]]:
    return [
        {"case_id": case_id, "description": case["description"]}
        for case_id, case in _CASES.items()
    ]


def _derive_syllogism(premises: set[str]) -> tuple[set[str], list[dict[str, str]]]:
    derived = set(premises)
    trace: list[dict[str, str]] = []
    changed = True
    while changed:
        changed = False
        for antecedent, consequent in _SYLLOGISM_RULES:
            if antecedent in derived and consequent not in derived:
                derived.add(consequent)
                trace.append({
                    "rule_antecedent": antecedent,
                    "derived_conclusion": consequent,
                })
                changed = True
    return derived, trace


def audit_structured_claims(
    case_id: str,
    answer_claim_ids: Iterable[str],
) -> dict[str, Any]:
    """Audit annotated claims; this is not a complete free-text semantic verdict."""
    if case_id not in _CASES:
        raise KeyError(f"unknown structured claim case: {case_id}")
    if isinstance(answer_claim_ids, (str, bytes)):
        raise TypeError("answer_claim_ids must be an iterable of claim ID strings")
    try:
        claims = list(answer_claim_ids)
    except TypeError as exc:
        raise TypeError("answer_claim_ids must be iterable") from exc
    if any(not isinstance(item, str) or not item.strip() for item in claims):
        raise TypeError("each claim ID must be a non-empty string")

    observed = set(claims)
    case = _CASES[case_id]
    unknown = sorted(observed - case["known"])
    forbidden = sorted(observed & case["forbidden"])
    missing = sorted(case["required"] - observed)
    inferred: set[str] = set()
    trace: list[dict[str, str]] = []
    if case_id == "HI_SYLLOGISM_01":
        inferred, trace = _derive_syllogism(set(case["premises"]))
    unsupported = sorted(
        claim for claim in observed & case["required"]
        if case_id == "HI_SYLLOGISM_01" and claim not in inferred
    )

    if forbidden or unsupported:
        status = "STRUCTURED_CLAIM_FAIL"
    elif unknown:
        status = "REVIEW_REQUIRED_UNKNOWN_CLAIMS"
    elif missing:
        status = "STRUCTURED_CLAIM_INCOMPLETE"
    else:
        status = "STRUCTURED_CLAIM_CONSISTENT"

    return {
        "case_id": case_id,
        "status": status,
        "observed_claim_ids": sorted(observed),
        "inferred_claim_ids": sorted(inferred),
        "inference_trace": trace,
        "missing_required_claim_ids": missing,
        "forbidden_claim_ids": forbidden,
        "unknown_claim_ids": unknown,
        "unsupported_conclusion_claim_ids": unsupported,
        "evaluation_scope": "ANNOTATED_CLAIMS_ONLY",
        "free_text_parsing_performed": False,
        "semantic_correctness_of_full_answer": "NOT_ESTABLISHED",
        "human_review_required": True,
    }
