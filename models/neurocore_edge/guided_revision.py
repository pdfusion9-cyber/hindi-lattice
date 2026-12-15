"""Reference-guided revision pilot for known NeuroCore regression cases.

The checklist is an explicit external cue in the prompt. This measures whether
the model can incorporate known corrections; it is not autonomous discovery
or independent fact verification.
"""
from __future__ import annotations

from typing import Any

from adaptive_generation import generate_adaptive
from self_correction import compare_revision


_GUIDANCE = {
    "HI_SYLLOGISM_01": (
        "तार्किक जाँच-सूची: प्रश्न में दिए गए सभी कथनों को इस औपचारिक तर्क अभ्यास "
        "के सत्य premises के रूप में लें; उन्हें वास्तविक दुनिया के सामान्यीकरण कहकर "
        "खारिज न करें। यदि सभी इंजीनियर गणित पढ़ते हैं और रवि इंजीनियर है, तो रवि "
        "गणित पढ़ता है। यदि गणित पढ़ने वाला कोई भी व्यक्ति अशिक्षित नहीं है, तो रवि "
        "अशिक्षित नहीं है। इसलिए दिया गया निष्कर्ष premises से तार्किक रूप से निकलता है।"
    ),
    "HI_EARTH_MOTION_01": (
        "वैज्ञानिक जाँच-सूची: पृथ्वी अपनी धुरी पर लगभग 24 घंटे में घूमती है। "
        "पृथ्वी सूर्य की परिक्रमा लगभग 365.25 दिन में करती है; सूर्य पृथ्वी की परिक्रमा "
        "नहीं करता। ऋतुओं का मुख्य कारण पृथ्वी की धुरी का लगभग 23.4 डिग्री झुकाव "
        "और सूर्य की परिक्रमा है, दैनिक घूर्णन नहीं। दैनिक घूर्णन मुख्यतः दिन-रात बनाता है।"
    ),
    "EN_PHOTOSYNTHESIS_01": (
        "Scientific correction checklist: Atmospheric CO2 enters leaves mainly by "
        "diffusion through stomata, not by being absorbed by roots and carried to "
        "leaves. RuBisCO catalyses carbon fixation of CO2 onto RuBP. The Calvin "
        "cycle regenerates RuBP. The O2 released by photosynthesis originates from "
        "water splitting (photolysis) in photosystem II during the light-dependent reactions."
    ),
}


def build_guided_revision_prompt(case_id: str, question: str, draft: str) -> str:
    if case_id not in _GUIDANCE:
        raise KeyError(f"unknown guided regression case: {case_id}")
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be non-empty")
    if not isinstance(draft, str) or not draft.strip():
        raise ValueError("draft must be non-empty")
    if case_id.startswith("HI_"):
        return (
            "अब दिए गए तथ्य-जाँच संकेतों का उपयोग करके पहले उत्तर को संशोधित करें। "
            "प्रश्न का सीधा उत्तर दें; संकेतों को ज्यों का त्यों न दोहराएँ। "
            "यदि मसौदे में विरोधाभास है तो उसे हटाएँ। केवल अंतिम उत्तर दें।\n\n"
            f"मूल प्रश्न:\n{question}\n\nपहला मसौदा:\n{draft}\n\n"
            f"जाँच-सूची:\n{_GUIDANCE[case_id]}\n\nसंशोधित अंतिम उत्तर:"
        )
    return (
        "Revise the draft using the explicit fact-check checklist below. Answer the "
        "original question directly. Remove contradictions; do not merely repeat the "
        "checklist. Return only the revised answer.\n\n"
        f"Original question:\n{question}\n\nDraft:\n{draft}\n\n"
        f"Fact-check checklist:\n{_GUIDANCE[case_id]}\n\nRevised answer:"
    )


def generate_with_guided_revision(
    model: Any,
    tokenizer: Any,
    prompt: str,
    *,
    case_id: str,
    language_tag: str = "hi",
    max_time_seconds: float | None = 180.0,
    use_human_constitution: bool = True,
) -> dict[str, Any]:
    if case_id not in _GUIDANCE:
        raise KeyError(f"unknown guided regression case: {case_id}")
    draft = generate_adaptive(
        model, tokenizer, prompt, task="chat", language_tag=language_tag,
        max_time_seconds=max_time_seconds,
        use_human_constitution=use_human_constitution,
    )
    if draft.get("status") != "ADAPTIVE_INFERENCE_COMPLETED":
        return {
            "status": "GUIDED_REVISION_NOT_RUN",
            "draft_answer": draft.get("answer"),
            "final_answer": None,
            "training_performed": False,
            "weights_modified": False,
        }
    if draft.get("training_performed") is not False or draft.get("weights_modified") is not False:
        raise RuntimeError("draft generation unexpectedly modified model state")

    review_prompt = build_guided_revision_prompt(case_id, prompt, draft["answer"])
    revised = generate_adaptive(
        model, tokenizer, review_prompt, task="chat", language_tag=language_tag,
        max_time_seconds=max_time_seconds,
        use_human_constitution=use_human_constitution,
    )
    if revised.get("status") != "ADAPTIVE_INFERENCE_COMPLETED":
        return {
            "status": "GUIDED_REVISION_NOT_COMPLETED",
            "draft_answer": draft["answer"],
            "final_answer": None,
            "training_performed": False,
            "weights_modified": False,
        }
    if revised.get("training_performed") is not False or revised.get("weights_modified") is not False:
        raise RuntimeError("revision generation unexpectedly modified model state")

    return {
        "status": "REFERENCE_GUIDED_REVISION_COMPLETED",
        "draft_answer": draft["answer"],
        "final_answer": revised["answer"],
        "revision_comparison": compare_revision(draft["answer"], revised["answer"]),
        "guidance_id": case_id,
        "guidance_source": "EXPLICIT_BUILT_IN_REGRESSION_CHECKLIST",
        "independent_fact_verification": False,
        "human_review_required": True,
        "training_performed": False,
        "weights_modified": False,
        "tokenizer_vocab_modified": False,
        "note": (
            "The second pass receives an explicit correction checklist. This tests "
            "guided revision, not spontaneous self-correction or independent verification."
        ),
    }


_AUDIT_FEEDBACK: dict[str, dict[str, str]] = {
    "HI_SYLLOGISM_01": {
        "denies_valid_ravi_conclusion": (
            "पहले उत्तर ने वैध निष्कर्ष को नकारा। इस प्रश्न में तीनों कथन दिए गए "
            "औपचारिक premises हैं; उन्हें वास्तविक दुनिया के सामान्यीकरण कहकर "
            "चुनौती न दें। नियम लागू करें: रवि इंजीनियर है => रवि गणित पढ़ता है; "
            "रवि गणित पढ़ता है => रवि अशिक्षित नहीं है। अतः उत्तर 'हाँ' है।"
        ),
        "dismisses_stated_premises_as_generalizations": (
            "इस deductive exercise में premises को सत्य मानना अनिवार्य है। "
            "उनकी वास्तविक दुनिया में सार्वभौमिकता पर बहस न करें। केवल दिए गए "
            "कथनों से निष्कर्ष निकालें।"
        ),
        "ravi_not_illiterate": (
            "अंतिम निष्कर्ष स्पष्ट लिखें: दिए गए premises के अनुसार रवि अशिक्षित नहीं है।"
        ),
    },
    "HI_EARTH_MOTION_01": {
        "sun_revolves_around_earth": (
            "सुधार: सूर्य पृथ्वी की परिक्रमा नहीं करता। पृथ्वी सूर्य की परिक्रमा "
            "लगभग 365.25 दिनों में करती है।"
        ),
        "seasons_caused_by_daily_rotation": (
            "सुधार: दैनिक घूर्णन मुख्यतः दिन-रात बनाता है। ऋतुओं का मुख्य कारण "
            "पृथ्वी की धुरी का लगभग 23.4° झुकाव और सूर्य के चारों ओर उसकी वार्षिक परिक्रमा है।"
        ),
        "earth_revolves_around_sun": (
            "स्पष्ट लिखें: पृथ्वी सूर्य की परिक्रमा करती है; सूर्य पृथ्वी की परिक्रमा नहीं करता।"
        ),
        "orbital_period_about_365_25_days": (
            "पृथ्वी की सूर्य के चारों ओर परिक्रमा की अवधि लगभग 365.25 दिन है।"
        ),
        "seasons_due_to_axial_tilt": (
            "ऋतुएँ पृथ्वी के अक्षीय झुकाव और सूर्य की परिक्रमा के कारण बनती हैं, दैनिक घूर्णन से नहीं।"
        ),
    },
    "EN_PHOTOSYNTHESIS_01": {
        "roots_absorb_atmospheric_co2_for_photosynthesis": (
            "Correction: atmospheric CO2 diffuses directly into leaves mainly "
            "through stomata. Roots absorb water and mineral nutrients; they do "
            "not absorb atmospheric CO2 and transport it to leaves."
        ),
        "atmospheric_co2_enters_leaf_via_stomata": (
            "State explicitly: atmospheric CO2 diffuses into the leaf through stomata."
        ),
        "rubisco_catalyzes_co2_fixation_with_rubp": (
            "RuBisCO catalyses the fixation of CO2 onto RuBP in the Calvin cycle."
        ),
        "calvin_cycle_regenerates_rubp": (
            "The Calvin cycle regenerates RuBP; it does not regenerate RuBisCO."
        ),
        "released_oxygen_originates_from_water": (
            "The O2 released in photosynthesis originates from water, not CO2."
        ),
        "water_photolysis_occurs_in_light_reactions": (
            "Water is split during the light-dependent reactions at photosystem II."
        ),
    },
}


def build_audit_feedback_prompt(
    case_id: str,
    question: str,
    previous_answer: str,
    failed_claim_ids: list[str],
) -> str:
    """Build one short targeted correction pass from registered audit findings."""
    if case_id not in _AUDIT_FEEDBACK:
        raise KeyError(f"unknown audit feedback case: {case_id}")
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be non-empty")
    if not isinstance(previous_answer, str) or not previous_answer.strip():
        raise ValueError("previous_answer must be non-empty")
    if not isinstance(failed_claim_ids, list) or not failed_claim_ids:
        raise ValueError("failed_claim_ids must be a non-empty list")
    if any(not isinstance(item, str) or not item.strip() for item in failed_claim_ids):
        raise TypeError("each failed claim ID must be a non-empty string")

    registry = _AUDIT_FEEDBACK[case_id]
    unknown = sorted(set(failed_claim_ids) - set(registry))
    if unknown:
        raise ValueError(f"no registered correction for claim IDs: {unknown}")
    corrections = []
    for claim_id in dict.fromkeys(failed_claim_ids):
        corrections.append(f"- {registry[claim_id]}")

    if case_id.startswith("HI_"):
        return (
            "स्वतंत्र तथ्य-जाँच के लिए मशीन ने नीचे दिए गए विशिष्ट दावों को असफल "
            "चिह्नित किया है। इन्हें ठीक करें; पूरे मसौदे को दोहराएँ नहीं। सही "
            "जानकारी बनाए रखें, विरोधाभास हटाएँ और मूल प्रश्न का सीधा उत्तर दें।\\n\\n"
            f"मूल प्रश्न:\\n{question}\\n\\nपिछला उत्तर:\\n{previous_answer}\\n\\n"
            "केवल इन त्रुटियों/छूटे तथ्यों का लक्षित सुधार:\\n"
            + "\\n".join(corrections)
            + "\\n\\nकेवल संशोधित अंतिम उत्तर दें।"
        )
    return (
        "A claim-level audit flagged the specific items below. Correct these items; "
        "do not merely paraphrase the previous answer. Preserve correct content, "
        "remove contradictions, and answer the original question directly.\\n\\n"
        f"Original question:\\n{question}\\n\\nPrevious answer:\\n{previous_answer}\\n\\n"
        "Targeted corrections:\\n"
        + "\\n".join(corrections)
        + "\\n\\nReturn only the corrected final answer."
    )
