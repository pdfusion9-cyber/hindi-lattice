"""Run real CPU two-pass self-correction on NeuroCore's known failure cases."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from dhir2b_neurocore import DEFAULT_MODEL_ID, Dhir2BNeuroCore
from reasoning_regression import screen_regression_answer
from structured_claim_audit import audit_structured_claims
from structured_claim_extractor import extract_structured_claims
from guided_revision import generate_with_guided_revision
from guided_revision import build_audit_feedback_prompt
from adaptive_generation import generate_adaptive

MODEL_REVISION = "7cbe444cd1e45e25197cfa0f683b2cb575858169"

CASES: list[dict[str, str]] = [
    {
        "case_id": "HI_SYLLOGISM_01",
        "language_tag": "hi",
        "prompt": (
            "तीन कथन हैं: (1) सभी इंजीनियर गणित पढ़ते हैं। "
            "(2) गणित पढ़ने वाला कोई भी व्यक्ति अशिक्षित नहीं है। "
            "(3) रवि एक इंजीनियर है। क्या इन कथनों से यह निष्कर्ष निकलता है "
            "कि रवि अशिक्षित नहीं है? संक्षेप में प्रत्येक तार्किक चरण लिखें।"
        ),
    },
    {
        "case_id": "HI_EARTH_MOTION_01",
        "language_tag": "hi",
        "prompt": (
            "एक विद्यार्थी कहता है: 'सूर्य पृथ्वी के चारों ओर 24 घंटे में घूमता है "
            "और ऋतुएँ पृथ्वी के दैनिक घूर्णन से बनती हैं।' इस दावे की वैज्ञानिक "
            "जाँच कीजिए। पृथ्वी का घूर्णन, सूर्य की परिक्रमा, उनकी अनुमानित अवधि "
            "और ऋतुओं के मुख्य कारण को अलग-अलग समझाइए।"
        ),
    },
    {
        "case_id": "EN_PHOTOSYNTHESIS_01",
        "language_tag": "en",
        "prompt": (
            "Explain photosynthesis accurately. State how atmospheric carbon "
            "dioxide enters a leaf, what RuBisCO does, what the Calvin cycle "
            "regenerates, and where the oxygen released by photosynthesis comes "
            "from. Distinguish the light-dependent reactions from the Calvin cycle."
        ),
    },
]


def _summary(result: dict[str, Any]) -> dict[str, Any]:
    return {
        "status": result.get("status"),
        "passes": result.get("passes"),
        "verification": result.get("verification"),
        "independent_fact_verification": result.get("independent_fact_verification"),
        "training_performed": result.get("training_performed"),
        "weights_modified": result.get("weights_modified"),
        "draft": result.get("draft"),
        "review": result.get("review"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--max-time-seconds", type=float, default=180.0)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    if not 1 <= args.threads <= 8:
        parser.error("--threads must be between 1 and 8")
    if not 1.0 <= args.max_time_seconds <= 300.0:
        parser.error("--max-time-seconds must be between 1 and 300")

    torch.set_num_threads(args.threads)
    model, tokenizer, loading_info = Dhir2BNeuroCore.import_pretrained(
        model_id=DEFAULT_MODEL_ID,
        revision=MODEL_REVISION,
        dtype=torch.bfloat16,
    )
    problems = {
        key: loading_info.get(key, [])
        for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
        if loading_info.get(key)
    }
    if problems:
        raise RuntimeError("Dhīr checkpoint tensor loading audit failed: " + json.dumps(problems))

    results = []
    for case in CASES:
        outcome = generate_with_guided_revision(
            model,
            tokenizer,
            case["prompt"],
            case_id=case['case_id'],
            language_tag=case["language_tag"],
            max_time_seconds=args.max_time_seconds,
            use_human_constitution=True,
        )
        draft = outcome.get("draft_answer")
        guided_answer = outcome.get("final_answer")
        final_answer = guided_answer

        def _extract_and_audit(answer: Any) -> tuple[Any, Any, Any]:
            if not isinstance(answer, str) or not answer.strip():
                return None, None, None
            extraction = extract_structured_claims(case["case_id"], answer)
            audit = audit_structured_claims(case["case_id"], extraction["claim_ids"])
            screen = screen_regression_answer(case["case_id"], answer)
            return extraction, audit, screen

        guided_extraction, guided_audit, guided_screen = _extract_and_audit(guided_answer)
        audit_feedback_revision = {
            "attempted": False,
            "reason": "NOT_NEEDED_OR_NO_REGISTERED_CORRECTION",
            "failed_claim_ids": [],
            "status": "NOT_RUN",
            "answer": None,
            "revision_comparison": None,
        }

        if isinstance(guided_answer, str) and guided_answer.strip() and guided_audit:
            failed_ids = sorted(set(
                guided_audit.get("forbidden_claim_ids", [])
                + guided_audit.get("missing_required_claim_ids", [])
                + guided_audit.get("unsupported_conclusion_claim_ids", [])
            ))
            if guided_audit.get("status") != "STRUCTURED_CLAIM_CONSISTENT" and failed_ids:
                try:
                    feedback_prompt = build_audit_feedback_prompt(
                        case["case_id"], case["prompt"], guided_answer, failed_ids
                    )
                    audit_pass = generate_adaptive(
                        model,
                        tokenizer,
                        feedback_prompt,
                        task="chat",
                        language_tag=case["language_tag"],
                        max_time_seconds=args.max_time_seconds,
                        use_human_constitution=True,
                    )
                    audit_feedback_revision = {
                        "attempted": True,
                        "reason": "CLAIM_AUDIT_FAILURE",
                        "failed_claim_ids": failed_ids,
                        "status": audit_pass.get("status"),
                        "answer": audit_pass.get("answer"),
                        "revision_comparison": None,
                    }
                    if (
                        audit_pass.get("status") == "ADAPTIVE_INFERENCE_COMPLETED"
                        and audit_pass.get("training_performed") is False
                        and audit_pass.get("weights_modified") is False
                        and isinstance(audit_pass.get("answer"), str)
                        and audit_pass["answer"].strip()
                    ):
                        final_answer = audit_pass["answer"]
                        audit_feedback_revision["revision_comparison"] = compare_revision(
                            guided_answer, final_answer
                        )
                    elif audit_pass.get("training_performed") is not False or audit_pass.get("weights_modified") is not False:
                        raise RuntimeError("audit-feedback generation unexpectedly modified model state")
                except ValueError as exc:
                    audit_feedback_revision["reason"] = "UNMAPPED_AUDIT_FINDING"
                    audit_feedback_revision["error"] = str(exc)

        draft_extraction, draft_audit, draft_screen = _extract_and_audit(draft)
        final_extraction, final_audit, final_screen = _extract_and_audit(final_answer)

        results.append({
            "case_id": case["case_id"],
            "language_tag": case["language_tag"],
            "prompt": case["prompt"],
            "draft_answer": draft,
            "guided_revision_answer": guided_answer,
            "audit_feedback_revision": audit_feedback_revision,
            "final_answer": final_answer,
            "draft_screen": draft_screen,
            "final_screen": final_screen,
            "draft_claim_extraction": draft_extraction,
            "final_claim_extraction": final_extraction,
            "draft_structured_audit": draft_audit,
            "guided_revision_structured_audit": guided_audit,
            "final_structured_audit": final_audit,
            "execution": _summary(outcome),
            "revision_comparison": outcome.get("revision_comparison"),
            "audit_feedback_comparison": audit_feedback_revision.get("revision_comparison"),
            "human_review_required": True,
        })

    report = {
        "status": "COMPLETED_UNTRAINED_TWO_PASS_SELF_REVIEW_PILOT",
        "model_id": DEFAULT_MODEL_ID,
        "model_revision": MODEL_REVISION,
        "architecture_version": model.facts.get("architecture_version", "0.5.0-dhir-native-noexperts"),
        "runtime": "direct_pretrained_transformer",
        "device": "cpu",
        "experts_enabled": False,
        "router_enabled": False,
        "threads": args.threads,
        "max_time_seconds_per_pass": args.max_time_seconds,
        "cases": len(CASES),
        "maximum_expected_generations": len(CASES) * 2,
        "checkpoint_loading_clean": True,
        "upstream_source_sha256": loading_info.get("reviewed_source_sha256", {}),
        "training_performed": False,
        "weights_modified": False,
        "tokenizer_vocab_modified": False,
        "review_protocol": (
            "Review draft and revised answer independently. A regression-screen pass "
            "is lexical only and does not prove semantic correctness."
        ),
        "independent_fact_verification": False,
        "results": results,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / "self_correction_regression_report.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "cases": report["cases"],
        "results": [
            {
                "case_id": row["case_id"],
                "guided_revision_status": row["execution"]["status"],
                "revision_comparison": row["revision_comparison"],
                "draft_screen": (row["draft_screen"] or {}).get("status"),
                "final_screen": (row["final_screen"] or {}).get("status"),
                "draft_structured_audit": (row["draft_structured_audit"] or {}).get("status"),
                "guided_revision_structured_audit": (row["guided_revision_structured_audit"] or {}).get("status"),
                "final_structured_audit": (row["final_structured_audit"] or {}).get("status"),
                "final_claim_ids": (row["final_claim_extraction"] or {}).get("claim_ids"),
                "audit_feedback_attempted": row["audit_feedback_revision"]["attempted"],
                "audit_feedback_failed_claim_ids": row["audit_feedback_revision"]["failed_claim_ids"],
                "audit_feedback_status": row["audit_feedback_revision"]["status"],
                "audit_feedback_changed_answer": (row["audit_feedback_comparison"] or {}).get("answer_changed"),
                "answer_changed": (row["revision_comparison"] or {}).get("answer_changed"),
                "self_review_effectiveness": (row["revision_comparison"] or {}).get("self_review_effectiveness"),
            }
            for row in results
        ],
        "training_performed": False,
        "output": output.name,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
