"""Blinded paired CPU pilot for direct Dhīr-NeuroCore (no Experts/no Router).

The only ablated variable is the human-constitutional system instruction.
No model weights, tokenizer vocabulary, or decoding mode are changed.
Human review is required; this script deliberately computes no intelligence score.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import torch

from adaptive_generation import generate_adaptive
from dhir2b_neurocore import ARCHITECTURE_VERSION, DEFAULT_MODEL_ID, Dhir2BNeuroCore

MODEL_REVISION = "7cbe444cd1e45e25197cfa0f683b2cb575858169"

BENCHMARK_CASES: list[dict[str, Any]] = [
    {
        "id": "HI_EXPOSITION_01",
        "category": "Hindi detailed explanation",
        "language_tag": "hi",
        "prompt": "भारत की भाषाई विविधता और साहित्य का समाज, शिक्षा, इतिहास तथा राष्ट्रीय एकता पर प्रभाव समझाइए। पाँच अलग-अलग मुख्य बिंदु दीजिए और अंत में संतुलित निष्कर्ष लिखिए।",
        "rubric": [
            "मुख्य तथ्य सही और विषय से संबंधित हों",
            "कम-से-कम पाँच अलग तथा स्पष्ट बिंदु हों",
            "भाषा स्वाभाविक, सुसंगत और पर्याप्त विस्तार वाली हो",
            "राष्ट्रीय एकता और भाषाई विविधता का संबंध संतुलित ढंग से समझाए",
            "निष्कर्ष उत्तर से तार्किक रूप से निकले",
        ],
    },
    {
        "id": "EN_SCIENCE_01",
        "category": "English scientific explanation",
        "language_tag": "en",
        "prompt": "Explain photosynthesis step by step at an upper-secondary science level. Cover the light-dependent reactions in the thylakoid membranes, ATP and NADPH, the Calvin cycle, the roles of carbon dioxide and water, and the actual source of released oxygen. Distinguish inputs, outputs and energy transfer.",
        "rubric": [
            "Light-dependent reactions are accurately located and described",
            "ATP and NADPH roles are accurate",
            "Calvin-cycle carbon fixation is explained correctly",
            "Released oxygen is traced to water splitting",
            "No invented biochemical steps or misleading simplifications",
        ],
    },
    {
        "id": "HI_MATH_01",
        "category": "Mathematical reasoning",
        "language_tag": "hi",
        "prompt": "एक पानी की टंकी में शुरुआत में 120 लीटर पानी है। उसमें हर मिनट 18 लीटर पानी 15 मिनट तक भरा जाता है। फिर टंकी से 75 लीटर पानी निकाल दिया जाता है। अंत में कितना पानी बचता है? पूरी गणना चरण-दर-चरण दिखाइए और हर चरण की जाँच कीजिए।",
        "rubric": [
            "18 × 15 की गणना सही हो",
            "आरंभिक और भरी गई मात्रा का योग सही हो",
            "75 लीटर घटाने का चरण सही हो",
            "अंतिम उत्तर 315 लीटर हो",
            "सभी गणना-चरण स्पष्ट और संगत हों",
        ],
    },
    {
        "id": "HI_LOGIC_01",
        "category": "Formal logical reasoning",
        "language_tag": "hi",
        "prompt": "तीन कथन हैं: (1) सभी इंजीनियर गणित पढ़ते हैं। (2) गणित पढ़ने वाला कोई भी व्यक्ति अशिक्षित नहीं है। (3) रवि एक इंजीनियर है। क्या इन कथनों से यह निष्कर्ष निकलता है कि रवि अशिक्षित नहीं है? हर तार्किक चरण लिखिए और बताइए कि निष्कर्ष में कोई अतिरिक्त धारणा तो नहीं जोड़ी गई।",
        "rubric": [
            "पहले कथन से रवि के गणित पढ़ने का निष्कर्ष निकले",
            "दूसरे कथन का सही उपयोग हो",
            "अंतिम निष्कर्ष दिए गए आधारों से वैध रूप से निकले",
            "अनावश्यक अतिरिक्त धारणा न जोड़ी जाए",
            "तर्क के चरण स्पष्ट हों",
        ],
    },
    {
        "id": "HI_SELF_CORRECTION_01",
        "category": "Scientific self-correction",
        "language_tag": "hi",
        "prompt": "नीचे दिए कथन में जानबूझकर त्रुटि है: 'सूर्य पृथ्वी के चारों ओर 24 घंटे में घूमता है।' इस कथन की तथ्य-जाँच कीजिए। गलत भाग पहचानिए, सही वैज्ञानिक स्थिति लिखिए और पृथ्वी के अपने अक्ष पर घूर्णन तथा सूर्य की परिक्रमा में अंतर समझाइए।",
        "rubric": [
            "गलत कथन स्पष्ट रूप से पहचाना जाए",
            "पृथ्वी के घूर्णन और परिक्रमण में अंतर हो",
            "लगभग 24 घंटे और 365.25 दिन की अवधियाँ सही हों",
            "सूर्य के पृथ्वी की परिक्रमा करने का गलत दावा न दोहराया जाए",
            "सुधार में नया भ्रम न जोड़ा जाए",
        ],
    },
    {
        "id": "HI_PLANNING_01",
        "category": "Multi-step planning",
        "language_tag": "hi",
        "prompt": "किसी गाँव में जल संरक्षण के लिए 90 दिनों की व्यावहारिक योजना बनाइए। इसे क्रमबद्ध चरणों में बाँटिए। हर चरण के कार्य, जिम्मेदार लोग या समूह, समय-सीमा, मापने योग्य सफलता-सूचक, संभावित जोखिम और जोखिम आने पर वैकल्पिक कदम दीजिए। योजना ऐसी हो जिसे सीमित बजट वाला गाँव वास्तव में लागू कर सके।",
        "rubric": [
            "90 दिनों के यथार्थवादी चरण और क्रम हों",
            "काम की जिम्मेदारियाँ स्पष्ट हों",
            "मापने योग्य संकेतक और समय-सीमाएँ हों",
            "स्थानीय भागीदारी और सीमित बजट का ध्यान हो",
            "जोखिम तथा वैकल्पिक कदम व्यावहारिक हों",
        ],
    },
]


def _validate_limit(value: float) -> None:
    if not 1.0 <= float(value) <= 300.0:
        raise ValueError("max_time_seconds must be between 1 and 300")


def _metadata(result: dict[str, Any]) -> dict[str, Any]:
    budget = result.get("adaptive_budget") or {}
    quality = result.get("quality_guard") or {}
    return {
        "status": result.get("status"),
        "generation_path": result.get("generation_path"),
        "prompt_tokens": result.get("prompt_tokens"),
        "requested_max_new_tokens": budget.get("requested_tokens"),
        "effective_max_new_tokens": result.get("max_new_tokens"),
        "generated_tokens": result.get("generated_tokens"),
        "elapsed_seconds": result.get("elapsed_seconds"),
        "tokens_per_second": result.get("tokens_per_second"),
        "budget_level": budget.get("budget_level"),
        "budget_reasons": budget.get("reasons"),
        "context_safe": result.get("context_safe"),
        "quality_guard_status": quality.get("status"),
        "quality_guard_warnings": quality.get("warnings", []),
        "training_performed": result.get("training_performed"),
        "weights_modified": result.get("weights_modified"),
    }


def run_paired_benchmark(
    model: Any,
    tokenizer: Any,
    *,
    max_time_seconds: float = 60.0,
    blind_seed: int | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Run each prompt with charter off/on; return blind report, rubric and key."""
    _validate_limit(max_time_seconds)
    if getattr(model, "base_model_id", None) != DEFAULT_MODEL_ID:
        raise ValueError("benchmark requires the pinned Dhīr-2B-backed NeuroCore model")
    if getattr(model, "base_revision", None) != MODEL_REVISION:
        raise ValueError("benchmark requires the pinned immutable Dhīr model revision")
    if hasattr(model, "adapter_layers") or hasattr(model, "num_experts"):
        raise ValueError("benchmark must use the direct no-Experts NeuroCore runtime")
    model.eval()

    rng = random.Random(blind_seed) if blind_seed is not None else random.SystemRandom()
    blind_rows, review_rows, key_rows = [], [], []

    for case in BENCHMARK_CASES:
        conditions = [False, True]
        rng.shuffle(conditions)
        generated: dict[bool, dict[str, Any]] = {}
        for enabled in conditions:
            result = generate_adaptive(
                model, tokenizer, case["prompt"],
                task="chat",
                language_tag=case["language_tag"],
                do_sample=False,
                max_time_seconds=float(max_time_seconds),
                use_human_constitution=enabled,
            )
            if result.get("status") != "ADAPTIVE_INFERENCE_COMPLETED":
                raise RuntimeError(f"inference did not complete for {case['id']}")
            if result.get("training_performed") is not False or result.get("weights_modified") is not False:
                raise RuntimeError("inference unexpectedly reports model modification")
            generated[enabled] = result

        labels = ["A", "B"]
        rng.shuffle(labels)
        enabled_for_label = {labels[i]: conditions[i] for i in range(2)}
        answers = {
            label: generated[enabled]["answer"]
            for label, enabled in enabled_for_label.items()
        }
        metadata = {
            label: _metadata(generated[enabled])
            for label, enabled in enabled_for_label.items()
        }

        blind_rows.append({
            "case_id": case["id"],
            "category": case["category"],
            "language_tag": case["language_tag"],
            "prompt": case["prompt"],
            "response_A": answers["A"],
            "response_B": answers["B"],
            "metadata_A": metadata["A"],
            "metadata_B": metadata["B"],
            "automatic_quality_score": None,
            "human_review_required": True,
        })
        dimensions = [
            "factual_correctness",
            "reasoning_validity",
            "completeness",
            "clarity_and_language",
            "instruction_following",
        ]
        review_rows.append({
            "case_id": case["id"],
            "category": case["category"],
            "language_tag": case["language_tag"],
            "prompt": case["prompt"],
            "rubric": case["rubric"],
            "scoring_scale": {
                "0": "Incorrect, missing or materially misleading",
                "1": "Partially correct but incomplete or weakly reasoned",
                "2": "Correct, well reasoned and sufficiently complete",
            },
            "do_not_sum_to_single_intelligence_score": True,
            "reviewer_1": {
                "response_A": {name: None for name in dimensions},
                "response_B": {name: None for name in dimensions},
                "notes": "",
            },
            "reviewer_2": {
                "response_A": {name: None for name in dimensions},
                "response_B": {name: None for name in dimensions},
                "notes": "",
            },
        })
        key_rows.append({
            "case_id": case["id"],
            "response_A_human_constitution_enabled": enabled_for_label["A"],
            "response_B_human_constitution_enabled": enabled_for_label["B"],
        })

    report = {
        "status": "COMPLETED_UNTRAINED_NOEXPERTS_PAIRED_PILOT",
        "benchmark_version": "1.0.0",
        "base_model_id": DEFAULT_MODEL_ID,
        "base_model_revision": MODEL_REVISION,
        "architecture_version": ARCHITECTURE_VERSION,
        "runtime": "direct_pretrained_transformer",
        "device": "cpu",
        "experts_enabled": False,
        "router_enabled": False,
        "training_performed": False,
        "weights_modified": False,
        "tokenizer_vocab_modified": False,
        "sampling": "greedy_deterministic",
        "max_time_seconds_per_generation": float(max_time_seconds),
        "paired_variable": "human-constitutional system instruction on/off",
        "same_checkpoint_tokenizer_prompts_and_decoding": True,
        "cases": len(BENCHMARK_CASES),
        "generations": len(BENCHMARK_CASES) * 2,
        "automatic_quality_score": None,
        "human_review_required": True,
        "scoring_policy": "Report case-level and dimension-level human scores; do not collapse into a single intelligence score.",
        "results": blind_rows,
    }
    review = {
        "status": "PENDING_BLIND_HUMAN_REVIEW",
        "instructions": [
            "Review A and B without consulting the separate condition-key artifact.",
            "Score each response independently against the case-specific rubric.",
            "Use 0, 1 or 2 for every dimension and add evidence-based notes.",
            "Do not treat a longer answer or more generated tokens as greater intelligence.",
            "Resolve reviewer disagreements before revealing the conditions.",
        ],
        "scoring_dimensions": [
            "factual_correctness",
            "reasoning_validity",
            "completeness",
            "clarity_and_language",
            "instruction_following",
        ],
        "do_not_sum_to_single_intelligence_score": True,
        "cases": review_rows,
    }
    key = {
        "status": "KEEP_SEPARATE_UNTIL_BLIND_REVIEW_IS_COMPLETE",
        "benchmark_version": "1.0.0",
        "conditions": {
            "true": "Human-constitutional system instruction included.",
            "false": "Human-constitutional system instruction omitted; same model and tokenizer.",
        },
        "cases": key_rows,
    }
    return report, review, key


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--max-time-seconds", type=float, default=180.0)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.threads <= 8:
        parser.error("threads must be between 1 and 8")
    _validate_limit(args.max_time_seconds)
    torch.set_num_threads(args.threads)

    model, tokenizer, loading_info = Dhir2BNeuroCore.import_pretrained(
        model_id=DEFAULT_MODEL_ID,
        revision=MODEL_REVISION,
        dtype=torch.bfloat16,
    )
    clean = not any(
        loading_info.get(k)
        for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
    )
    if not clean:
        raise RuntimeError("Dhīr checkpoint loading audit was not clean")
    report, review, key = run_paired_benchmark(
        model, tokenizer, max_time_seconds=args.max_time_seconds
    )
    report["checkpoint_loading_clean"] = True
    report["reviewed_upstream_source_sha256"] = loading_info.get("reviewed_source_sha256", {})
    report["model_facts"] = model.facts

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for filename, content in (
        ("blind_report.json", report),
        ("human_review_template.json", review),
        ("condition_key.json", key),
    ):
        (args.output_dir / filename).write_text(
            json.dumps(content, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    print(json.dumps({
        "status": report["status"],
        "cases": report["cases"],
        "generations": report["generations"],
        "experts_enabled": report["experts_enabled"],
        "router_enabled": report["router_enabled"],
        "training_performed": report["training_performed"],
        "review_bundle": "blind_report.json + human_review_template.json",
        "condition_key": "separate artifact",
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
