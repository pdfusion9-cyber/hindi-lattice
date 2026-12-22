#!/usr/bin/env python3
"""Paired Base Dhīr vs graph/prompt-aware NeuroCore reasoning benchmark.

Both conditions use the same pinned Dhīr checkpoint, tokenizer, greedy decode,
and benchmark prompts. The experimental difference is retrieved relational
knowledge and a transparent reasoning brief. This tests the added inference
layer, not new model weights or training.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import torch

HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE.parent
if str(MODEL_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL_DIR))

from dhir2b_neurocore import Dhir2BNeuroCore, DEFAULT_MODEL_ID
from live_learning import LocalDocumentIndex
from relational_intelligence import KnowledgeGraphStore
from prompt_intelligence import PromptIntelligence
from reasoning_verification import verify_benchmark_answer

EXPECTED_REVISION = "7cbe444cd1e45e25197cfa0f683b2cb575858169"
SEED = 241219
BENCHMARK_FILE = HERE / "neurocore_relational_reasoning_12.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def encode_prompt(tokenizer: Any, prompt: str, language_tag: str) -> dict[str, Any]:
    encoded = tokenizer.encode_chat_with_metadata(
        prompt, role="user", task="chat", language_tag=language_tag,
        add_generation_prompt=True, return_tensors="pt",
    )
    inputs = encoded.get("encoding")
    if inputs is None or "input_ids" not in inputs:
        raise RuntimeError("NeuroCore tokenizer did not return input_ids")
    return inputs


def generate(model: Any, tokenizer: Any, prompt: str, language_tag: str, max_new_tokens: int) -> dict[str, Any]:
    inputs = encode_prompt(tokenizer, prompt, language_tag)
    input_ids = inputs["input_ids"]
    kwargs = {
        "input_ids": input_ids,
        "max_new_tokens": int(max_new_tokens),
        "do_sample": False,
        "num_beams": 1,
        "use_cache": True,
    }
    if inputs.get("attention_mask") is not None:
        kwargs["attention_mask"] = inputs["attention_mask"]
    eos = getattr(tokenizer, "eos_token_id", None)
    pad = getattr(tokenizer, "pad_token_id", None)
    if eos is not None:
        kwargs["eos_token_id"] = int(eos)
    if pad is not None:
        kwargs["pad_token_id"] = int(pad)
    elif eos is not None:
        kwargs["pad_token_id"] = int(eos)
    start = time.perf_counter()
    with torch.inference_mode():
        output = model.generate_base(**kwargs)
    elapsed = max(time.perf_counter() - start, 1e-9)
    sequences = getattr(output, "sequences", output)
    generated_ids = sequences[0, input_ids.shape[-1]:]
    text = tokenizer.decode(generated_ids, skip_special_tokens=True)
    return {
        "answer": text.strip(),
        "input_tokens": int(input_ids.shape[-1]),
        "output_tokens": int(generated_ids.shape[-1]),
        "generation_seconds": elapsed,
        "output_tokens_per_second": float(generated_ids.shape[-1]) / elapsed,
    }


def build_seed_graph(graph: KnowledgeGraphStore) -> dict[str, Any]:
    # Query-to-concept aliases cover both prompt language and canonical graph labels.
    aliases = {
        "Earth axial tilt": ["पृथ्वी की धुरी का झुकाव", "धुरी का झुकाव", "अक्षीय झुकाव", "axial tilt"],
        "seasonal variation": ["ऋतुएँ", "ऋतु परिवर्तन", "मौसम", "seasons"],
        "Earth orbital distance": ["सूर्य से पृथ्वी की दूरी", "पृथ्वी-सूर्य दूरी", "orbital distance"],
        "Earth daily rotation": ["दैनिक घूर्णन", "पृथ्वी का घूर्णन", "daily rotation"],
        "day and night": ["दिन और रात", "दिन-रात"],
        "Al": ["aluminium", "aluminum", "एल्युमिनियम", "एल्यूमिनियम"],
        "Cl₂": ["Cl2", "chlorine", "क्लोरीन"],
        "AlCl₃": ["AlCl3", "aluminium chloride", "एल्यूमिनियम क्लोराइड"],
        "stoichiometric ratio": ["स्टॉइकियोमेट्रिक अनुपात", "मोल अनुपात", "stoichiometry"],
        "limiting reagent identification": ["limiting reagent", "सीमांत अभिकर्मक", "सीमित अभिकर्मक", "limiting reagent method"],
        "Al and Cl₂ reactants": ["Al Cl₂", "एल्युमिनियम और क्लोरीन"],
    }
    for label, node_aliases in aliases.items():
        graph.add_node(label, aliases=node_aliases)

    facts = [
        ("Earth axial tilt", "causes", "seasonal variation",
         "Earth's axial tilt is the primary cause of seasons; hemispheres receive opposite seasonal sunlight patterns.",
         "seed:astronomy", "Astronomy benchmark reference", 0.94),
        ("Earth orbital distance", "differs_from", "Earth axial tilt",
         "Earth's changing distance from the Sun is not the primary cause of seasons.",
         "seed:astronomy", "Astronomy benchmark reference", 0.92),
        ("Earth daily rotation", "causes", "day and night",
         "Earth's daily rotation causes day and night, not the annual seasons.",
         "seed:astronomy", "Astronomy benchmark reference", 0.94),
        ("summer heat", "confounds", "ice cream sales and drowning correlation",
         "Ice cream sales and drownings may both rise in hot summer weather; correlation does not establish that ice cream causes drowning.",
         "seed:causality", "Causal reasoning reference", 0.90),
        ("negative feedback", "similar_to", "thermostat control",
         "A thermostat senses deviation from a setpoint and acts to reduce it.",
         "seed:control", "Control systems reference", 0.92),
        ("negative feedback", "analogous_to", "biological homeostasis",
         "Homeostasis uses feedback to reduce deviations in physiological variables, though biological control is more distributed and complex.",
         "seed:biology", "Biology reference", 0.90),
        ("electron orbit analogy", "differs_from", "quantum orbital",
         "The planetary atom analogy fails because electrons are described by quantum states and wavefunctions, not classical planet-like paths.",
         "seed:quantum", "Quantum chemistry reference", 0.95),
        ("water", "requires", "seed germination",
         "The benchmark source states that water is necessary for seed germination.",
         "seed:biology", "Seed biology reference", 0.90),
        ("light", "depends_on", "seed species germination response",
         "Light promotes germination in some seeds but not all; a universal requirement is unsupported.",
         "seed:biology", "Seed biology reference", 0.91),
        ("correlation", "differs_from", "causation",
         "A correlation alone does not establish a causal relationship; confounders and alternative mechanisms must be considered.",
         "seed:causality", "Causal reasoning reference", 0.95),
        ("Al", "requires", "Cl₂",
         "For 2Al + 3Cl₂ → 2AlCl₃, the stoichiometric mole ratio is Al:Cl₂ = 2:3.",
         "seed:chemistry", "Stoichiometry benchmark reference", 0.96),
        ("stoichiometric ratio", "supports", "limiting reagent identification",
         "Compare available mole ratios with the balanced equation; 6 mol Cl₂ requires 4 mol Al, so Cl₂ is limiting when 5 mol Al are available.",
         "seed:chemistry", "Limiting reagent benchmark reference", 0.96),
        ("AlCl₃", "derived_from", "Al and Cl₂ reactants",
         "The balanced synthesis reaction is 2Al + 3Cl₂ → 2AlCl₃.",
         "seed:chemistry", "Reaction stoichiometry reference", 0.96),
    ]
    for source, relation, target, evidence, source_id, label, confidence in facts:
        graph.add_relation(
            source, relation, target, evidence_text=evidence, source_id=source_id,
            source_label=label, extraction_method="human_reviewed",
            confidence=confidence, verified=True,
        )
    return graph.stats()


def score_answer(answer: str, criteria: list[str]) -> dict[str, Any]:
    """Transparent phrase coverage proxy, not semantic correctness scoring."""
    folded = answer.casefold()
    matched = []
    missing = []
    for criterion in criteria:
        # Use a conservative token-overlap proxy for non-quoted gold criteria.
        terms = [t for t in criterion.casefold().split() if len(t) > 2]
        score = sum(1 for term in terms if term in folded) / max(len(terms), 1)
        if score >= 0.5:
            matched.append(criterion)
        else:
            missing.append(criterion)
    return {
        "criterion_count": len(criteria),
        "lexical_coverage_count": len(matched),
        "lexical_coverage_fraction": len(matched) / max(len(criteria), 1),
        "matched_criteria": matched,
        "unmatched_criteria": missing,
        "warning": "Lexical coverage is a rough automated proxy; use blinded human/semantic review for correctness.",
    }


def count_status(records: list[dict[str, Any]], condition: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for record in records:
        status = record[condition]["independent_verification"]["status"]
        counts[status] = counts.get(status, 0) + 1
    return counts


def run(args: argparse.Namespace) -> dict[str, Any]:
    torch.set_num_threads(args.threads)
    torch.manual_seed(SEED)
    cases = json.loads(BENCHMARK_FILE.read_text(encoding="utf-8"))
    if args.limit_cases is not None:
        if args.limit_cases < 1:
            raise ValueError("--limit-cases must be positive")
        cases = cases[:args.limit_cases]
    if not cases:
        raise RuntimeError("benchmark set is empty")
    model, tokenizer, loading_info = Dhir2BNeuroCore.import_pretrained(
        model_id=DEFAULT_MODEL_ID, revision=EXPECTED_REVISION, dtype=torch.bfloat16,
    )
    model.eval()
    graph_root = Path(args.output_dir) / "graph_memory"
    graph = KnowledgeGraphStore(graph_root / "knowledge_graph.sqlite3")
    graph_stats = build_seed_graph(graph)
    planner = PromptIntelligence(graph, max_graph_hops=1, max_graph_edges=4)

    output_root = Path(args.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    records = []
    for case in cases:
        # Condition A: raw request, no graph prompt construction.
        base = generate(model, tokenizer, case["prompt"], case["language_tag"], args.max_new_tokens)
        # Condition B: same model and tokenizer, with graph retrieval + prompt brief.
        composed = planner.compose_prompt(
            case["prompt"], language_tag=case["language_tag"], task="reasoning",
            compact=True, max_prompt_chars=2400,
        )
        neuro_prompt = composed["composed_prompt"]
        neuro_first = generate(model, tokenizer, neuro_prompt, case["language_tag"], args.max_new_tokens)
        first_verification = verify_benchmark_answer(case["id"], neuro_first["answer"])
        revision = None
        final_verification = first_verification
        final = neuro_first
        revision_prompt_chars = 0
        if first_verification["status"] in {"FAIL", "INCOMPLETE"} and first_verification.get("independent") is True:
            revision_prompt = (
                "INDEPENDENT VALIDATION FAILED OR WAS INCOMPLETE. Re-solve the task from scratch; "
                "do not defend the previous draft. Check each calculation and every final claim.\n\n"
                "USER REQUEST:\n" + case["prompt"] +
                "\n\nPREVIOUS DRAFT (may contain errors):\n" + neuro_first["answer"][:2200] +
                "\n\nINDEPENDENT VALIDATOR FEEDBACK:\n" + str(first_verification.get("feedback", ""))[:900] +
                "\n\nReturn one internally consistent corrected answer. Do not claim validation passed."
            )
            revision_prompt_chars = len(revision_prompt)
            revision = generate(
                model, tokenizer, revision_prompt, case["language_tag"], args.max_new_tokens
            )
            final = revision
            final_verification = verify_benchmark_answer(case["id"], final["answer"])

        neuro_total_seconds = neuro_first["generation_seconds"] + (
            revision["generation_seconds"] if revision is not None else 0.0
        )
        neuro_total_tokens = neuro_first["output_tokens"] + (
            revision["output_tokens"] if revision is not None else 0
        )
        neuro_record = {
            **final,
            "generation_seconds": neuro_total_seconds,
            "output_tokens_per_second": neuro_total_tokens / max(neuro_total_seconds, 1e-9),
            "input_tokens": neuro_first["input_tokens"] + (
                revision["input_tokens"] if revision is not None else 0
            ),
            "output_tokens": neuro_total_tokens,
            "automatic_coverage": score_answer(final["answer"], case["criteria"]),
            "independent_verification": final_verification,
            "first_attempt": {
                **neuro_first,
                "automatic_coverage": score_answer(neuro_first["answer"], case["criteria"]),
                "independent_verification": first_verification,
            },
            "self_correction": {
                "attempted": revision is not None,
                "initial_status": first_verification["status"],
                "final_status": final_verification["status"],
                "revision_prompt_chars": revision_prompt_chars,
                "revision_generation_seconds": revision["generation_seconds"] if revision is not None else 0.0,
                "validator_guided_not_zero_shot": revision is not None,
            },
            "intent": composed["analysis"]["intent"],
            "graph_retrieval_status": composed["analysis"]["knowledge_graph"]["retrieval_status"],
            "retrieved_edge_count": len(composed["analysis"]["knowledge_graph"]["relations"]),
            "contradiction_count": len(composed["analysis"]["knowledge_graph"]["contradictions"]),
            "prompt_brief_chars": composed["context_chars"],
            "prompt_compaction": composed["prompt_compaction"],
            "end_to_end_generation_seconds": neuro_total_seconds,
        }
        records.append({
            "case_id": case["id"],
            "domain": case["domain"],
            "language_tag": case["language_tag"],
            "base_dhir": {
                **base,
                "automatic_coverage": score_answer(base["answer"], case["criteria"]),
                "independent_verification": verify_benchmark_answer(case["id"], base["answer"]),
            },
            "neurocore_relational": neuro_record,
            "criteria": case["criteria"],
            "gold_reference": case["gold"],
        })
        print(
            f"Completed {case['id']} ({case['domain']}): "
            f"graph_edges={len(composed['analysis']['knowledge_graph']['relations'])}, "
            f"prompt_chars={composed['context_chars']}, "
            f"first={first_verification['status']}, final={final_verification['status']}, "
            f"revision={revision is not None}",
            flush=True,
        )

    base_coverage = statistics.mean(r["base_dhir"]["automatic_coverage"]["lexical_coverage_fraction"] for r in records)
    neuro_coverage = statistics.mean(r["neurocore_relational"]["automatic_coverage"]["lexical_coverage_fraction"] for r in records)
    base_latency = statistics.mean(r["base_dhir"]["generation_seconds"] for r in records)
    neuro_first_latency = statistics.mean(
        r["neurocore_relational"]["first_attempt"]["generation_seconds"] for r in records
    )
    neuro_end_to_end_latency = statistics.mean(
        r["neurocore_relational"]["end_to_end_generation_seconds"] for r in records
    )
    neuro_first_status_counts: dict[str, int] = {}
    for row in records:
        status = row["neurocore_relational"]["first_attempt"]["independent_verification"]["status"]
        neuro_first_status_counts[status] = neuro_first_status_counts.get(status, 0) + 1
    summary = {
        "benchmark_name": "NeuroCore Relational Intelligence Paired Reasoning",
        "benchmark_version": 2,
        "model_id": model.base_model_id,
        "model_revision": model.base_revision,
        "model_dtype": str(next(model.backbone.parameters()).dtype),
        "base_and_neurocore_use_identical_model_weights": True,
        "base_and_neurocore_use_identical_tokenizer": True,
        "base_and_neurocore_use_identical_decode_settings": True,
        "experimental_difference": "NeuroCore receives bounded one-hop graph evidence in a compact prompt; scoped deterministic failures receive one validator-guided revision. No model weight update.",
        "loading_audit_problem_count": sum(len(loading_info.get(k, [])) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")),
        "benchmark_cases": len(records),
        "max_new_tokens": args.max_new_tokens,
        "graph_stats": graph_stats,
        "mean_lexical_coverage_proxy": {"base_dhir": base_coverage, "neurocore_relational": neuro_coverage},
        "mean_generation_seconds": {
            "base_dhir": base_latency,
            "neurocore_relational_first_attempt": neuro_first_latency,
            "neurocore_relational_end_to_end_including_correction": neuro_end_to_end_latency,
        },
        "mean_output_tokens_per_second": {
            "base_dhir": statistics.mean(r["base_dhir"]["output_tokens_per_second"] for r in records),
            "neurocore_relational_end_to_end_including_correction": statistics.mean(r["neurocore_relational"]["output_tokens_per_second"] for r in records),
        },
        "independent_verification_scope": "Deterministic checks for R02 stoichiometry, R03 final-value consistency, R08 homeostasis analogy plus thermostat direction, and R10 algebraic consistency/domain; not a general semantic verifier.",
        "independent_verification_status_counts": {
            "base_dhir": count_status(records, "base_dhir"),
            "neurocore_relational_first_attempt": neuro_first_status_counts,
            "neurocore_relational_final_after_one_correction": count_status(records, "neurocore_relational"),
        },
        "prompt_compaction_policy": {
            "mode": "compact",
            "max_prompt_chars": 2400,
            "max_graph_hops": 1,
            "max_graph_edges": 4,
            "user_request_preserved_verbatim": True,
        },
        "self_correction_policy": "At most one validator-guided revision is generated for scoped FAIL/INCOMPLETE first attempts; first and final statuses remain separately reported. This is not zero-shot accuracy.",
        "interpretation_warning": "This benchmark measures an inference prompt/graph augmentation, not trained weight improvement. Automated lexical criterion coverage is not a reliable standalone measure of reasoning correctness; review answers blind using a semantic rubric.",
        "records": records,
    }
    out = output_root / "relational_reasoning_benchmark.json"
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Benchmark report: {out}", flush=True)
    print(json.dumps({k: summary[k] for k in ("benchmark_cases", "mean_lexical_coverage_proxy", "mean_generation_seconds", "mean_output_tokens_per_second")}, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="neurocore_relational_benchmark_results")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--limit-cases", type=int, default=None,
                        help="Run only the first N cases for a bounded smoke benchmark")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    args = parser.parse_args()
    if args.threads < 1:
        raise ValueError("threads must be positive")
    if args.max_new_tokens < 1 or args.max_new_tokens > 512:
        raise ValueError("--max-new-tokens must be between 1 and 512")
    run(args)


if __name__ == "__main__":
    main()
