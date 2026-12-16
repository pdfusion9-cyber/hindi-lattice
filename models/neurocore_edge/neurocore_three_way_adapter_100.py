"""Three-way CPU evaluation: raw Dhīr, NeuroCore wrapper, and trained LoRA adapter."""
from __future__ import annotations
import argparse, hashlib, json, statistics
from pathlib import Path
from typing import Any
import torch
from safetensors.torch import load_file
from cpu_lora_pilot import attach_lora
from dhir2b_neurocore import ARCHITECTURE_VERSION, DEFAULT_MODEL_ID, Dhir2BNeuroCore
from neurocore_base_vs_neurocore_100 import BENCHMARK_CASES, MODEL_REVISION, _generate

EXPECTED_ADAPTER_SHA256 = "56ef8a623ea94c1f8782e9be08afe4d4c830d112443987c52c46e0a002a5bc0e"
EXPECTED_TARGETS = [
    "model.layers.26.self_attn.q_proj",
    "model.layers.26.self_attn.v_proj",
    "model.layers.27.self_attn.q_proj",
    "model.layers.27.self_attn.v_proj",
]

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def copy_adapter_tensors(backbone: torch.nn.Module, adapter_state: dict[str, torch.Tensor]) -> None:
    """Copy adapter-only tensors after strict key, shape, and dtype checks."""
    parameters = {name: p for name, p in backbone.named_parameters()
                  if ".lora_A" in name or ".lora_B" in name}
    if set(adapter_state) != set(parameters):
        missing = sorted(set(parameters) - set(adapter_state))
        unexpected = sorted(set(adapter_state) - set(parameters))
        raise ValueError(f"adapter keys mismatch; missing={missing}, unexpected={unexpected}")
    for name, parameter in parameters.items():
        tensor = adapter_state[name]
        if tuple(tensor.shape) != tuple(parameter.shape):
            raise ValueError(f"adapter shape mismatch for {name}: checkpoint={tuple(tensor.shape)} model={tuple(parameter.shape)}")
        if tensor.dtype != torch.float32 or parameter.dtype != torch.float32:
            raise ValueError(f"adapter tensor must be FP32: {name}")
    with torch.no_grad():
        for name, parameter in parameters.items():
            parameter.copy_(adapter_state[name].to(device=parameter.device))

def load_adapter(backbone: torch.nn.Module, adapter_path: Path, report_path: Path) -> dict[str, Any]:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("status") != "COMPLETED_ISOLATED_CPU_LORA_FEASIBILITY_PILOT":
        raise ValueError("source report is not a completed CPU LoRA pilot")
    if report.get("base_model_id") != DEFAULT_MODEL_ID or report.get("base_model_revision") != MODEL_REVISION:
        raise ValueError("adapter base model or pinned revision does not match")
    if report.get("lora_rank") != 2 or report.get("target_layers") != EXPECTED_TARGETS:
        raise ValueError("adapter rank or target-layer audit mismatch")
    actual_hash = sha256_file(adapter_path)
    if actual_hash != EXPECTED_ADAPTER_SHA256 or actual_hash != report.get("adapter_sha256"):
        raise ValueError("adapter SHA-256 does not match verified pilot artifact")
    targets = attach_lora(backbone, rank=2, last_layers=2)
    if targets != EXPECTED_TARGETS:
        raise ValueError(f"runtime LoRA targets changed: {targets}")
    state = load_file(str(adapter_path), device="cpu")
    copy_adapter_tensors(backbone, state)
    return {"sha256": actual_hash, "source_report": report,
            "target_layers": targets, "loaded_tensor_count": len(state)}

def build_three_way_review(report: dict[str, Any]) -> dict[str, Any]:
    dims = ["factual_correctness", "reasoning_validity", "completeness",
            "clarity_language", "instruction_following"]
    cases = []
    for row in report["results"]:
        cases.append({
            "case_id": row["id"], "language": row["language_tag"],
            "category": row["category"], "prompt": row["prompt"],
            "reference_points": row["reference_points"], "rubric": row["rubric"],
            "reviewer_1": {c: {d: None for d in dims} for c in ("base_dhir","neurocore_direct","neurocore_with_adapter")},
            "reviewer_2": {c: {d: None for d in dims} for c in ("base_dhir","neurocore_direct","neurocore_with_adapter")},
            "notes": "",
            "scale": {"0":"incorrect or materially misleading","1":"partially correct or incomplete","2":"correct and sufficiently reasoned"},
        })
    return {
        "status":"PENDING_INDEPENDENT_HUMAN_REVIEW", "reviewers_required":2,
        "dimensions":dims, "do_not_collapse_dimensions_into_one_intelligence_score":True,
        "instructions":"Score each answer independently against reference points. Do not infer quality from token count, loss, or generation speed.",
        "cases":cases,
    }

def _summary(rows: list[dict[str, Any]], left: str, right: str) -> dict[str, Any]:
    return {
        "exact_answer_matches":sum(row[left]["answer"] == row[right]["answer"] for row in rows),
        "left_token_limit_hits":sum(row[left]["limit_reached"] for row in rows),
        "right_token_limit_hits":sum(row[right]["limit_reached"] for row in rows),
        "left_mean_tokens_per_second":round(statistics.mean(row[left]["tokens_per_second"] for row in rows),3),
        "right_mean_tokens_per_second":round(statistics.mean(row[right]["tokens_per_second"] for row in rows),3),
        "left_mean_seconds":round(statistics.mean(row[left]["elapsed_seconds"] for row in rows),3),
        "right_mean_seconds":round(statistics.mean(row[right]["elapsed_seconds"] for row in rows),3),
    }

def run_three_way(model: Any, tokenizer: Any, adapter_path: Path, adapter_report_path: Path,
                  *, max_new_tokens: int=128, max_time_seconds: float=60.0) -> dict[str, Any]:
    rows=[]
    # Both unadapted conditions finish before adapter modules are attached.
    for case in BENCHMARK_CASES:
        base=_generate(model,tokenizer,case,"base_dhir",max_new_tokens,max_time_seconds)
        direct=_generate(model,tokenizer,case,"neurocore_direct",max_new_tokens,max_time_seconds)
        rows.append({**case,"base_dhir":base,"neurocore_direct":direct})
    adapter_info=load_adapter(model.backbone,adapter_path,adapter_report_path)
    model.eval()
    for row,case in zip(rows,BENCHMARK_CASES):
        row["neurocore_with_adapter"]=_generate(model,tokenizer,case,"neurocore_with_adapter",max_new_tokens,max_time_seconds)
        row["exact_base_direct_match"]=row["base_dhir"]["answer"]==row["neurocore_direct"]["answer"]
        row["exact_base_adapter_match"]=row["base_dhir"]["answer"]==row["neurocore_with_adapter"]["answer"]
        row["exact_direct_adapter_match"]=row["neurocore_direct"]["answer"]==row["neurocore_with_adapter"]["answer"]
        row["human_review_required"]=True
    return {
        "status":"COMPLETED_UNTRAINED_VS_TRAINED_ADAPTER_THREE_WAY_100",
        "benchmark_version":"1.0.0","base_model_id":DEFAULT_MODEL_ID,
        "base_model_revision":MODEL_REVISION,"architecture_version":ARCHITECTURE_VERSION,
        "device":"cpu","dtype":str(next(model.backbone.parameters()).dtype),
        "cases":len(rows),"generations":len(rows)*3,
        "language_counts":{"hi":sum(x["language_tag"]=="hi" for x in rows),"en":sum(x["language_tag"]=="en" for x in rows)},
        "max_new_tokens":max_new_tokens,"max_time_seconds_per_generation":max_time_seconds,
        "sampling":"greedy_deterministic","same_checkpoint_tokenizer_prompts_decoding_and_limits":True,
        "adapter":{
            "sha256":adapter_info["sha256"],"loaded_tensor_count":adapter_info["loaded_tensor_count"],
            "target_layers":adapter_info["target_layers"],
            "training_steps":adapter_info["source_report"]["training_steps"],
            "training_rows":adapter_info["source_report"]["train_rows"],
            "validation_rows":adapter_info["source_report"]["validation_rows"],
            "pilot_validation_loss_before":adapter_info["source_report"]["initial_validation_loss"],
            "pilot_validation_loss_after":adapter_info["source_report"]["final_validation_loss"],
            "pilot_validation_loss_delta":adapter_info["source_report"]["validation_loss_delta"],
        },
        "pairwise_technical_comparison":{
            "base_dhir_vs_neurocore_direct":_summary(rows,"base_dhir","neurocore_direct"),
            "base_dhir_vs_neurocore_with_adapter":_summary(rows,"base_dhir","neurocore_with_adapter"),
            "neurocore_direct_vs_neurocore_with_adapter":_summary(rows,"neurocore_direct","neurocore_with_adapter"),
        },
        "quality_score":None,"human_review_required":True,
        "training_performed_in_this_run":False,"adapter_loaded_for_inference_only":True,
        "adapter_merged":False,"canonical_checkpoint_modified":False,"tokenizer_vocab_modified":False,
        "interpretation":"Greedy output differences do not by themselves establish better reasoning. Independent human scoring against references is required.",
        "results":rows,
    }

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter",type=Path,required=True)
    parser.add_argument("--adapter-report",type=Path,required=True)
    parser.add_argument("--output-dir",type=Path,required=True)
    parser.add_argument("--threads",type=int,default=2)
    parser.add_argument("--max-new-tokens",type=int,default=128)
    parser.add_argument("--max-time-seconds",type=float,default=60.0)
    args=parser.parse_args()
    if not 1<=args.threads<=8: parser.error("--threads must be between 1 and 8")
    if not 1<=args.max_new_tokens<=256: parser.error("--max-new-tokens must be between 1 and 256")
    if not 1<=args.max_time_seconds<=180: parser.error("--max-time-seconds must be between 1 and 180")
    if len(BENCHMARK_CASES)!=100: raise RuntimeError("benchmark must contain exactly 100 prompts")
    torch.set_num_threads(args.threads)
    model,tokenizer,loading=Dhir2BNeuroCore.import_pretrained(
        model_id=DEFAULT_MODEL_ID,revision=MODEL_REVISION,dtype=torch.bfloat16)
    if any(loading.get(k) for k in ("missing_keys","unexpected_keys","mismatched_keys","error_msgs")):
        raise RuntimeError("pinned Dhīr checkpoint did not load cleanly")
    model.eval()
    report=run_three_way(model,tokenizer,args.adapter,args.adapter_report,
                         max_new_tokens=args.max_new_tokens,max_time_seconds=args.max_time_seconds)
    report["checkpoint_loading_clean"]=True
    report["reviewed_source_sha256"]=loading.get("reviewed_source_sha256",{})
    report["model_facts"]=model.facts
    args.output_dir.mkdir(parents=True,exist_ok=True)
    (args.output_dir/"three_way_adapter_100.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    (args.output_dir/"human_review_three_way_100.json").write_text(json.dumps(build_three_way_review(report),ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"status":report["status"],"cases":report["cases"],"generations":report["generations"],
                      "language_counts":report["language_counts"],"adapter_sha256":report["adapter"]["sha256"],
                      "adapter_loaded_for_inference_only":True,"human_review_required":True},ensure_ascii=False,indent=2))

if __name__=="__main__":
    main()
