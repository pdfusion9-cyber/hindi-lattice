#!/usr/bin/env python3
"""Import pinned Dhīr-2B, ternary-pack the NeuroCore backbone, and test CPU inference."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import shutil
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from dhir2b_neurocore import Dhir2BNeuroCore
from ternary_w158 import PACK_FORMAT, PackedTernaryLinear, pack_neurocore_backbone, save_ternary_checkpoint, load_ternary_checkpoint

MODEL_ID = "zenteiq-ai/Dhir-2B"
REVISION = "7cbe444cd1e45e25197cfa0f683b2cb575858169"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _tokens(tokenizer, prompt: str):
    lang = "hi" if any("\u0900" <= c <= "\u097f" for c in prompt) else "en"
    encoded = tokenizer.encode_with_metadata(
        prompt, role="user", task="reasoning", language_tag=lang, return_tensors="pt"
    )
    return encoded["encoding"], encoded


def _cosine_and_top1(a: torch.Tensor, b: torch.Tensor):
    af, bf = a.float().reshape(-1), b.float().reshape(-1)
    cosine = float(F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item())
    top1 = float((a.argmax(dim=-1) == b.argmax(dim=-1)).float().mean().item())
    rmse = float(torch.mean((af - bf) ** 2).sqrt().item())
    return cosine, top1, rmse


def _runtime_cache_bytes(model) -> int:
    total, seen = 0, set()
    for module in model.backbone.modules():
        if isinstance(module, PackedTernaryLinear) and module._cached_weight is not None:
            if id(module._cached_weight) not in seen:
                seen.add(id(module._cached_weight))
                total += module._cached_weight.numel() * module._cached_weight.element_size()
    return total


def _run_inference(model, tokenizer, prompts, max_new_tokens):
    reports, logits_for_roundtrip = [], {}
    for name, prompt in prompts:
        inputs, metadata = _tokens(tokenizer, prompt)
        start = time.perf_counter()
        with torch.inference_mode():
            output = model(
                input_ids=inputs["input_ids"], attention_mask=inputs.get("attention_mask"),
                use_cache=False, expert_id=11,
            )
        forward_seconds = max(time.perf_counter() - start, 1e-9)
        logits = output.logits.detach().cpu()
        if not bool(torch.isfinite(logits).all()):
            raise RuntimeError(f"non-finite packed logits for {name}")
        logits_for_roundtrip[name] = logits

        start = time.perf_counter()
        with torch.inference_mode():
            fixed = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, expert_id=11)
        fixed_seconds = max(time.perf_counter() - start, 1e-9)
        prompt_len = int(inputs["input_ids"].shape[-1])
        fixed_new = fixed[0, prompt_len:]

        start = time.perf_counter()
        with torch.inference_mode():
            automatic = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        top2_seconds = max(time.perf_counter() - start, 1e-9)
        top2_new = automatic[0, prompt_len:]
        if fixed_new.numel() < 1 or top2_new.numel() < 1:
            raise RuntimeError(f"generation returned no tokens for {name}")
        reports.append({
            "case": name,
            "prompt_tokens": prompt_len,
            "metadata_token_ids_unchanged": bool(metadata["token_ids_unchanged"]),
            "metadata_suggested_expert_id": metadata["control_metadata"].get("suggested_expert_id"),
            "fixed_expert_id": 11,
            "finite_logits": True,
            "forward_seconds": round(forward_seconds, 4),
            "fixed_expert_generated_tokens": int(fixed_new.numel()),
            "fixed_expert_seconds": round(fixed_seconds, 4),
            "fixed_expert_text": tokenizer.decode(fixed_new, skip_special_tokens=True),
            "top2_generated_tokens": int(top2_new.numel()),
            "top2_seconds": round(top2_seconds, 4),
            "top2_text": tokenizer.decode(top2_new, skip_special_tokens=True),
        })
    return reports, logits_for_roundtrip


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    parser.add_argument("--group-size", type=int, default=256)
    parser.add_argument("--threshold-factor", type=float, default=0.70)
    parser.add_argument("--row-chunk", type=int, default=256)
    parser.add_argument("--max-new-tokens", type=int, default=6)
    parser.add_argument("--cpu-threads", type=int, default=4)
    args = parser.parse_args()

    torch.set_num_threads(args.cpu_threads)
    torch.manual_seed(17)
    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float32
    out = args.output_dir.resolve()
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    started = time.perf_counter()
    model, tokenizer, loading_info = Dhir2BNeuroCore.import_pretrained(
        model_id=MODEL_ID, revision=REVISION, rank=8, dtype=dtype
    )
    loading_problems = {
        key: loading_info.get(key, [])
        for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
        if loading_info.get(key)
    }
    if loading_problems:
        raise RuntimeError("Dhīr source checkpoint did not load exactly: " + json.dumps(loading_problems))
    model.eval()

    prompts = [
        ("hindi_reasoning", "भारत में जल संरक्षण के तीन प्रभावी उपाय समझाइए।"),
        ("english_science", "Explain how photosynthesis converts light energy into chemical energy."),
    ]
    baseline = {}
    for name, prompt in prompts:
        inputs, _ = _tokens(tokenizer, prompt)
        with torch.inference_mode():
            ref = model.forward_base(
                input_ids=inputs["input_ids"], attention_mask=inputs.get("attention_mask"),
                use_cache=False,
            ).logits.detach().cpu()
        if not bool(torch.isfinite(ref).all()):
            raise RuntimeError(f"non-finite BF16 Dhīr reference logits for {name}")
        baseline[name] = ref

    packing_report = pack_neurocore_backbone(
        model, group_size=args.group_size, threshold_factor=args.threshold_factor,
        row_chunk=args.row_chunk,
    )
    if packing_report["unique_matrices"] < 1 or packing_report["matrix_parameters_unique"] < 1:
        raise RuntimeError("no Dhīr backbone matrices were ternary-packed")

    fidelity = []
    for name, prompt in prompts:
        inputs, _ = _tokens(tokenizer, prompt)
        with torch.inference_mode():
            packed = model(
                input_ids=inputs["input_ids"], attention_mask=inputs.get("attention_mask"),
                use_cache=False, expert_id=11,
            ).logits.detach().cpu()
        cosine, top1, rmse = _cosine_and_top1(baseline[name], packed)
        fidelity.append({
            "case": name, "logits_finite": bool(torch.isfinite(packed).all()),
            "cosine_similarity_to_bf16_dhir": cosine,
            "top1_token_agreement_to_bf16_dhir": top1,
            "logits_rmse": rmse,
            "comparison": "BF16 Dhīr forward_base vs ternary NeuroCore fixed expert 11",
        })

    inference_reports, packed_logits = _run_inference(model, tokenizer, prompts, args.max_new_tokens)
    manifest = save_ternary_checkpoint(model, tokenizer, out, packing_report)
    report = {
        "status": "DHIR2B_NEUROCORE_W158_CPU_INFERENCE_PASS",
        "base_model_id": MODEL_ID,
        "base_revision": REVISION,
        "architecture_version": "0.4.0-dhir2b-adapters-ternary",
        "device": "cpu",
        "gpu_used": False,
        "source_weight_loading_clean": True,
        "source_dtype": str(next(model.backbone.parameters()).dtype),
        "tokenizer_vocab_size": len(tokenizer),
        "tokenizer_ids_unchanged": True,
        "num_decoder_layers": len(model.adapter_layers),
        "num_neurocore_experts": model.num_experts,
        "experts_per_token": model.adapter_layers[0].top_k,
        "adapter_rank": model.rank,
        "adapters_trained": False,
        "router_quality_status": "UNTRAINED_NOT_QUALITY_VALIDATED",
        "packing": {k: v for k, v in packing_report.items() if k != "module_specs"},
        "packing_execution_boundary": {
            "checkpoint_storage": "five base-3 trits per uint8 plus FP16 per-row-group scales",
            "linear_runtime": "lazy BF16/FP32 compute cache materialized on first use",
            "native_ternary_integer_gemm": False,
            "note": "packed ternary checkpoint; not a fused native ternary CPU/NPU kernel",
        },
        "logit_fidelity": fidelity,
        "inference": inference_reports,
        "runtime_dense_compute_cache_bytes_after_inference": _runtime_cache_bytes(model),
        "checkpoint_manifest": manifest,
        "checkpoint_files": {
            p.relative_to(out).as_posix(): {"bytes": p.stat().st_size, "sha256": sha256_file(p)}
            for p in sorted(out.rglob("*")) if p.is_file()
        },
        "checkpoint_total_bytes": sum(p.stat().st_size for p in out.rglob("*") if p.is_file()),
        "elapsed_seconds_before_reload": round(time.perf_counter() - started, 3),
    }
    report_path = out / "ternary_inference_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    del model, tokenizer, baseline
    gc.collect()
    loaded, loaded_tokenizer, loaded_manifest = load_ternary_checkpoint(out)
    loaded.eval()
    roundtrip = []
    for name, prompt in prompts:
        inputs, _ = _tokens(loaded_tokenizer, prompt)
        with torch.inference_mode():
            after = loaded(
                input_ids=inputs["input_ids"], attention_mask=inputs.get("attention_mask"),
                use_cache=False, expert_id=11,
            ).logits.detach().cpu()
        exact = torch.equal(packed_logits[name], after)
        roundtrip.append({
            "case": name, "logits_exact_after_reload": exact,
            "logits_finite_after_reload": bool(torch.isfinite(after).all()),
        })
        if not exact:
            raise RuntimeError(f"packed logits changed after save/reload for {name}")
    inputs, _ = _tokens(loaded_tokenizer, prompts[0][1])
    with torch.inference_mode():
        generated = loaded.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
    new_tokens = generated[0, inputs["input_ids"].shape[-1]:]
    if new_tokens.numel() < 1:
        raise RuntimeError("reloaded packed checkpoint failed Top-2 generation")

    report["checkpoint_roundtrip"] = {
        "status": "PASS",
        "logits": roundtrip,
        "top2_generation_tokens": int(new_tokens.numel()),
        "top2_generation_text": loaded_tokenizer.decode(new_tokens, skip_special_tokens=True),
        "manifest_format": loaded_manifest["format"],
    }
    report["runtime_dense_compute_cache_bytes_after_reload_inference"] = _runtime_cache_bytes(loaded)
    report["total_elapsed_seconds"] = round(time.perf_counter() - started, 3)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))

    assert report["tokenizer_vocab_size"] == 131072
    assert report["num_decoder_layers"] == 28 and report["num_neurocore_experts"] == 20
    assert all(x["logits_finite"] for x in fidelity)
    assert all(x["logits_exact_after_reload"] for x in roundtrip)
    assert all(x["fixed_expert_generated_tokens"] > 0 and x["top2_generated_tokens"] > 0
               for x in inference_reports)


if __name__ == "__main__":
    main()
