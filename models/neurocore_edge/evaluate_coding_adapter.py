"""Compare pinned Dhīr-2B base and adapter generations on held-out coding tasks."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file

from cpu_lora_pilot import MODEL_REVISION, attach_lora, load_jsonl
from dhir2b_neurocore import DEFAULT_MODEL_ID, Dhir2BNeuroCore


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def encode_prompt(tokenizer: Any, prompt: str, language: str) -> dict[str, torch.Tensor]:
    packed = tokenizer.encode_chat_with_metadata(
        prompt,
        language_tag=language,
        role="user",
        task="chat",
        system_prompt=(
            "You are a careful senior software engineer. Solve the request directly. "
            "Prefer correct, secure, testable Python. State important assumptions. "
            "Return complete runnable code and focused tests. Do not stop mid-code."
        ),
        return_tensors="pt",
    )
    encoding = packed["encoding"]
    return {
        "input_ids": encoding["input_ids"],
        "attention_mask": encoding.get("attention_mask", torch.ones_like(encoding["input_ids"])),
    }


@torch.inference_mode()
def generate_one(backbone: torch.nn.Module, tokenizer: Any, row: dict[str, Any],
                 *, max_new_tokens: int) -> dict[str, Any]:
    batch = encode_prompt(tokenizer, row["prompt"], row["language"])
    eos_token_id = getattr(tokenizer, "eos_token_id", None)
    pad_token_id = getattr(tokenizer, "pad_token_id", None)
    if pad_token_id is None:
        pad_token_id = eos_token_id[0] if isinstance(eos_token_id, (list, tuple)) else eos_token_id
    started = time.perf_counter()
    output = backbone.generate(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        max_new_tokens=max_new_tokens,
        do_sample=False,
        use_cache=True,
        pad_token_id=pad_token_id,
    )
    elapsed = time.perf_counter() - started
    prompt_tokens = int(batch["input_ids"].shape[-1])
    new_ids = output[0, prompt_tokens:]
    generated_tokens = int(new_ids.numel())
    text = tokenizer.decode(new_ids, skip_special_tokens=True)
    eos_ids = set(eos_token_id if isinstance(eos_token_id, (list, tuple)) else ([eos_token_id] if eos_token_id is not None else []))
    eos_reached = bool(generated_tokens and int(new_ids[-1]) in eos_ids)
    code_blocks = re.findall(r"\x60{3}(?:python|py)\s*(.*?)\x60{3}", text, flags=re.I | re.S)
    open_code_fence = len(re.findall(r"\x60{3}(?:python|py)\b", text, flags=re.I)) > len(code_blocks)
    compile_results = []
    for index, source in enumerate(code_blocks):
        try:
            compile(source, f"{row['id']}_block_{index + 1}.py", "exec")
            compile_results.append({"block": index + 1, "syntax": "PASS"})
        except SyntaxError as exc:
            compile_results.append({
                "block": index + 1,
                "syntax": "FAIL",
                "error": f"{exc.__class__.__name__}: {exc}",
            })
    return {
        "sample_id": row["id"],
        "scenario_id": row.get("scenario_id"),
        "language": row["language"],
        "task": row["task"],
        "prompt_tokens": prompt_tokens,
        "generated_tokens": generated_tokens,
        "generation_seconds": round(elapsed, 3),
        "tokens_per_second": round(generated_tokens / max(elapsed, 1e-9), 4),
        "eos_reached": eos_reached,
        "hit_token_cap": generated_tokens >= max_new_tokens,
        "output_may_be_truncated": generated_tokens >= max_new_tokens or open_code_fence,
        "open_code_fence": open_code_fence,
        "code_blocks": len(code_blocks),
        "code_syntax": compile_results,
        "output": text,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    args = parser.parse_args()

    if not 1 <= args.threads <= 8:
        raise ValueError("threads must be between 1 and 8")
    if not 16 <= args.max_new_tokens <= 256:
        raise ValueError("max_new_tokens must be in [16, 256]")
    if not args.adapter.is_file():
        raise FileNotFoundError(args.adapter)

    rows = load_jsonl(args.validation)
    if len(rows) != 2 or {row["language"] for row in rows} != {"hi", "en"}:
        raise ValueError("held-out evaluation must contain exactly one Hindi and one English row")

    torch.set_num_threads(args.threads)
    started = time.perf_counter()
    model, tokenizer, loading = Dhir2BNeuroCore.import_pretrained(
        model_id=DEFAULT_MODEL_ID,
        revision=MODEL_REVISION,
        dtype=torch.bfloat16,
    )
    if any(loading.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise RuntimeError("pinned Dhīr model loading audit failed")

    backbone = model.backbone
    targets = attach_lora(backbone, rank=2, last_layers=2)
    named = dict(backbone.named_parameters())
    trainable_names = {name for name, parameter in named.items() if parameter.requires_grad}
    adapter_state = load_file(str(args.adapter), device="cpu")
    if set(adapter_state) != trainable_names:
        raise RuntimeError(
            "adapter key mismatch: "
            f"missing={sorted(trainable_names - set(adapter_state))}; "
            f"extra={sorted(set(adapter_state) - trainable_names)}"
        )
    for name, tensor in adapter_state.items():
        if tensor.shape != named[name].shape:
            raise RuntimeError(f"adapter tensor shape mismatch: {name}")
    adapter_sha = sha256_file(args.adapter)

    # Zero-initialized LoRA-B reproduces the frozen base before trained tensors are copied.
    backbone.eval()
    base_outputs = [generate_one(backbone, tokenizer, row, max_new_tokens=args.max_new_tokens) for row in rows]

    with torch.no_grad():
        for name, tensor in adapter_state.items():
            named[name].copy_(tensor.to(dtype=named[name].dtype))
    if any(parameter.requires_grad for name, parameter in backbone.named_parameters()
           if not (name.endswith(".lora_A") or name.endswith(".lora_B"))):
        raise RuntimeError("a base-model parameter unexpectedly became trainable")
    backbone.eval()
    adapted_outputs = [generate_one(backbone, tokenizer, row, max_new_tokens=args.max_new_tokens) for row in rows]

    examples = []
    for row, base, adapted in zip(rows, base_outputs, adapted_outputs):
        examples.append({
            "sample_id": row["id"],
            "scenario_id": row.get("scenario_id"),
            "language": row["language"],
            "task": row["task"],
            "base": base,
            "adapted": adapted,
            "output_changed": base["output"] != adapted["output"],
            "reference_solution_available_for_human_review": bool(row.get("response")),
            "reference_solution": row.get("response", ""),
        })

    report = {
        "status": "COMPLETED_HELD_OUT_BASE_VS_ADAPTER_GENERATION_EVAL",
        "base_model_id": DEFAULT_MODEL_ID,
        "base_model_revision": MODEL_REVISION,
        "architecture_version": "0.5.0-dhir-native-noexperts",
        "device": "cpu",
        "threads": args.threads,
        "max_new_tokens": args.max_new_tokens,
        "adapter_sha256": adapter_sha,
        "adapter_parameter_tensors": len(adapter_state),
        "adapter_trainable_parameters": sum(t.numel() for t in adapter_state.values()),
        "lora_targets": targets,
        "evaluation_rows": len(rows),
        "languages": {"hi": 1, "en": 1},
        "optimizer_steps_in_evaluation": 0,
        "base_weights_trainable": False,
        "base_weights_merged_or_overwritten": False,
        "canonical_checkpoint_modified": False,
        "validation_examples_used_for_optimizer_updates": False,
        "outputs_changed": sum(item["output_changed"] for item in examples),
        "complete_outputs_without_token_cap": sum(
            not item[side]["output_may_be_truncated"]
            for item in examples for side in ("base", "adapted")
        ),
        "complete_code_blocks": sum(
            len([block for block in item[side]["code_syntax"] if block["syntax"] == "PASS"])
            for item in examples for side in ("base", "adapted")
        ),
        "human_semantic_review_required": True,
        "automatic_claim_of_code_correctness": False,
        "scale_training_approved": False,
        "production_merge_approved": False,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "examples": examples,
        "interpretation": (
            "This is a two-task generation comparison only. Syntax compilation does not "
            "establish semantic correctness, security, test quality, or general coding "
            "ability. Any output hitting the generation cap or leaving a code fence open "
            "is marked potentially truncated. Human review and a broader held-out "
            "executable benchmark are required before scale training or merging."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "adapter_sha256": adapter_sha,
        "evaluation_rows": len(rows),
        "outputs_changed": report["outputs_changed"],
        "complete_outputs_without_token_cap": report["complete_outputs_without_token_cap"],
        "complete_code_blocks": report["complete_code_blocks"],
        "elapsed_seconds": report["elapsed_seconds"],
        "report": str(args.output),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
