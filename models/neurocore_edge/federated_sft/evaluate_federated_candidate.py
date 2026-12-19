"""Compare a federated LoRA candidate with the unchanged Dhīr base on the shared holdout."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file

from cpu_lora_pilot import (
    LoRALinear,
    attach_lora,
    evaluate_cached,
    load_jsonl,
    prepare_cached_examples,
)
from dhir2b_neurocore import (
    DEFAULT_MODEL_ID,
    Dhir2BNeuroCore,
    find_decoder_layers,
)

MODEL_REVISION = "7cbe444cd1e45e25197cfa0f683b2cb575858169"


def sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--validation-jsonl", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--aggregation-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if not 1 <= args.threads <= 8:
        raise ValueError("threads must be between 1 and 8")

    aggregation = json.loads(args.aggregation_report.read_text(encoding="utf-8"))
    if aggregation.get("status") != "FEDERATED_LORA_CANDIDATE_AGGREGATED":
        raise ValueError("aggregation report is not a completed candidate")
    if aggregation.get("production_merge_approved") is not False:
        raise PermissionError("production merge must remain disabled")
    if aggregation.get("base_model_id") != DEFAULT_MODEL_ID:
        raise ValueError("candidate belongs to an unexpected base model")
    if aggregation.get("base_model_revision") != MODEL_REVISION:
        raise ValueError("candidate belongs to an unexpected base revision")
    if sha_file(args.adapter) != aggregation.get("adapter_sha256"):
        raise ValueError("candidate adapter SHA-256 mismatch")

    validation_rows = load_jsonl(args.validation_jsonl)
    if len(validation_rows) < 20:
        raise ValueError("shared validation holdout is too small for this round")
    torch.set_num_threads(args.threads)
    model, tokenizer, loading = Dhir2BNeuroCore.import_pretrained(
        model_id=DEFAULT_MODEL_ID,
        revision=MODEL_REVISION,
        dtype=torch.bfloat16,
    )
    if any(loading.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise RuntimeError("base checkpoint load audit failed")
    backbone = model.backbone
    backbone.config.use_cache = False
    decoder_layers = find_decoder_layers(backbone)
    prefix_layers = len(decoder_layers) - 2
    if prefix_layers < 1:
        raise RuntimeError("unexpected decoder depth")

    # The frozen prefix is identical for baseline and candidate; cache it once.
    validation_cache = prepare_cached_examples(
        backbone, tokenizer, validation_rows, prefix_layers=prefix_layers
    )
    baseline_loss = evaluate_cached(
        backbone, validation_cache, prefix_layers=prefix_layers
    )

    attach_lora(backbone, rank=2, last_layers=2)
    candidate_state = load_file(str(args.adapter), device="cpu")
    model_state_keys = set(backbone.state_dict())
    expected_lora_keys = {
        key for key in model_state_keys
        if key.endswith(".lora_A") or key.endswith(".lora_B")
    }
    if set(candidate_state) != expected_lora_keys:
        missing = sorted(expected_lora_keys - set(candidate_state))
        extra = sorted(set(candidate_state) - expected_lora_keys)
        raise ValueError(f"candidate LoRA key mismatch; missing={missing}, extra={extra}")
    for key, tensor in candidate_state.items():
        target = backbone.state_dict()[key]
        if tensor.shape != target.shape or tensor.dtype != target.dtype:
            raise ValueError(f"candidate tensor shape/dtype mismatch: {key}")
        if not torch.isfinite(tensor).all().item():
            raise ValueError(f"non-finite candidate tensor: {key}")
    incompat = backbone.load_state_dict(candidate_state, strict=False)
    if incompat.unexpected_keys:
        raise ValueError(f"unexpected candidate adapter keys: {incompat.unexpected_keys}")
    missing_lora = [key for key in incompat.missing_keys if key.endswith(".lora_A") or key.endswith(".lora_B")]
    if missing_lora:
        raise ValueError(f"not all adapter tensors loaded: {missing_lora}")

    candidate_loss = evaluate_cached(
        backbone, validation_cache, prefix_layers=prefix_layers
    )
    accepted = math.isfinite(candidate_loss) and candidate_loss <= baseline_loss
    report: dict[str, Any] = {
        "status": "FEDERATED_CANDIDATE_ACCEPTED_FOR_FURTHER_REVIEW" if accepted else "FEDERATED_CANDIDATE_REJECTED_ON_HOLDOUT",
        "round_id": aggregation["round_id"],
        "base_model_id": DEFAULT_MODEL_ID,
        "base_model_revision": MODEL_REVISION,
        "validation_rows": len(validation_rows),
        "baseline_validation_loss": round(baseline_loss, 6),
        "federated_candidate_validation_loss": round(candidate_loss, 6),
        "validation_loss_delta": round(candidate_loss - baseline_loss, 6),
        "holdout_gate_passed": accepted,
        "all_adapter_tensors_loaded": True,
        "adapter_sha256": sha_file(args.adapter),
        "canonical_base_weights_modified": False,
        "production_merge_approved": False,
        "commercial_release_approved": False,
        "note": "A small holdout loss comparison is only a preliminary gate, not proof of general reasoning improvement or permission for production release.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not accepted:
        raise SystemExit("federated candidate failed the shared validation holdout gate")


if __name__ == "__main__":
    main()
