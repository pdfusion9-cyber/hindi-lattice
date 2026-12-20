#!/usr/bin/env python3
"""Load the pinned Dhīr-5B teacher weights on CPU and execute one real forward pass.

The remote custom model code is executed only after its exact pinned SHA-256 has
been verified against the metadata-only preflight artifact.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import resource
import time
from pathlib import Path

MODEL_ID = "zenteiq-ai/Dhir-5B-A1.7B"
REVISION = "b2e70cd2c335dd9758983992fcc734574dba866e"
EXPECTED_BYTES = 10_188_942_336
EXPECTED_SHARDS = 4
EXPECTED_TENSORS = 1263

EXPECTED_FILE_SHA256 = {
    "config.json": "854392498733bb07870cfccb3c61aa0836e31045440f4273fdb7bfb793f60ced",
    "tokenizer.json": "77d9ae5333ade7988da11a2378dba673f5c225b1d3b297c7109abe42851bf8d9",
    "tokenizer_config.json": "adcb7ee382843d2f0e2736f58aab19a46a43712d317f8738a1befd298d88a6a3",
    "model.safetensors.index.json": "d6d239b6f8c11c9c4acfc5827d327e6e74df76b13bd19e7ea430e8887f0caa6a",
    "configuration_dhir_moe.py": "2bd84e2480d4c37e9aafd7ff048608c135414e5e87e57591cbf8f47099371115",
    "modeling_dhir_moe.py": "ee7643fa3fcf7dcebe7e96e4b1268ccc2276430a0391d58e2e856f3a767a9eee",
}
EXPECTED_CONFIG = {
    "model_type": "dhir_moe",
    "vocab_size": 131072,
    "hidden_size": 2560,
    "num_hidden_layers": 28,
    "num_attention_heads": 20,
    "num_key_value_heads": 5,
    "head_dim": 128,
    "num_experts": 12,
    "num_experts_per_tok": 2,
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_snapshot(model_dir: Path) -> dict:
    model_dir = Path(model_dir)
    if not model_dir.is_dir():
        raise FileNotFoundError(f"model snapshot directory is missing: {model_dir}")

    verified_files = {}
    for name, expected in EXPECTED_FILE_SHA256.items():
        path = model_dir / name
        if not path.is_file():
            raise FileNotFoundError(f"pinned teacher file is missing: {name}")
        observed = sha256_file(path)
        if observed != expected:
            raise ValueError(f"pinned teacher file SHA-256 mismatch: {name}")
        verified_files[name] = observed

    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    for key, expected in EXPECTED_CONFIG.items():
        if config.get(key) != expected:
            raise ValueError(f"teacher architecture mismatch for {key}: {config.get(key)!r}")

    index = json.loads((model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict) or len(weight_map) != EXPECTED_TENSORS:
        raise ValueError("teacher Safetensors tensor-index count mismatch")
    shard_names = sorted(set(weight_map.values()))
    if len(shard_names) != EXPECTED_SHARDS:
        raise ValueError("teacher Safetensors shard count mismatch")
    actual_shards = {}
    total_file_bytes = 0
    for name in shard_names:
        if Path(name).name != name:
            raise ValueError("unsafe shard path in model index")
        path = model_dir / name
        if not path.is_file() or path.stat().st_size <= 0:
            raise FileNotFoundError(f"teacher weight shard missing or empty: {name}")
        size = path.stat().st_size
        total_file_bytes += size
        actual_shards[name] = {"bytes": size, "sha256": sha256_file(path)}
    indexed_tensor_bytes = int(index.get("metadata", {}).get("total_size", 0))
    if indexed_tensor_bytes != EXPECTED_BYTES or total_file_bytes < indexed_tensor_bytes:
        raise ValueError("teacher weight payload size does not match the pinned index")
    license_text = (model_dir / "LICENSE").read_text(encoding="utf-8")
    if "Apache License" not in license_text or "Version 2.0" not in license_text:
        raise PermissionError("teacher's Apache-2.0 license file is absent or unexpected")
    if not (model_dir / "NOTICE").is_file():
        raise PermissionError("teacher NOTICE file is missing")
    return {
        "model_id": MODEL_ID,
        "revision": REVISION,
        "config_sha256": verified_files["config.json"],
        "tokenizer_json_sha256": verified_files["tokenizer.json"],
        "tokenizer_config_sha256": verified_files["tokenizer_config.json"],
        "model_index_sha256": verified_files["model.safetensors.index.json"],
        "custom_code_sha256": {
            "configuration_dhir_moe.py": verified_files["configuration_dhir_moe.py"],
            "modeling_dhir_moe.py": verified_files["modeling_dhir_moe.py"],
        },
        "tensor_key_count": len(weight_map),
        "shard_count": len(shard_names),
        "indexed_tensor_bytes": indexed_tensor_bytes,
        "actual_shard_file_bytes": total_file_bytes,
        "shards": actual_shards,
        "license": "Apache-2.0",
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if not 1 <= args.threads <= 4:
        raise ValueError("threads must be in [1, 4] on the standard runner")

    started = time.monotonic()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(args.threads)
    file_audit = verify_snapshot(args.model_dir)

    # Only now, after exact source-code hash validation, execute the pinned custom model code.
    tokenizer = AutoTokenizer.from_pretrained(
        str(args.model_dir), local_files_only=True, trust_remote_code=True, use_fast=True
    )
    if len(tokenizer) != EXPECTED_CONFIG["vocab_size"]:
        raise ValueError("loaded teacher tokenizer vocabulary size mismatch")

    model = AutoModelForCausalLM.from_pretrained(
        str(args.model_dir),
        local_files_only=True,
        trust_remote_code=True,
        use_safetensors=True,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        attn_implementation="eager",
    )
    model.to("cpu")
    model.eval()
    model.requires_grad_(False)

    encoded = tokenizer(
        "नमस्ते। गणित में 2 + 2 कितना होता है?",
        return_tensors="pt",
        add_special_tokens=True,
    )
    with torch.inference_mode():
        output = model(
            input_ids=encoded["input_ids"],
            attention_mask=encoded.get("attention_mask"),
            use_cache=False,
        )
    logits = output.logits
    if logits.ndim != 3 or logits.shape[0] != 1 or logits.shape[-1] != EXPECTED_CONFIG["vocab_size"]:
        raise RuntimeError(f"unexpected teacher logits shape: {tuple(logits.shape)}")
    if not bool(torch.isfinite(logits).all().item()):
        raise FloatingPointError("teacher forward pass produced non-finite logits")

    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    if parameter_count < 5_000_000_000:
        raise RuntimeError(f"loaded teacher parameter count is unexpectedly low: {parameter_count}")
    next_token_id = int(logits[0, -1].argmax().item())
    next_token = tokenizer.decode([next_token_id], skip_special_tokens=False)
    report = {
        "schema_version": 1,
        "status": "TEACHER_REAL_WEIGHT_LOAD_AND_FORWARD_PASSED",
        "teacher_model_id": MODEL_ID,
        "teacher_revision": REVISION,
        "teacher_parameter_count": parameter_count,
        "teacher_vocab_size": len(tokenizer),
        "teacher_logits_shape": list(logits.shape),
        "teacher_logits_finite": True,
        "teacher_next_token_id": next_token_id,
        "teacher_next_token_preview": next_token,
        "teacher_weights_frozen": all(not p.requires_grad for p in model.parameters()),
        "student_checkpoint_modified": False,
        "student_training_started": False,
        "file_audit": file_audit,
        "max_rss_kib": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        "cpu_threads": args.threads,
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "note": "This is a real CPU teacher forward pass, not student distillation or NeuroCore training.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
