#!/usr/bin/env python3
"""Apply the audited low-memory Android settings to the pinned Dhīr llama.cpp source."""

from pathlib import Path
import sys

if len(sys.argv) != 2:
    raise SystemExit("usage: prepare_runtime.py <runtime-root>")

source = Path(sys.argv[1]) / "examples/llama.android/lib/src/main/cpp/ai_chat.cpp"
if not source.is_file():
    raise SystemExit(f"Android JNI source missing: {source}")

text = source.read_text(encoding="utf-8")

def replace_once(old: str, new: str, label: str) -> None:
    global text
    count = text.count(old)
    if count != 1:
        raise SystemExit(f"Expected exactly one {label} anchor, found {count}")
    text = text.replace(old, new, 1)

replace_once(
    "constexpr int   DEFAULT_CONTEXT_SIZE    = 8192;",
    "constexpr int   DEFAULT_CONTEXT_SIZE    = 4096;",
    "default context size",
)
replace_once(
    "constexpr int   BATCH_SIZE              = 512;",
    "constexpr int   BATCH_SIZE              = 128;",
    "decode batch size",
)
replace_once(
    "llama_model_params model_params = llama_model_default_params();",
    "llama_model_params model_params = llama_model_default_params();\n"
    "    // File-backed weights: demand-page each layer; do not pin the whole model in RAM.\n"
    "    model_params.use_mmap = true;\n"
    "    model_params.use_mlock = false;",
    "model mmap settings",
)
replace_once(
    "ctx_params.n_ubatch = BATCH_SIZE;",
    "ctx_params.n_ubatch = BATCH_SIZE;\n"
    "    // Q8 KV cache halves cache storage versus F16 while preserving all 28 model layers.\n"
    "    ctx_params.type_k = GGML_TYPE_Q8_0;\n"
    "    ctx_params.type_v = GGML_TYPE_Q8_0;",
    "quantized KV cache settings",
)

source.write_text(text, encoding="utf-8")
print("DHIR_ANDROID_RUNTIME_PATCH_OK")
print("context=4096 batch=128 kv=Q8_0 mmap=on mlock=off")
