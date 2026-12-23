# Dhīr-2B Offline Chat for Android

A separate Android app target for the original, dense Dhīr-2B model. It is not NeuroCore and does not load NeuroCore experts, adapters, routers, or checkpoints.

## Intended release
- Android arm64-v8a (64-bit ARM) APK
- Native local inference using the Dhīr-capable Zenteiq llama.cpp fork
- Official Dhīr-2B GGUF Q4_K_M (full 2.03B parameter dense architecture, 4-bit quantized weights)
- Beautiful Hindi/English chat UI, token streaming, local chat history, model status/settings
- Offline after install; no API key, server, or cloud inference
- Model copied from APK assets into app-private storage on first launch
- 4K default context, user-adjustable generation limit; memory guard for loading

## Provenance
Original HF model: zenteiq-ai/Dhir-2B
Reviewed revision: 7cbe444cd1e45e25197cfa0f683b2cb575858169
Official quantized model repo: zenteiq-ai/Dhir-2B-GGUF
Runtime fork: zenteiq-research/llama.cpp branch dhir-support
Runtime architecture support landed in commit f0c1664751b6a065c0a57de1d7c215f746851eff.

## Important
The full architecture/parameter count is retained but Q4_K_M is lossy quantization, not bit-exact BF16. APK should only be released after native build, model-load smoke test, offline generation, memory and device install checks pass. Do not call it verified full capacity until these tests pass.
