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


## Memory-aware loading (layer-wise execution)

The native inference target is patched by the reproducible CI script in \`scripts/prepare_runtime.py\`:

- All original 28 Dhīr-2B dense layers are retained.
- GGUF weights are file-backed with \`use_mmap=true\`; \`use_mlock=false\` prevents locking the entire mapped model in RAM.
- Linux/Android page cache demand-loads mapped weight pages as the forward pass reaches tensors in successive layers. This is not explicit one-layer-at-a-time weight decompression; the native graph retains all model tensor references and paging is handled by the OS.
- Default context is 4096 tokens.
- Q8_0 key/value cache reduces context-memory footprint compared with F16.
- Decode batch/ubatch are limited to 128.
- CPU native inference, streaming generation, local history and a stop action.
- APK includes the official Q4_K_M GGUF; first launch copies it to app-private storage and verifies SHA-256.
- CI pins runtime source and checks model digest, APK package id and bundled GGUF.

A successful CI APK build is not the same as an on-device inference validation. Release still requires install/run tests on the target phone, including airplane-mode generation and memory/thermal checks.

## Multilingual behavior

Dhīr uses one original multilingual tokenizer and its native GGUF chat template. The Android input field accepts Unicode text without a Hindi/English-only language selector; prompt and generation are passed unchanged to the model. The original model's documented language set includes Hindi, English, Bengali, Tamil, Telugu, Marathi, Gujarati, Kannada, Malayalam, Punjabi and Odia. The UI must not claim that all language outputs are validated until language-by-language smoke tests are run.

## Disk-backed KV session

Native llama.cpp session state is snapshotted to app-private files after completed turns. The snapshot includes the KV state, exact token ledger, native chat-template message history and a model/runtime/context fingerprint. A state hash detects torn or mismatched snapshots. On startup, the app attempts to restore the snapshot only after loading the matching GGUF; incompatible or corrupt snapshots are rejected and normal chat starts from a clean context.

The live KV cache still occupies RAM while inference runs. Disk snapshots preserve session state between runs; they do not make attention compute operate entirely from disk.
