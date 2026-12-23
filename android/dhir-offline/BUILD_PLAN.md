# Dhīr-2B Android offline APK build plan

## CI pipeline
1. Checkout this app target and the pinned Zenteiq llama.cpp runtime source.
2. Build arm64-v8a native Android library with NDK/CMake; disable networking features.
3. Download the official Q4_K_M GGUF from zenteiq-ai/Dhir-2B-GGUF, pin the resolved HF commit and checksum in build output.
4. Validate GGUF metadata: architecture=dhir, 28 layers, hidden=2048, 16 attention heads, 8 KV heads, vocab=131072, context=16384, parameter count≈2.03B, tied embeddings.
5. Include model in APK assets; first launch copies to app-private files, verifies byte length/SHA, then initializes native inference.
6. Run CPU native model load and fixed-prompt generation smoke test on Linux/Android emulator or hardware.
7. Build arm64 debug APK and upload as GitHub Actions artifact.
8. Never upload full HF BF16 shards to repository history. Keep large model only in workflow temporary storage and artifact/package.

## Device gate
Require at least 6 GB RAM as a conservative test target; 4 GB devices may fail or be killed by Android. Initial default context 4096; default output 512. Warn users that actual RAM use varies with KV cache, runtime version and OS background memory.

## Release gate
- Native compilation succeeds
- GGUF metadata and checksum validated
- Model loads without missing/unexpected tensors
- Dhīr tokenizer and end-of-turn behavior checked
- Offline generation succeeds with airplane mode enabled
- UI streaming/cancel/history works
- APK installs and opens on target Android 15 arm64 device
- No app/network permission or API call for inference
- APK size/storage warning and model license attribution present
