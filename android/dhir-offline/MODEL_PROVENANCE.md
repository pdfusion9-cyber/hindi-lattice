# Dhīr model provenance

- Original model: https://huggingface.co/zenteiq-ai/Dhir-2B
- Official GGUF repository: https://huggingface.co/zenteiq-ai/Dhir-2B-GGUF
- Included file: Dhir-2B-Q4_K_M.gguf
- Model SHA-256: c3c36fe99e06fc768eac5a441359785188d6be621f5beb7b5b12a0b55a57dfeb
- Model licence: Apache-2.0 (retain upstream LICENSE and NOTICE attribution)
- Native runtime: https://github.com/zenteiq-research/llama.cpp
- Runtime commit: e4503163bdb5636369779bfebfee742deb2a3a61

The APK bundles the official 4-bit quantized Dhīr-2B dense checkpoint. It retains the complete 2.03B-parameter, 28-layer architecture, but Q4_K_M is not bit-identical to the original BF16 checkpoint.
