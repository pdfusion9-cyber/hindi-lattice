# NeuroCore single-backbone direction — 2026-12-01

## Decision

NeuroCore's primary model runtime uses the complete, pinned Dhīr-2B dense pretrained checkpoint as its single language-model backbone. The project will not pursue the previous 20-expert adapter/router training programme as its primary capability path.

The exact Dhīr source remains:
- Model: `zenteiq-ai/Dhir-2B`
- Revision: `7cbe444cd1e45e25197cfa0f683b2cb575858169`
- Architecture: dense 28-layer decoder, hidden size 2048, vocabulary 131072
- Checkpoint lineage/import and tokenizer checks must remain pinned and reproducible.

## Runtime direction

- Normal inference must call the pure Dhīr backbone and must not invoke an Expert ID, Top-2 router, or adapter bank.
- Legacy expert modes may remain temporarily for reproducibility and comparison, but they are experimental/legacy and are not the default NeuroCore path.
- Keep the existing Dhīr tokenizer and chat template aligned with the base model. Do not replace the vocabulary with the previous 65,536-token lattice tokenizer.
- The current inference runner default has been changed to `base_dhir`; its response reports `core_profile=dhir_dense_full_base` and `neural_experts_used=false` for that path.

## NeuroCore capability layer

The model backbone is not itself the complete agent. Build the surrounding NeuroCore system as separate, testable components:
1. Conversation/session state and explicit, inspectable memory.
2. Retrieval over user-approved documents and project knowledge, with source citations.
3. Tool execution behind permission, input-validation, and audit boundaries.
4. Planning as explicit task decomposition and progress state, not an assumed hidden model mode.
5. Verification: run tests/calculations, compare claims against retrieved sources, and request human review for high-impact decisions.
6. Evaluation: fixed train/validation/final-test separation, regression benchmarks, and saved provenance.

These components can improve task performance without changing the pretrained model weights. Memory and retrieval are not model training and must not be described as such.

## Self-improvement and distillation

- Start with inference-only operation and a repeatable benchmark.
- Collect only user-authorized feedback and reviewed examples; keep raw feedback out of training until privacy, rights, quality, and exact dataset approval checks pass.
- Distillation from a larger teacher is a later, separate project: teacher-generated candidates must be checked, deduplicated, filtered, and human-reviewed where appropriate. Student updates must be evaluated against an untouched test set and must not silently overwrite the current stable checkpoint.
- Do not automatically train on model-generated answers or its own unverified outputs. This can amplify errors and degrade capability.
- Any future fine-tuning/distillation requires a new explicit approval and a reproducible checkpoint/rollback path.

## Hardware and deployment

Dhīr-2B's published 16-bit weight file is about 4.06 GB. That is a weight-file size, not the full runtime memory requirement: inference also needs runtime buffers, activations, tokenizer, and context cache. CPU inference may be possible but throughput depends on device and quantization. Do not claim phone/CPU readiness from import or unit tests alone.

Before mobile/Termux deployment, validate a supported quantized runtime, tokenizer/chat-template parity, prompt/generation correctness, memory peak, latency, thermal behaviour, and long-context stability. Preserve the original pinned checkpoint as the recoverable source.

## Scope of this change

This decision records the architecture direction and changes the inference runner's default to pure Dhīr generation. It does **not** yet remove all legacy expert classes/files, convert the checkpoint to a mobile quantized format, start a new training run, or prove self-improvement/distillation. Those require separate implementation and CI evidence.
