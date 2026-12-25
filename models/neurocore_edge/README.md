# NeuroCore — direct pretrained runtime (No-Experts)

**Design target:** use an imported, architecture-compatible pretrained transformer directly as NeuroCore's inference backbone. There is no Expert bank, no Top-2 router, and no Expert-training stage.

## Runtime contract

- The Dhīr-compatible pretrained transformer is the model used for inference; this wrapper adds only provenance, validation, tokenizer handling and checkpoint management.
- Imported pretrained weights are frozen for the no-training inference path.
- No adapter modules, Expert modules, routing hooks or Expert checkpoint are created.
- \`forward()\` and \`generate()\` delegate directly to the imported pretrained backbone.
- Inference is available immediately after a complete compatible checkpoint is loaded. This is not a claim that the model has learned capabilities beyond its pretrained weights.
- Direct tensor transfer is permitted only when architecture, tensor names/shapes, tensor semantics, tied weights and vocabulary IDs are verified. Similar hidden sizes alone are not sufficient.
- For different architectures or tokenizers, the safe route is teacher-sequence distillation or a separately validated architecture conversion. That route requires training/calibration and is not a zero-training direct transplant.

## Vocabulary assimilation

- Preserve existing NeuroCore token IDs and embedding rows.
- Match exact token strings and unique Unicode-normalized equivalents.
- Add reviewed lexical tokens only before weight packing.
- Initialize new input/output rows from a validated embedding projection or the existing NeuroCore subword decomposition.
- New token rows are not automatically semantically calibrated. They require distillation/training or an explicit quality validation gate before release.

## Ternary packing contract

- W1.58 storage uses five base-3 trits per byte (1.6 raw bits per weight) plus group scales.
- This is not exactly 1.5 bits per weight.
- The portable runtime currently dequantizes packed matrices into a dense compute cache; it is not a native ternary CPU GEMM.
- Lossy ternary quantization cannot guarantee zero reconstruction error. Exact reconstruction requires residual/full-precision data, which reduces compression.
- A packed checkpoint may be promoted to the default runtime only after held-out quality, logits/generation parity, save/reload, tokenizer and CPU-memory tests pass. Otherwise retain the BF16 source checkpoint as the production fallback.

## Adaptive generation and output-quality diagnostics

- Recommended high-level call: \`model.generate_response(tokenizer, prompt, task="general", language_tag="hi")\`.
- The high-level API selects an output ceiling from 1,024 to 4,096 new tokens using task markers, prompt structure and remaining context headroom.
- It does not force the model to emit the full budget and does not modify pretrained weights.
- The selected budget is bounded by the model's configured context limit and a configurable reserve. If the 1,024-token minimum cannot fit, generation fails closed.
- \`max_time_seconds\` can optionally pass a wall-clock generation limit to the underlying Transformers generate call.
- The result includes token counts, latency, throughput, selected budget and \`quality_guard\` diagnostics.
- Quality diagnostics flag prompt echo, repeated lines, empty output, possible token/time truncation, unclosed code fences and likely trailing fragments. They are heuristics, not a factuality or reasoning verifier.
- Existing low-level \`generate()\` and \`generate_base()\` remain available for compatibility. Existing callers are not silently switched to a different API.
- Adaptive generation is exposed on the BF16 Dhīr-compatible no-Experts wrapper. Packed-W158 use still requires a real packed-checkpoint integration run before it can be described as validated.

## Model intake safety

- Inspect local config/tokenizer/index metadata without executing remote model code.
- Accept safetensors shards; do not load untrusted pickle-based \`.bin\` weights.
- Hash and pin model source, config, tokenizer and weight shards.
- Fail closed on unknown architecture, unsupported tensor layouts, missing/mismatched keys, vocabulary mismatch or unreviewed remote code.

## Universal Canonical Atom Sharing (UCAS)

- \`canonical_atom_sharing.py\` implements bit-exact storage: fixed-size byte atoms are deduplicated across tensors and stored once in a shared dictionary; occurrences store compact dictionary indices.
- The codec preserves raw bytes and verifies per-tensor/archive SHA-256 digests. It does not numerically reinterpret floats or silently quantize.
- Actual archive/source sizes and measured ratio are reported. No 10,000x or zero-loss quantization guarantee is made; exact sharing helps only when repeated blocks exist.
- Current implementation is bounded to a manageable shard/tensor group. Whole-model Kimi processing requires shard-by-shard/global-index merge and full integration tests before production-scale claims.
- UCAS is a storage layer, not Kimi inference/distillation. Kimi tensors still require verified Teacher forward passes and sequence/logit distillation.
- Approximate prototype sharing, residual coding, low-rank factors and learned quantization are future stages with explicit quality gates. Keep the BF16/source checkpoint as rollback.

## Current evidence boundary

A passing unit test proves only the tested helper or wrapper behavior. It does not prove full-model direct transfer, successful ternary checkpoint save/reload, zero-loss compression, or general language accuracy. The Dhīr vendor-source hash mismatch remains a release blocker until exact source provenance is verified.

**Active implementation branch:** \`feat/neurocore-noexperts-direct-pretrained-20261206\`. Its runtime wrapper and checkpoint format are being validated independently from the earlier Expert-based branch.
