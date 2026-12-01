# NeuroCore ternary backbone plan — 2026-12-01

## Project direction

Use the already imported, pinned Dhīr-2B pretrained weights as the only language-model source and convert them into a NeuroCore-owned ternary execution/checkpoint format. Do not add another pretrained open-source model as NeuroCore's backbone. Research code and quantization algorithms may be evaluated as conversion methods only; they are not model-weight sources.

The objective is to avoid full-scale pretraining and avoid making the old 20-expert adapter programme the main path. First attempt post-training ternarization of the existing Dhīr weights. Do not claim that this is zero-work or guaranteed lossless.

## Pinned source that must remain recoverable

- Model: zenteiq-ai/Dhir-2B
- Immutable revision: 7cbe444cd1e45e25197cfa0f683b2cb575858169
- Source topology: dense 28-layer decoder
- Hidden width: 2048
- Vocabulary: 131072
- Preserve the original imported checkpoint and source tokenizer unchanged as the recovery/reference source.

## Architecture ownership: an important distinction

Ternary quantization is a weight representation and execution technique, not by itself a new neural-network architecture.

The first target should be a **Dhīr-weight-compatible NeuroCore Ternary Backbone**:
- NeuroCore owns the conversion pipeline, checkpoint format/manifest, ternary operators, CPU kernels, inference runtime, validation, and memory/planning/tool layers.
- The initial computational graph must remain compatible with the Dhīr tensor topology so pretrained weights can be mapped without inventing new dimensions or losing tensor provenance.
- A custom NeuroCoreTernaryLinear/operator path may replace eligible dense linear operations while keeping the required scales and non-ternarized state explicitly represented.
- The exact treatment of embeddings, output projection, normalization, biases, and each linear submodule must be measured and documented; do not assume every tensor should be ternarized.
- If the eventual NeuroCore block graph changes tensor shapes, layer count, attention layout, normalization, or nonlinear operations, a direct one-to-one weight copy is not guaranteed. Such a distinct architecture requires a formal mapping/transformation and likely teacher-guided distillation or recovery adaptation.

This allows NeuroCore to own its implementation and runtime immediately without falsely claiming that the Dhīr computation graph has already become an entirely new architecture.

## Ternary conversion approach

Candidate target:
- Ternary weight values: {-1, 0, +1} with an explicit scale at a documented granularity.
- Consider activation quantization separately (for example, an INT8 path); it is not implied by ternary weights.
- Preserve higher-precision master weights in the source checkpoint.
- Produce a separate packed ternary artifact and a reversible conversion manifest with source tensor name/shape/dtype/hash, target tensor name/shape/packing, scale metadata, and conversion settings.
- Verify unpack/dequantize shape, finiteness, and deterministic round-trip.

Evaluate post-training ternary methods, including CAT-Q (ICML 2026) as a research candidate. CAT-Q reports post-training ternarization using a small calibration set, learnable modulation and softened ternarization. That is promising evidence that full pretraining or hundreds of billions of additional training tokens may not be required for the conversion step. It is not evidence that Dhīr-2B will convert losslessly, that CPU-only calibration is practical, or that no parameter optimization/calibration is required. Benchmark the actual pinned Dhīr checkpoint before selecting a method.

## No-full-training initial path

1. Freeze and hash the original Dhīr checkpoint and tokenizer.
2. Inventory every eligible weight tensor and prove the mapping to the NeuroCore target operators.
3. Implement conversion on a small layer/module slice first; run exact tensor and operator tests.
4. Run calibration-only ternarization experiments. No Expert adapter training and no full-model pretraining in this phase.
5. Compare BF16 reference and ternary outputs on fixed Hindi/English/math/reasoning prompts and the separate final-test set. Record next-token loss/perplexity, answer quality, token parity where expected, memory, latency, CPU use, and stability.
6. Expand to the full 28-layer checkpoint only if the module-level tests and quality thresholds pass.
7. Keep BF16 source and ternary candidate side by side; never overwrite the verified source.

If post-training conversion quality is acceptable, no full model retraining is needed for inference deployment. If quality is not acceptable, first adjust quantization/calibration granularity and method. Only then consider a small recovery/distillation stage; it must be separately approved and measured. Do not silently start optimizer training.

## NeuroCore self-improvement is separate

The inference system can improve through inspectable memory, retrieval from user-approved sources, tools with permission/audit boundaries, planning, and verification without changing model weights. That is system-level improvement, not weight learning.

Weight improvement later may use a larger teacher to generate candidate training targets. Those targets require validation, deduplication, rights/privacy checks, human review, a new explicit training approval, and evaluation against a final-test set untouched by checkpoint selection.

## Required gates before declaring success

- Exact Dhīr source revision and tokenizer identity preserved.
- 100% mapping coverage for tensors required by the selected target graph, with any intentionally unconverted tensor listed.
- No missing/extra/shape-mismatched tensors or non-finite scales.
- Packed ternary artifact can load on the CPU runtime and reproduce the specified dequantized tensors.
- Quality comparison on held-out validation plus one-time final test; do not use final-test results to tune conversion.
- Measured memory peak and latency on the actual target CPU/device; no inference-performance claims based only on theoretical bit count.
- Stable fallback to the untouched BF16 source checkpoint.

## Scope and current status

This document records the intended direction only. It does not implement ternary operators, convert Dhīr weights, remove legacy expert code, change the canonical architecture config, prove CPU deployment, or authorize training. The previous NeuroCore config still describes the 20-expert/65,536-vocabulary architecture and must be explicitly reconciled before any full model implementation is declared complete.
