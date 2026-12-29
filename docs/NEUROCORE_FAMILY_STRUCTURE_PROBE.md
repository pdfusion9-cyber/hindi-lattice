# NeuroCore Kimi Family Structure Probe

This is a second-stage bounded diagnostic over the 20 verified family sample archives from run [#52480991765](https://github.com/pdfusion9-cyber/hindi-lattice/actions/runs/52480991765).

## Methods
- Validate all 20 worker archives, plan hash, task coverage, every decoded-sample SHA-256, and source/decoded byte totals.
- Test 32-value block quantization at 2, 4, 8 and 12 bits, with one FP16 scale per 32-value block.
- Quantization sweep uses up to 64 deterministic sample tasks per family.
- For eligible MXFP4 matrices, compute truncated SVD at rank 1/2/3 for up to 64 deterministic four-row matrices.

## Local probe observations
The local bounded probe on the same verified sample payloads found:
- 12-bit block quantization reduced relative RMSE below 0.002 in the tested families, but sample source-to-archive ratios were only about 1.29x–2.19x for native families. Routed experts were already MXFP4 and the 12-bit stream was larger than their source samples.
- 8-bit results were typically about 2x–3x but mostly above the 0.002 relative-RMSE threshold.
- In the 64 selected routed-expert matrices, rank-1 truncated SVD had relative RMSE about 0.854; mean adjacent-row cosine was about -0.0018. The tested row groups did not display useful row-wise low-rank sharing.

These figures are sample-only observations, not full-checkpoint compression claims. The Actions workflow regenerates the diagnostic report from the retained source-run artifacts.

## Limits
No complete tensor or checkpoint is reconstructed. This does not evaluate inference quality, perplexity, or final file size. The 10,000x target and 1GB cap remain unproven.
