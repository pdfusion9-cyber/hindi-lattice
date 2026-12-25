# Kimi K3.1 selected expert canonical-atom benchmark (2026-12-25)

## Data and verification
- Source artifact: `neurocore-kimi-20-expert-decoded-atlas` (workflow artifact 17823736636).
- Source: `moonshotai/Kimi-K3.1-Pro`, revision `c51ef0766d2cef8b78c972f97710245f9866c939`.
- Selected tensors: Layer 1, routed experts 0–19, W1 projection only.
- Per tensor: 3072 × 3584 = 11,010,048 weights; 44,040,192 decoded FP32 bytes.
- Across 20 tensors: 220,200,960 values / 880,803,840 decoded FP32 bytes.
- All 20 decoded tensor SHA-256 hashes matched the artifact manifest.
- Original W1 packed U8 payload estimate: 20 × (3072 × 1792) = 110,100,480 bytes, representing two FP4 values per byte.
- MXFP4 group scale byte count is estimated as one U8 per 32 values = 6,881,280 bytes. Source total estimate = 116,981,760 bytes. Actual scale dtype/shape is not represented in this decoded atlas record; this is an explicitly labeled estimate.

## Exact global scalar dictionary / entropy check
Across the selected decoded weights:
- Exact float32 bit patterns: 58.
- Shannon entropy of the empirical symbol distribution: 3.9704815 bits/weight.
- Huffman average code length estimate: 4.0102479 bits/weight.
- Estimated Huffman bitstream: 110,382,554 bytes.
- Estimated saving vs packed FP4 payload plus assumed U8 scales: 5.64%.
This estimate does not include a production header/table/decoder, and scalar Huffman coding is not a 10,000× compression path. It shows that exact shared-symbol coding alone is only modestly smaller than the source quantized representation.

## Lossy shared vector atom holdout
A deterministic stratified sample was taken from each of the 20 expert tensors, split into train and holdout tiles. One global spherical dictionary of 128 vector atoms (dimension 32) was fit on train tiles; every holdout tile uses that one bank. The benchmark evaluates 1–4 atom references per tile and optional sparse residuals, using FP16 coefficients and INT8 residuals.

The run reported these example holdout tradeoffs:
| Atom terms/tile | Residual positions/tile | Relative RMSE | Max absolute error | Zlib archive bits/weight |
|---:|---:|---:|---:|---:|
| 1 | 0 | ~0.874 | ~0.113 | ~0.712 |
| 2 | 0 | ~0.775 | ~0.098 | ~1.348 |
| 3 | 0 | ~0.690 | ~0.095 | ~1.993 |
| 4 | 0 | ~0.617 | ~0.081 | ~2.643 |
| 1 | 2 | ~0.728 | ~0.070 | ~1.771 |
| 2 | 2 | ~0.647 | ~0.064 | ~2.407 |
| 2 | 4 | ~0.557 | ~0.050 | ~3.219 |

These are exploratory sample metrics. High relative reconstruction error makes the configurations unsuitable for claiming quality preservation. The compressed bit estimates are from the research evaluator, not the final archive codec's full production overhead.

## Conclusion
- Global canonical IDs work as a sharing scheme, but a single global vector bank does not magically create high redundancy across unrelated dense weight tiles.
- Exact lossless scalar symbol coding yields only a small improvement over the already-quantized MXFP4 source in this selected tensor set.
- Lossy vector atom coding can reduce storage further, but current holdout weight errors are large. Model inference, logits, perplexity, or task-quality preservation have not been evaluated.
- No NeuroCore parameters were modified and no distillation/training was started.
- Next research directions: exploit the source's own MXFP4 block scales and nibble values directly; test blockwise/groupwise codebooks or structured low-rank plus sparse residual; then benchmark full-layer forward outputs before integrating.
