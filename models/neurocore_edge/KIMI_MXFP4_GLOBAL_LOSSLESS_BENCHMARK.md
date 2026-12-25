# Global lossless Kimi MXFP4 symbol benchmark

## What it tests
This benchmark preserves and compresses the source representation directly:
- U8 packed bytes containing two E2M1 4-bit weight values each.
- U8 E8M0 block scales, one scale per group of 32 weights.
- One canonical Huffman code-length dictionary for all FP4 nibble symbols across selected experts.
- One canonical Huffman code-length dictionary for all scale-byte symbols across selected experts.

It does not expand weights to FP32 for the compression input. It fetches only exact Safetensors byte ranges for selected tensors, checks pinned revision/index, and compares decoded SHA-256 against the earlier verified 20-expert atlas.

## Scope and reproducibility
Default benchmark covers Layer 1 routed experts 0–19, W1 only. The pinned Kimi revision and index SHA are hard-coded. The command is:
```bash
python models/neurocore_edge/kimi_mxfp4_global_lossless_benchmark.py --output artifacts/kimi-mxfp4-global-lossless-report.json
```
The script reports original packed+scale payload, Shannon entropy, canonical Huffman payload bit count, estimated archive header, and actual zlib/bz2/lzma outputs. It records per-expert tensor hashes and verifies decoded hashes against the prior atlas where available.

## Exactness
The Huffman utility has canonical-code generation, bitstream encoding and decoding, and unit tests. The full benchmark's reported Huffman size is an exact code-length estimate; a production archive wrapper is not yet integrated. Standard compressor sizes are actual outputs over the concatenated original packed+scale byte streams. No weights are modified.

## Safety / limits
No full multi-GB shard is downloaded; only the tensor's byte ranges and checkpoint metadata. Remote model code is not executed. No NeuroCore parameters are changed, no weight transfer is performed, and no training begins. Selected layer/expert projections do not represent the full Kimi checkpoint. This is a lossless storage benchmark only, not a model quality or inference benchmark.
