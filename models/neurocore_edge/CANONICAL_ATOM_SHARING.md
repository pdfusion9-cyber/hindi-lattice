# NeuroCore Universal Canonical Atom Sharing (UCAS)

## Purpose
UCAS partitions tensor byte streams into fixed-size atoms, stores each exact repeated atom once in a shared dictionary, and stores compact references at each occurrence. Decode reconstructs the original bytes exactly, including dtype bit patterns and NaN payloads.

## Claims and limits
- Dictionary sharing applies across all tensors passed to one archive, including different layers or experts.
- Equality is byte-for-byte, not hash-only; this avoids hash collision aliasing.
- Tensor name, dtype, shape, itemsize, byte length and SHA-256 are recorded.
- Dictionary and index streams are zlib-compressed; decoder checks section and tensor hashes.
- If weights contain few repeated blocks, metadata/index overhead can make the archive larger. The measured ratio is reported; no 10,000x or forced ratio is claimed.
- UCAS does not change model values, architecture, logits or inference quality. It is not distillation and does not make Kimi shards runnable as a Teacher.
- Current codec is bounded to one manageable shard/group. A whole multi-terabyte checkpoint needs shard-by-shard processing and a disk-backed global index/merge before production-scale claims.

## Future stages
1. Exact canonical sharing (implemented, bit-perfect).
2. Prototype/Residual sharing (future): near-identical blocks share a prototype and carry residuals. Lossy unless residuals reconstruct exactly; gate by held-out quality, logits, save/reload and runtime tests.
3. Structured factorization (future): verified low-rank/subspace structure; a model transformation, not simple deduplication.

## NeuroCore integration contract
- Wrap compatible NeuroCore tensors only after existing provenance/architecture checks.
- Fully reconstruct and verify tensors before passing them to the model loader; never guess partial mappings.
- Kimi remains a separate Teacher artifact. Kimi-to-NeuroCore transfer still requires verified Teacher forward passes and sequence/logit distillation.
- Keep the original checkpoint as rollback until all hashes and held-out quality checks pass.

## Why 10,000x cannot be promised
Lossless compression of arbitrary independent data cannot remove the information needed to recover it. UCAS can reach large ratios only if enough exact repetition or compressible structure exists. A 10,000x target is experimental, not guaranteed. Approximate methods must report the storage/quality tradeoff and never silently alter weights.

## Test
\`python -m unittest -v test_canonical_atom_sharing.py\`
