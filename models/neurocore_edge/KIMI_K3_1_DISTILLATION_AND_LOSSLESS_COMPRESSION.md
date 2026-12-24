# Kimi K3.1 teacher distillation + exact lossless checkpoint compression

## Model/source
- Official teacher checkpoint: `moonshotai/Kimi-K3.1-Pro`
- Pin an immutable Hugging Face commit SHA before any download/training.
- Review and archive the exact checkpoint license and source revision.
- The public model card describes a very large MoE checkpoint (about 2.8T total / 104B active parameters) and a repository around 1.56 TB; full local teacher inference is not a normal Android/GitHub-hosted-runner task.
- API Terms are separate from the downloadable checkpoint license. Do not use hosted Kimi API responses to train a competing model unless the applicable API Terms or written permission allow it.
- No Kimi checkpoint has been downloaded and no Kimi teacher generation or student training is claimed by this document.

## Lossless compression
Run `python lossless_tensor_archive.py compress <shard.safetensors> <archive_dir>`, then `restore <archive_dir> <restored.safetensors>`.
- Tensor name, dtype, shape, raw payload bytes, shard metadata and SHA-256 are recorded.
- Restore checks every tensor hash and verifies the rebuilt safetensors shard hash.
- No quantization, pruning, dtype conversion, or numeric approximation is performed.
- zlib lossless compression may produce modest savings or even larger output for already quantized / high-entropy weights. It cannot guarantee a large size reduction.
- The current utility processes one shard at a time but reads that shard into memory. Use bounded shard-level workflow; don't try to archive the entire multi-terabyte repository as one file.

## Distillation protocol
1. Pin source checkpoint, license and tokenizer hashes; run bounded shard inspection only.
2. Confirm teacher runtime and compatible tokenizer. If teacher is too large for available hardware, use a separately authorized local inference host or a legally approved smaller teacher; do not silently fall back to API distillation.
3. Generate concise verified response targets, not hidden chain-of-thought. Store prompt, target, language/domain, source revision, teacher inference config, provenance, rights, and data hash.
4. Deduplicate; remove PII; filter malformed/unsafe/unsupported outputs; build a held-out split by source/problem family to avoid leakage.
5. Train the native NeuroCore/Dhīr dense student with causal next-token loss on response tokens. Teacher remains frozen; student weights and optimizer state are checkpointed.
6. Benchmark pre/post on Hindi, English, multilingual, math, scientific QA, logic, long context, factuality, and refusal/safety. Keep checkpoint provisional until independent evaluation passes.
7. Report teacher examples generated, accepted/rejected counts, optimizer steps, loss, checkpoint hash, and benchmark delta. Do not equate corpus import or retrieval with weight learning.

## Status
- Lossless tensor archive implementation and unit-test code committed to this branch.
- Kotlin test compilation failure from deprecated `createTempDir()` fixed with JDK `Files.createTempDirectory()`.
- CI run and full Kimi distillation remain unverified / not executed.
