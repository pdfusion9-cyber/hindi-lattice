# Dhīr-5B teacher checkpoint preflight

This stage resolves the public Dhīr-5B-A1.7B Hugging Face repository to an immutable
commit SHA and downloads only small metadata files: config, tokenizer, safetensors
index, model card/license, and Python source files for hashing. No model code is
imported or executed and no weight payload is downloaded.

It records:
- resolved model revision SHA (even when resolving main);
- model-card license declaration and checks it is Apache-2.0;
- config SHA-256 and normalized architecture fields;
- exact token-ID/string vocabulary fingerprint versus pinned Dhīr-2B;
- safetensors index hash, tensor-key count, unique shard count and total bytes;
- hashes and names of upstream implementation files without executing them.

The expected Dhīr-5B architecture is 28 layers, width 2,560, 20 query heads, 5 KV
heads, head width 128, 12 routed experts, top-2, and vocabulary 131,072. Dhīr-2B
student remains dense with width 2,048, 16/8 heads and tied input/output embeddings.

A green metadata preflight does not mean the teacher can already be executed by
NeuroCore. The next safe step is to inspect the hashed MoE implementation, vendor a
reviewed local source, run teacher forward/parity tests, collect activations, then
begin dense-student distillation only after the training authorization and checkpoint
recovery path have been verified.
