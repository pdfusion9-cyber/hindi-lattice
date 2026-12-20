# NeuroCore Open-Weight Reader (NOWR)

NOWR is an inspection-only pipeline for reading a pinned external model's vocabulary
and Safetensors weight tensors without loading the complete model into RAM.

## What it reads

1. The source model's immutable Hugging Face revision, config.json, tokenizer.json,
   vocabulary IDs, added tokens, and SHA-256 fingerprints.
2. Safetensors shard index and tensor metadata (name, shape, dtype, layer number,
   byte offsets, and embedding/head role hints).
3. Every tensor's raw payload in bounded chunks (default 16 MiB), recording a SHA-256
   digest per chunk and per tensor. A tensor is never materialized as one giant array.
4. The target Dhīr-2B architecture/tokenizer metadata and a conservative compatibility
   report.

It does not execute remote model code, deserialize pickle .bin files, write into
NeuroCore parameters, start an optimizer, or claim that equal shapes imply learned
weight alignment.

## Important distinction

Vocabulary IDs only describe how text is tokenized. Weight tensors encode parameters
in the source model's latent coordinate system. Even if two models have the same
vocabulary size and tensor shapes, their embedding spaces and internal representations
may be unrelated. Therefore NOWR marks those cases as
STRUCTURAL_MATCH_ONLY_NOT_PROOF_OF_WEIGHT_ALIGNMENT and refuses direct tensor copy.
An unrelated teacher's weights can be inspected, but transferring behavior requires
a separate validated conversion/teacher-student method.

## Install and run

~~~bash
python -m pip install huggingface_hub
export HF_TOKEN=...   # only for gated repositories; never commit this token
python models/neurocore_edge/open_model_weight_reader.py \
  --source-model-id <owner/model> \
  --source-revision <40-character-commit-sha> \
  --target-model-id zenteiq-ai/Dhir-2B \
  --target-revision 7cbe444cd1e45e25197cfa0f683b2cb575858169 \
  --worker-count 20 --worker-index 0 \
  --chunk-mib 16 \
  --output artifacts/open-weight-reader/worker-00.json
~~~

Run the same command on each runner with a unique worker-index from 0 to 19.
Workers are assigned whole Safetensors shards using deterministic round-robin
assignment. No shard is intentionally assigned to more than one worker. If the
teacher publishes fewer than 20 weight shards, some runners will be idle; NOWR does
not duplicate multi-gigabyte downloads just to keep every runner busy.

Each runner writes a JSON manifest containing the shard and tensor hashes it actually
read. Coverage verification must check that every expected shard appears once before
any downstream conversion process is considered complete.

## Current boundaries

- Only tokenizer.json and Safetensors weight files are accepted.
- Requires an immutable 40-hex revision.
- Candidate LICENSE files are identified in the provenance inventory; their presence
  is not a legal permission decision.
- This reader only inspects weights. It does not make a teacher's weights into training
  examples and it does not update the Dhīr-2B/NeuroCore checkpoint.
