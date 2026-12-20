# NeuroCore Open-Weight Reader (NOWR)

NOWR reads a pinned external model's tokenizer vocabulary and Safetensors tensors
without loading the complete model into RAM or executing repository-provided code.

## Selected source: Qwen4-35B-A3B

- Repository: Qwen/Qwen4-35B-A3B
- Pinned revision: c93e56b88723044caa5fb44d752795e41f7a0cc8
- Model license: Apache-2.0 (retain the upstream license and notices)
- Safetensors: 33 shards, indexed by model.safetensors.index.json
- Published tensor payload size: 113,646,523,896 bytes
- Tokenizer format: tiktoken.model BPE ranks plus tokenizer_config.json added tokens
- Model configuration: Qwen4 multimodal MoE; 40 language layers, 2,048 hidden size,
  vocabulary size 248,320, 256 routed experts with 8 selected per token.

This is a large open-weight teacher candidate for inspection. Its MoE and multimodal
architecture are properties of the external teacher only; NeuroCore remains on its
native Dhīr-2B dense backbone and does not receive Qwen experts or vision modules.

## What NOWR reads

1. Immutable source and target revisions, model config, tokenizer files, token IDs,
   added special tokens and SHA-256 fingerprints.
2. Safetensors shard index and tensor metadata: names, shapes, dtypes, layer IDs,
   byte offsets, embedding/head hints.
3. Each tensor payload in bounded chunks (default 16 MiB), recording per-chunk and
   per-tensor SHA-256. The reader does not materialize a whole tensor in memory.
4. A complete vocabulary dump from worker zero, including lossless byte-hex BPE values, readable GPT-2-style byte-unicode token displays, named special tokens and all reserved placeholder IDs.
5. A conservative source/target architecture and tokenizer compatibility report.

For Qwen4, NOWR parses the upstream tiktoken BPE file and added-token metadata directly.
It does not call Transformers with trust_remote_code, import Qwen's Python tokenizer,
or execute any remote code.

## Parallel scan

Run twenty jobs with unique worker indices 0-19. Deterministic round-robin assigns
whole Safetensors shards. The current Qwen4 checkpoint has 33 shards, so thirteen
workers receive two shards and seven workers receive one. Each worker produces a
hash report. The merge step verifies every expected shard was read exactly once and
that tensor names are unique before writing combined_weight_read_report.json.

## Compatibility boundary

Dhīr-2B has a different architecture and tokenizer from Qwen4. Matching hidden width
does not make the learned latent coordinates interchangeable. The reader therefore
does not copy Qwen tensors into Dhīr or claim a training update. Its combined report
will identify structural mismatches. Any later weight conversion requires an explicit
mathematical mapping and validation; otherwise, teacher behavior must be transferred
through a separately approved training/distillation path.

## Local invocation

~~~bash
python -m pip install huggingface_hub tiktoken
python models/neurocore_edge/open_model_weight_reader.py \
  --source-model-id Qwen/Qwen4-35B-A3B \
  --source-revision c93e56b88723044caa5fb44d752795e41f7a0cc8 \
  --target-model-id zenteiq-ai/Dhir-2B \
  --target-revision 7cbe444cd1e45e25197cfa0f683b2cb575858169 \
  --worker-count 20 --worker-index 0 \
  --chunk-mib 16 \
  --output artifacts/open-weight-reader/worker-00.json
~~~

The script is inspection-only: it never loads teacher weights into NeuroCore, changes
NeuroCore parameters, creates optimizer state, or starts training.
