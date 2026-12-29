# NeuroCore Dynamic Exact Weight Materializer

## Architecture

This stage does not compress weights. It uses the verified full internal parameter atlas as a precise tensor locator and materializes only requested values at runtime.

\`ParameterMapResolver\` indexes the sorted gzip JSONL map into a compact read-only SQLite lookup table. Each record retains the tensor name, stable ID, layer/expert role, operation family, exact Safetensors dtype/shape, shard-local offsets, absolute source byte span, pinned header hash, and paired MXFP4 scale locator.

\`SourcePayloadReader\` verifies the actual Safetensors header against the atlas before reading any tensor payload. It rejects source revision drift, header hash mismatch, dtype/shape/offset mismatch, invalid byte spans, full-shard fallback, and oversized individual payloads. Reads are bounded to 64 MiB per request and streamed to a temporary file before atomic rename.

\`DynamicWeightMaterializer\` can:
- preserve native BF16/F32/U8 tensor payload bytes exactly;
- resolve an MXFP4 packed tensor and its E8M0 scale tensor as one paired request;
- decode MXFP4 E2M1 low-nibble-first values and E8M0 scales into little-endian FP32 output, row by row;
- plan a layer using common tensors plus only caller-selected routed experts (1–16), excluding the other 880+ expert tensors from the payload fetch plan.

## Commands

Build a local lookup index from the complete atlas artifact:

\`\`\`bash
python models/neurocore_edge/neurocore_dynamic_weight_materializer.py build-index \\
  --map neurocore-kimi-full-internal-parameter-map.jsonl.gz \\
  --database neurocore-kimi-parameter-map.sqlite \\
  --expected-record-count 497340
\`\`\`

Prepare an on-demand layer/expert plan (no weight payload is fetched):

\`\`\`bash
python models/neurocore_edge/neurocore_dynamic_weight_materializer.py plan-layer \\
  --database neurocore-kimi-parameter-map.sqlite \\
  --layer 12 --experts 7,23,88,120 \\
  --output layer12-selected-weights.json
\`\`\`

Materialize one selected tensor from the pinned checkpoint via HTTP byte ranges:

\`\`\`bash
python models/neurocore_edge/neurocore_dynamic_weight_materializer.py materialize \\
  --database neurocore-kimi-parameter-map.sqlite \\
  --tensor-key 'language_model.model.layers.12.block_sparse_moe.experts.7.w1.weight_packed' \\
  --output selected-expert-w1.f32
\`\`\`

For an existing local shard mirror, pass \`--local-shard-dir\`.

## Validation

The GitHub workflow uses synthetic Safetensors fixtures to verify:
- full map record validation, deterministic IDs, and map SHA/count checks;
- exact SQLite tensor lookup and missing-key behavior;
- layer/expert selective plan behavior;
- strict source header SHA, shape, dtype, and byte-range verification;
- bit-exact native BF16 payload preservation;
- MXFP4 nibble ordering, E8M0 scaling, reserved-code rejection, and streaming FP32 decode;
- full checkpoint is never loaded into RAM.

## Current limitations

This stage is a verified tensor lookup and exact payload materialization utility, not a full neural inference runtime. It does not yet execute Kimi attention, KDA/DSA, AttnRes, MoE routing, residual flow, or logits generation in NeuroCore. The real source checkpoint requires network access and any needed access token. The atlas metadata alone cannot recreate numeric weight values: payload bytes must be fetched from the pinned source or supplied through a local mirror.

The GitHub test workflow is capped at 10 minutes and does not download the source checkpoint payload or retrain any model.
