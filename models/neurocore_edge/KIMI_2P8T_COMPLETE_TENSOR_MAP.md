# NeuroCore 2.8T Kimi complete tensor map: 20-runner pipeline

This pipeline maps the pinned Kimi K3.1 Pro checkpoint at revision c51ef0766d2cef8b78c972f97710245f9866c939. The source documentation describes approximately 2.8T total and 104B active parameters, 93 layers, 896 experts and 96 Safetensors shards.

## Parallel mapping

GitHub Actions uses a 20-slot worker matrix with max-parallel set to 20. Every worker resolves the same immutable index and validates its modulo-assigned shard headers through bounded HTTP byte ranges. The output records each tensor name, shape, stored dtype, shard, relative offsets, layer/expert classification, source index digest, header digest and byte count. Full tensor payloads are not downloaded during mapping.

The merge refuses incomplete worker outputs, mixed revisions/index digests, missing or duplicate shards/tensor keys, and per-shard byte mismatches. The encoder writes the entire tensor inventory into NCMAP and requires exact decode equality.

## NeuroCore internal ID pyramid

- Genome root: content identity for model ID, immutable revision and source index digest.
- Chromosome: one model layer or shared/global tensor domain.
- Gene: deterministic ID derived from model ID, revision and tensor name.
- Atom locator: source shard and exact Safetensors byte span, with dtype and shape.
- Layer/expert metadata allows actual router-driven lazy lookup; prompt text is not substituted for router outputs.

The NCMAP archive carries all tensor names and their dtype/shape/role/layer/expert/shard byte locators. IDs can be deterministically recomputed from the stored tensor names and pinned revision.

## Important boundary

This is a compressed metadata locator index, not a compressed copy of the 2.8T weights. It identifies exact source bytes to request. Reconstructing a tensor requires fetching those byte ranges (or using a complete local shard mirror), verifying bytes and decoding Kimi-specific MXFP4 packed values/scales. This mapping stage does not fetch all approximately 1.56 TB of weight payload, transfer weights into NeuroCore, or make the model directly inference-ready.

The workflow publishes the encoded NCMAP archive, codec report and full tensor/shard locator manifests. Actual archive size and the 156 MB / 1 GB gates are measured and reported rather than claimed in advance.
