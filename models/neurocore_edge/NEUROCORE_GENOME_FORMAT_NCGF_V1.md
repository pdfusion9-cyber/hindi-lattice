# NeuroCore Genome Format (NCGF v1)

## Purpose

NCGF is a versioned, DNA-inspired storage format for the complete NeuroCore **weight payload**. It is intended to preserve the complete weight payload and its reconstruction instructions in a unique, content-addressed hierarchy. The DNA language is an organizational metaphor only; this is a digital binary format, not biological DNA and not a claim that biological storage properties apply.

The target execution model is **on-demand reconstruction**: resolve a requested tensor, layer, expert, or source shard from the genome index, decode only the chunks needed, verify their hashes, and materialize that data into a memory-mapped or runtime-owned buffer. The current v1 prototype proves byte-exact tensor and shard reconstruction on fixtures. Config/tokenizer assets and inference runtime kernels are declared as required-but-not-embedded; full Transformer inference integration is not complete.

## Genome hierarchy (standing pyramid)

| DNA-inspired term | NeuroCore object | Required identity |
|---|---|---|
| Genome root | One full checkpoint identity and inventory root | \`NCGF1-ROOT\` |
| Chromosome | Functional tensor group, currently keyed by tensor role (attention, routed expert, embedding, etc.) | \`NCGF1-CHROMOSOME\` |
| Gene | One named model tensor, including layer/expert, dtype and shape | \`NCGF1-GENE\` |
| Codon span | A tensor's range inside one or more independently decoded shard chunks | ordered chunk references and byte offsets |
| Base sequence | Original source bytes of the Safetensors shard | SHA-256 protected bytes |

The existing \`canonical_id_pyramid.py\` provides the global content-addressed pyramid DAG (\`model_root -> section -> layer -> tensor -> tile -> atom/code/residual\`). NCGF can bind its \`pyramid_root_id\` to that graph. The NCGF genome root additionally commits to the model revision, every semantic gene ID and every unique payload chunk ID.

## Uniqueness and deduplication

- A gene ID is a deterministic hash of \`(model_id, revision, tensor_name)\`. Distinct named tensors therefore retain distinct semantic identities.
- A payload content ID is a hash of the exact tensor payload bytes. Equal contents can be recognized without confusing their semantic roles.
- A chunk ID is a domain-separated hash of the uncompressed chunk bytes. Repeated identical chunks are stored once and referenced from more than one source shard.
- Chunk and gene references are edges; a reference never copies the referenced payload.
- The manifest has unique gene and chunk tables. Readers reject duplicate IDs, unsafe paths, missing references, corrupted chunks, gaps in shard coverage and byte/hash mismatches.

## Storage and reconstruction

NCGF v1 stores each complete source shard as independently decodable chunks (default 8 MiB). Each chunk uses \`zlib\` only when it is smaller than its raw bytes; otherwise it is stored raw. This prevents an already compressed/high-entropy block from growing merely because it was compressed again.

The manifest records:

1. Pinned model ID/revision and config/index fingerprints.
2. The complete tensor inventory: tensor name, semantic gene ID, role, layer/expert, dtype, shape and raw byte count.
3. The chunk catalogue: content ID, codec, storage path, compressed/raw byte counts and both SHA-256 digests.
4. For every gene, ordered spans identifying exactly which bytes from which chunks reconstruct that tensor.
5. For every source shard, its ordered full-file chunk sequence, total byte count and original whole-shard SHA-256.
6. The genome root, optional canonical pyramid root, and explicit flags for self-containment, losslessness and inference readiness.

A reader can reconstruct a gene without decoding unrelated chunks. It can also reconstruct a whole source shard byte-for-byte. The exact source shard contains the original Safetensors header and payload, so normal Safetensors readers can subsequently interpret the restored weights. MXFP4/BF16/F16 decoding remains the responsibility of the source tensor decoder/runtime.

## Quality states must not be mixed

- \`embedded_lossless\`: every source weight-shard byte is embedded and verified; reconstruction must be byte-identical. The v1 weight genome is not yet a self-contained inference runtime.
- \`external_reference\`: weights are referenced outside the genome. It is an index/map, not a self-contained checkpoint.
- lossy/quantized genome variants must use a different declared reconstruction mode and report weight error, projection/logit error and full-model task benchmarks. They must never be labelled byte-exact.

An NCMAP metadata archive is not a self-contained genome: it records tensor layout and locations but does not carry weights. Likewise, the recent shared-reference codec experiments cover a selected 20-worker sample, not the full checkpoint. Those artifacts must not be promoted to complete-genome status.

## Build and validate

From \`models/neurocore_edge\`:

\`\`\`bash
python neurocore_genome_format.py build \\
  --inventory /path/to/kimi-full-global-atom-map.json \\
  --shards-dir /path/to/all/source-safetensors-shards \\
  --output-dir /path/to/neurocore-genome.ncgf \\
  --chunk-bytes 8388608

python neurocore_genome_format.py validate \\
  --genome-dir /path/to/neurocore-genome.ncgf

python neurocore_genome_format.py restore-shard \\
  --genome-dir /path/to/neurocore-genome.ncgf \\
  --shard-name model-00001-of-000096.safetensors \\
  --output /path/to/restored/model-00001-of-000096.safetensors
\`\`\`

The builder is bounded-memory: it reads one chunk at a time and keeps only a small decoded-chunk cache while hashing tensor spans. A complete multi-terabyte genome must still write and store the complete source payload unless a measured lossless codec reduces it. Building a 1.56 TB self-contained checkpoint is a real storage/transfer operation, not a metadata-only CI test.

## 156 MB / 10,000x target

The 156 MB target remains a research target, not an accepted result. For a roughly 1.561 TB indexed source payload, a 10,000x archive limit is about 156.1 MB. The complete encoded genome size must include all weight payload chunks, decoder/codebook data, manifest/index, checksums and runtime dependencies. NCGF refuses to claim the target merely because its manifest is small. The current prototype sets \`target_156mb_proven=false\` and \`compression_10000x_proven=false\`.

If the complete source payload cannot be represented at the target size with verified reconstruction and acceptable model behavior, report the actual size. Do not remove residuals, tensor coverage or expert blocks merely to satisfy a size badge. A smaller *student* checkpoint obtained by distillation is a different model and must be named and benchmarked as such.

## Prototype status

- Implemented: NCGF v1 directory manifest, unique genome/chromosome/gene/chunk IDs, content-addressed chunk deduplication, per-gene random-access spans, byte-exact gene reconstruction, byte-exact shard restoration, bounded chunk processing and integrity validation.
- Unit fixtures: build, full coverage rejection, modified-chunk rejection, individual gene restore and whole-shard identity.
- Not done: packaging the entire Kimi checkpoint, full-model on-device runtime integration, complete-model forward pass, autoregressive generation, or validation of the 156 MB / 10,000x target.
