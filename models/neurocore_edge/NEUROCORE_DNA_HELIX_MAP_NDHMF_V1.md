# NeuroCore DNA Helix Map Format (NDHMF v1)

## The intended design

NDHMF stores the **complete structural map of a model**, not its numeric weight payload. The internal and external maps are serialized into a DNA-inspired double-helix sequence. A decoder rebuilds the exact map and follows its references to find weights, tokenizer assets, kernels, source checkpoints and other resources when required.

This is not a weight compressor. The archive explicitly records \`weight_payload_embedded=false\`, \`weight_references_preserved=true\`, and \`map_only=true\`. The 156 MB map target is measured against the complete internal+external map and all cross-links; it is not inferred from a small metadata header.

## Complete map compartments

- **Internal map:** model root, sections, layers, tensors, experts, routers, attention/MLP paths, embeddings, normalization, memory systems, atom/codebook references, operators, activation rules, tokenizer/vocabulary structure, modality routes, safety policies and runtime contracts.
- **External map:** source-model identities, immutable revisions, config/tokenizer fingerprints, weight shard locations, tensor storage references, datasets, licenses/provenance, external model adapters, device/storage providers and approved runtime dependencies.
- **Cross-link map:** typed edges such as \`stored_in\`, \`derived_from\`, \`uses_tokenizer\`, \`implemented_by\`, \`depends_on\`, \`compatible_with\`, \`routes_to\`, and \`reconstructs_from\`. Each edge has a unique link ID and both endpoints must exist in the declared entity inventory.
- Optional dedicated maps: runtime contract, epigenetic activation marks, provenance, memory, tokenizer, operators, modalities and safety.

Every first-class map entity may carry a globally unique \`entity_id\`. The same ID cannot be silently reused by an internal and external entity. Existing canonical IDs from \`canonical_id_pyramid.py\` can be retained and referenced; NDHMF is a serialization/duplex layer over that graph, not a second competing ID system.

## DNA double-helix encoding

Each section is canonicalized as UTF-8 JSON, compressed with zlib only when compression makes it smaller, and encoded as a primary 5'→3' nucleotide sequence. Two-bit base mapping:

| Base | Bits | Complement | Hydrogen bonds |
|---|---:|---|---:|
| A (Adenine) | 00 | T | 2 |
| C (Cytosine) | 01 | G | 3 |
| G (Guanine) | 10 | C | 3 |
| T (Thymine) | 11 | A | 2 |

Four nucleotides encode one byte. The complementary 3'→5' strand is derived during decoding, so the file does not waste space storing a duplicate strand. The pair stream is reversible: decode the two-bit symbols to the exact compressed bytes, decompress if needed, then parse the exact canonical JSON. DNA alphabet encoding itself does not compress data.

The archive validates A↔T and C↔G pairing. The number of hydrogen bonds is calculated from the base-pair identities (two for A–T, three for G–C). It is an integrity/structure rule, not cryptographic protection; SHA-256 section hashes and the genome root provide tamper detection.

## Biological properties represented

The default reference geometry is B-DNA. Values are approximate because real DNA is sequence-dependent and conformationally variable:

- Two antiparallel strands (5'→3' and 3'→5').
- Right-handed B-DNA helix; approximately 10.5 base pairs per turn.
- Approximately 0.34 nm rise per base pair, 34.3° rotation per base pair, around 3.4 nm pitch and 2.0 nm diameter.
- Watson–Crick complementary pairing and hydrogen-bond counts.
- Sugar-phosphate backbone, 2-deoxyribose, phosphate groups and 3'–5' phosphodiester links.
- Base stacking between adjacent base pairs, distinct from hydrogen bonding.
- Major and minor grooves. NDHMF exposes derived semantic/architecture and compact activation/routing indexes as digital views; these are not additional physical strands.
- Codons are groups of three bases. The format's 64-entry opcode registry is a NeuroCore map vocabulary, **not** the biological genetic code.
- A/B/Z conformation registry records alternate helix geometry descriptors; B-DNA is the default storage profile.

The higher-order organization is also represented as digital analogies:
- **Gene:** a uniquely identified map entity.
- **Chromosome:** a functional map domain.
- **Genome:** the model's complete internal and external map.
- **Nucleosome / histone block:** virtual 147-base-pair page and shared dictionary/index context, inspired by the nucleosome's approximately 147 bp wrapped around a histone octamer. This is a digital page boundary, not a claim that software bytes form a protein complex.
- **Chromatin:** hierarchical map packing and access indexes.
- **Supercoiling:** loop and locality references between distant sections.
- **Epigenetic marks:** versioned activation, access and visibility annotations.
- **Promoter / enhancer / terminator:** runtime entry-point, routing-priority and section-boundary annotations.

Biological reference sources: B-DNA dimensions, polarity and A/B/Z structural parameters are summarized by NCBI Bookshelf; the double helix's base stacking, hydrogen bonding and antiparallel organization are reviewed in the open-access DNA nanoassemblies article; nucleosome packaging is described by NCBI Bookshelf and the nucleosome core structure study. See:
- https://www.ncbi.nlm.nih.gov/books/NBK6545/
- https://pmc.ncbi.nlm.nih.gov/articles/PMC7727707/
- https://www.ncbi.nlm.nih.gov/books/NBK585710/
- https://pubmed.ncbi.nlm.nih.gov/12736678/

## Digital lifecycle analogies

- **Replication:** create a new immutable map version with copy-on-write references and a new root identity.
- **Transcription:** decode the helix map into a runtime-readable structural manifest.
- **Translation:** resolve structural references into tensor, operator, tokenizer and device requests.
- **Repair:** verify hashes and recover only from a replica with the same root identity.
- **Mutation:** create a versioned diff and new root; never silently change a published root.
- **Recombination:** merge compatible internal/external map branches only after endpoint, schema, version and provenance checks.

These are software lifecycle analogies, not claims that DNA chemistry is literally executed by the AI.

## File format and CLI

The \`.ndhm\` container has an 8-byte magic, 32-bit little-endian header length, canonical JSON directory and ordered section payloads. It stores section offsets, codec, raw/encoded SHA-256, nucleotide counts, base-pair statistics, hydrogen-bond totals, chromosome directory, codon registry and a root hash.

\`\`\`bash
python neurocore_dna_helix_map.py encode --input neurocore-model-map.json --output neurocore-map.ndhm

python neurocore_dna_helix_map.py validate --archive neurocore-map.ndhm

python neurocore_dna_helix_map.py decode --archive neurocore-map.ndhm --output neurocore-model-map-restored.json

python neurocore_dna_helix_map.py preview --archive neurocore-map.ndhm --section internal_map
\`\`\`

## Validation gates

1. Exact map round-trip: internal map, external map, links and optional sections compare equal after decoding.
2. Antiparallel pairing: every base on strand 1 has the correct complementary partner on strand 2.
3. Hydrogen bond accounting: A–T pairs contribute two; G–C pairs contribute three.
4. Backbone/stacking counts and codon grouping reconcile with sequence length.
5. Unique entity/link IDs, valid cross-link endpoints, valid section ranges and root identity.
6. Corrupt section bytes or modified headers fail closed.
7. Complete map byte size is reported. The 156 MB target is PASS only when the full real inventory, references and links are encoded and decoded exactly within that limit.

## Explicit exclusions

NDHMF does not embed model weights, does not guarantee 156 MB, does not claim that hydrogen bonds increase compression, and does not by itself execute Transformer inference. Its output is a map from which a lazy runtime can discover and fetch the required weights/operators. Actual weight availability and compatibility must be checked by the referenced storage/runtime layer.
