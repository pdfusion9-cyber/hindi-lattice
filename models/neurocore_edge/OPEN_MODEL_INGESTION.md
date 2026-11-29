# NeuroCore Open-Model Ingestion Engine (OMIE)

## Purpose

OMIE admits external open-weight models only through a reviewed, reproducible transfer decision. It does not replace the canonical NeuroCore backbone or treat raw weights as a text corpus.

## Transfer policy

1. **DIRECT_IMPORT** — only when the full architecture and tokenizer fingerprints match, an explicit source-to-target tensor map exists, tensor shapes/finiteness are verified, and semantic compatibility is reviewed.
2. **ADAPTER_IMPORT** — only when the adapter targets the exact NeuroCore base fingerprint, target module shapes and semantics match, and tokenizer fingerprints are identical.
3. **SEQUENCE_DISTILLATION** — default for unrelated architectures. Load the teacher with its own architecture/tokenizer, freeze it, generate targets, tokenize those targets with the native NeuroCore tokenizer, and train one assigned native expert. Never compare logits across unrelated vocabularies.
4. **REJECT** — when revision, licence/access, hashes, modality support, tensor semantics or student prerequisites cannot be proved.

The compatibility analyzer is a pure metadata gate. It performs no download, code execution, tensor mutation or training.

## Required source manifest

Every source needs:
- owner/model repository ID and immutable 40-character commit SHA;
- exact model-card/terms URL and a source-specific reviewed licence decision;
- intended-use permissions (internal research and commercial training are separate);
- access state and explicit gated-terms acceptance if required;
- architecture/config and tokenizer SHA-256;
- every weight shard name and SHA-256;
- modality and task contract;
- explicit tensor mapping and semantic review for any direct copy.

Hash verification happens on downloaded bytes; registry metadata alone does not prove a match.

## Canonical student prerequisites

The canonical target is NeuroCore-Edge v0.3.2:
- 3,074,921,472-parameter 20-expert reference design;
- 2 prelude blocks + 4 unique core blocks repeated 5 times + 2 coda blocks;
- top-2 routing for normal inference and a fixed-expert forward path for isolated training.

At the inspected canonical branch revision, config marks the model UNTRAINED_INITIALIZATION_ONLY, production training is disabled, and the native student tokenizer asset is absent. The separate Dhīr-2B adapter-training run is not a trained checkpoint for this 3.075B canonical architecture and must not be substituted.

Therefore this first OMIE stage validates manifests and transfer decisions only. Real teacher distillation remains blocked until:
1. the canonical executable architecture and parameter-count checks pass;
2. a trained canonical shared-backbone checkpoint exists and is fingerprinted;
3. the native NeuroCore tokenizer exists and its exact SHA-256 is reviewed;
4. the student-side distillation corpus/split is approved;
5. source revision, licence, access and weight-shard hashes are verified;
6. actual teacher/student hardware passes preflight.

## Modality boundary

A text-only student can distil text outputs from a text teacher. A vision teacher can contribute OCR/document text only for explicitly text-supervised tasks; it does not give the student image-input capability. Audio synthesis requires an audio student stack. Sequence-to-sequence teachers need an encoder-decoder loader.

## Self-improvement loop

Teacher outputs -> schema/safety/factual filtering -> independent review -> approved student-side examples -> fixed-expert distillation -> held-out evaluation -> promote or rollback.

Unreviewed model-generated output is candidate data, never automatic ground truth.

## Candidate registry

See open_model_registry.json. Entries are candidates only. No source has a pinned revision or approved download/training permission in this initial registry.
