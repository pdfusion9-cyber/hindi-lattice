# NeuroCore Phase 2 Readiness & Review Packet
Date: 2026-12-20
Branch: `feat/neurocore-commercial-readiness-audit-20261218`
Verified head at packet creation: `40b110bbf47ea01c6db8895357accb9d7a9f3b11`

## 1. Verified pilot outcome

GitHub Actions run #26:
- Run ID: `50641260710`
- Commit: `40b110bbf47ea01c6db8895357accb9d7a9f3b11`
- Result: both workflow jobs succeeded.
- Run URL: https://github.com/pdfusion9-cyber/hindi-lattice/actions/runs/50641260710

The one-step full-dense update itself occurred in run #19 (ID `50629851571`). The trainer called `loss.backward()` and `optimizer.step()`, then saved a full-dense checkpoint at the configured one-step checkpoint cadence. Its job later failed during held-out evaluation because one or more validation rows exceeded the 256-token cap. The resulting artifact was preserved and subsequently validated.

Run #26 downloaded that artifact using the official Actions artifact downloader, verified its SHA-256 digest, checked the checkpoint manifest and loaded all five backbone weight shards in validation-only mode. The final report recorded:
- status: `FULL_DENSE_CHECKPOINT_VALIDATED`
- total completed optimizer steps: 1
- optimizer steps in validation-only session: 0
- optimizer: Adafactor
- held-out loss on the four evaluated examples: 1.8817069232463837
- held-out rows total: 1,319
- evaluated: 4
- overlength and skipped without truncation: 11
- eligible but not evaluated because the run capped evaluation at four examples: 1,304

The four-example loss is a smoke evaluation only. It is not a statistically representative full validation result, a baseline comparison, or evidence that quality improved.

## 2. Exact current authorization boundary

The checked-in approval file is still:
- approval scope: `internal_research_full_base_weight_one_step_pilot`
- maximum optimizer steps: 1
- commercial training: disabled
- public checkpoint redistribution: disabled
- independent reviewer list: empty, intentionally
- source data: OpenAI GSM8K repository, immutable revision `3101c7d5072418e28b9008a6636bde82a006892c`, MIT license.

This approval does not authorize a second optimizer step, a longer run, commercial training, or public distribution. Do not change the step ceiling or insert reviewer identities without actual independent human review.

## 3. Model and data facts established by the workflow

- Base checkpoint: `zenteiq-ai/Dhir-2B`
- Base revision: `7cbe444cd1e45e25197cfa0f683b2cb575858169`
- Architecture: `0.5.0-dhir-native-noexperts`
- Parameters: 2,030,167,040 total and trainable in the preflight.
- Decoder layers: 28.
- Vocabulary size: 131,072.
- Training data: 7,473 GSM8K train rows.
- Held-out split: 1,319 rows.
- The training job is currently single-runner CPU execution. This workflow does not yet implement synchronized full-weight updates across 20 GitHub runners.

## 4. Required Phase 2 work before any expanded optimizer run

### A. Independent data and rights review
Two distinct, real human reviewers must complete every review category required by `validate_full_weight_authorization()`:
- all training rows reviewed;
- all held-out validation rows reviewed;
- answer accuracy reviewed;
- rights and license reviewed;
- privacy/PII and consent reviewed;
- split leakage reviewed;
- review date recorded.

The reviewer IDs and attestations must be real. The project must not manufacture reviewers or claim automated checks are human review.

### B. Performance and quality evaluation
Before interpreting the pilot as an improvement:
- compare the unmodified pinned Dhīr-2B base against the one-step checkpoint on the same deterministic held-out sample;
- record the exact example IDs, token lengths, tokenizer fingerprint, and loss for both;
- expand the held-out evaluation beyond four examples, with an explicit compute/time budget;
- report overlength, skipped, and evaluated rows separately; never silently truncate.

### C. CPU and multi-runner engineering
The current full-dense workflow is single-runner. The project goal of 20 GitHub runners is not fulfilled by this job.
Before claiming distributed speedup, implement and test:
- deterministic data sharding and shard provenance;
- a mathematically correct gradient/parameter synchronization or aggregation method;
- identical starting checkpoint and optimizer-state handling;
- step/epoch agreement and duplicate/missing-example guards;
- crash recovery, checkpoint integrity, and reproducibility;
- a measured comparison against the single-runner baseline.

Using 20 runners only to download/read data is parallel preprocessing, not distributed full-weight training.

### D. New approval required
Only after the above review and systems work should a new approval scope and maximum optimizer-step ceiling be recorded. Keep commercial training and public redistribution explicitly disabled unless separately authorized. A multi-step approval must include the exact model revision, dataset/license revision, train/validation hashes, tokenizer vocabulary hash, review records, step ceiling, and checkpoint policy.

## 5. Current safe next action

Continue with non-training validation and engineering only:
1. preserve the validation-only report as a separate artifact;
2. build a base-vs-one-step comparison on a deterministic held-out sample;
3. benchmark CPU memory and wall time;
4. design and test the 20-runner synchronization architecture.

No additional optimizer step is authorized by the current approval file.
