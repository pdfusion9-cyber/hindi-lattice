# Public runner and training status

## Full-weight training implementation

- Target remains the existing Dhīr-2B-derived native NeuroCore backbone. No Experts, routers, LoRA or adapter sidecars are permitted.
- Added a fail-closed full-dense trainer, with every backbone parameter deliberately unfrozen, per-layer activation checkpointing, CPU Adafactor optimizer, held-out loss evaluation, and a sharded full-weight checkpoint format with optimizer state.
- Added a default-deny full-weight approval file. It requires two distinct human reviewers, exact train/validation/tokenizer hashes, rights/PII/consent review, held-out validation certification, the pinned Dhīr checkpoint revision, and an explicit maximum optimizer-step ceiling.
- The existing v3 reasoning candidate is still pending independent human review and rights confirmation. Its current hashes are pinned, but the full-weight approval file remains denied. Therefore this commit authorizes no optimizer step.
- The full-weight GitHub Actions workflow runs safeguard tests on push. Actual training is manual-dispatch only and is further gated by the approval manifest. With the current default-deny manifest, a requested train job exits before model loading or optimizer creation.
- The first training stage, once approved, is a single standard-runner full-dense smoke/session. A real 20-runner synchronous full-weight aggregation protocol is not yet implemented. Matrix runners are separate machines; they do not share RAM or model state.

## Existing native checkpoint

- Base: `zenteiq-ai/Dhir-2B`, immutable revision `7cbe444cd1e45e25197cfa0f683b2cb575858169`.
- Architecture: 28 decoder layers, hidden size 2048, vocabulary 131072.
- Keep the Dhīr-native model separate from the untrained v0.3.2 reference architecture; their tensors are not interchangeable.
- The native runtime wrapper freezes parameters for inference. The full-weight trainer deliberately unfreezes the underlying backbone and verifies all named parameters are trainable before optimizer construction.

## Standard GitHub runner constraints (verified 2026-12-20)

- Standard public Linux runner: 4 vCPUs, 16 GB RAM, 14 GB SSD.
- Each normal hosted job runs on a new VM; matrix workers are not one shared-memory process.
- A hosted job can run for at most 6 hours.
- These limits mean the 2B full-dense optimizer/activation/checkpoint memory envelope must be measured on an actual runner before increasing sequence length, batch size, or session duration.

## Required before optimizer steps

1. Two independent human reviewers must complete the full-base-weight approval file for the exact data hashes.
2. Confirm content authorship/rights and commercial-training restrictions.
3. Verify the saved Dhīr tokenizer vocabulary hash against the approval record.
4. Execute the gated single-runner smoke and inspect memory, finite loss, gradient coverage, checkpoint reload and held-out loss.
5. Design and verify full-weight multi-worker aggregation before claiming a 20-runner continuous training loop.


## Real-checkpoint preflight added

- The full-weight preflight now loads the immutable real Dhīr-2B checkpoint on the standard CPU runner, checks clean tensor loading, verifies the 28-layer/131072-tokenizer configuration, requires the native chat template, unfreezes and counts every dense parameter, enables activation checkpointing, and records the parameter/gradient memory lower bound.
- This read-only preflight creates no optimizer and performs zero backward or optimizer steps. It does not bypass the full-weight dataset approval gate.
