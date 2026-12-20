# Public runner and training status

## Current decision

- **Requested training target:** continue training the existing Dhīr-2B-derived NeuroCore native backbone, with its full dense model parameters trainable. No Experts, routers, LoRA, or sidecar adapters.
- **Execution status: BLOCKED — no full-weight training run has started.**
- The native wrapper `models/neurocore_edge/dhir2b_neurocore.py` freezes every backbone parameter (`requires_grad=False`) and its `train(True)` method raises. No reviewed full-weight trainer, dense optimizer/checkpoint-resume loop, or strict full-checkpoint aggregation pipeline is present on this branch.
- `models/neurocore_edge/neurocore_noexperts_self_correction_train.py` is a rank-2 LoRA pilot on the final two layers' q_proj/v_proj. It keeps all base parameters frozen. It is not a full-weight trainer and is not the requested training path.
- The Expert 16 approval in `dataset_approval.json` is limited to at most 100 internal-research adapter steps on one exact synthetic corpus and tokenizer. It explicitly does **not** authorize base-model pretraining, commercial training, or public redistribution. It cannot be reused as approval for full-weight training.
- `reasoning_sft_candidate_v3` contains 24 training and 12 validation rows, but remains pending independent human review and rights confirmation; its manifest has internal and scale training disabled. It is not cleared for optimizer steps.
- The reviewed IndicCorpV2 candidate is also not approved: its registry entry records four unique phone/email-pattern rows requiring human review, no source-level provenance ledger, and unresolved exact corpus/tokenizer approvals.
- The legacy scheduled adapter-pilot workflow has been converted to a test/audit-only guard. It no longer has a six-hour schedule and it no longer restores adapter checkpoints or executes LoRA optimizer steps.

## GitHub runner constraints

- Repository visibility: public.
- Current target: GitHub-hosted standard `ubuntu-24.04` runners; no private/self-hosted runner or GPU runner is configured.
- GitHub currently lists standard public Linux runners as 4 vCPUs, 16 GB RAM and 14 GB SSD. Each non-slim hosted runner is a separate fresh VM; twenty jobs do not automatically share RAM or behave as one synchronous distributed-training cluster.
- GitHub-hosted job execution has a six-hour maximum. A long-running training cycle therefore needs explicit checkpoint persistence and verified resume across jobs.
- The existing `neurocore-federated-sft-round.yml` uses one isolated LoRA step per worker and aggregates LoRA adapters. It is not full dense distributed training.

## Required gates before full-weight training

1. A full-parameter trainer that deliberately unfreezes the Dhīr backbone, checks every intended parameter is trainable, and proves no adapter or Expert path is used.
2. A dataset specifically approved for full-base-weight training, with immutable train/validation manifests, independent quality review, rights/licensing, provenance, PII and consent review. The current adapter-only approval is insufficient.
3. A tested optimizer/memory strategy that fits the real runner resource envelope, including activations, gradients, optimizer state and checkpoint writes.
4. A real multi-worker protocol (or an explicitly justified single-worker mode), including immutable initialization, rendezvous/communication, update aggregation, divergence checks, deterministic data partitioning and checkpoint recovery.
5. A short, measured full-weight smoke update on a disposable copy of the existing checkpoint, followed by strict load/reload and held-out evaluation before any long-running cycle.

## Existing verified checkpoint

- Base: `zenteiq-ai/Dhir-2B`, immutable revision `7cbe444cd1e45e25197cfa0f683b2cb575858169`.
- Architecture: 28 decoder layers, hidden size 2048, vocabulary 131072.
- Imported checkpoint save/reload was previously verified with clean tensor loading and identical logits. This verifies import/inference integrity only, not training readiness.
- Keep the Dhīr-native checkpoint separate from the untrained `neurocore_edge/config.json` v0.3.2 reference architecture; their tensor layouts are not directly interchangeable.

## Source references

- [GitHub-hosted runner specifications](https://docs.github.com/en/actions/reference/runners/github-hosted-runners)
- [GitHub Actions job limits](https://docs.github.com/en/actions/reference/limits)
