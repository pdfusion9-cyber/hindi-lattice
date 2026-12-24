# Kimi K3.1 Pro teacher permission gate

## Decision

The Kimi OpenPlatform API Terms of Service (last updated July 30, 2026) say that, without authorization, customers must not use the API to develop, serve, or create models that may compete with Moonshot AI services. The intended NeuroCore student-distillation use therefore requires written Moonshot authorization before any Kimi API generation is used for training.

Official references:
- API Terms: https://platform.kimi.ai/docs/agreement/modeluse
- API Quickstart and model ID: https://platform.kimi.ai/docs/get-your-api-key
- Kimi K3.1 Pro model card and separate model-weight license: https://huggingface.co/moonshotai/Kimi-K3.1-Pro

The model-weight license and the hosted API terms are different instruments. A permissive provision in the model-weight license must not be treated as overriding API Terms for hosted API calls.

## Fail-closed implementation

- \`teacher_distillation_authorization.py\` validates an explicit written permission record.
- \`kimi_distillation_authorization.template.json\` is intentionally \`pending\` and grants nothing.
- The grant must identify the exact provider/model/API, expressly cover distilling a separate NeuroCore student, carry evidence reference + SHA-256, and include effective/expiry dates.
- Distribution of the resulting student model is a separate permission bit. It is required before shipping a NeuroCore APK to third parties.
- \`MOONSHOT_API_KEY\` is checked only after the written grant passes. The secret is never printed, returned, hashed, or committed.
- The permission module makes zero network requests and does not generate teacher responses.

## Training design after permission

Once the exact written scope has been approved, the intended pipeline is:
1. Use Kimi K3.1 Pro at a pinned model/API identifier with \`reasoning_effort=max\`.
2. Store only final answers and concise, user-facing solution summaries. Do not collect hidden \`reasoning_content\`.
3. Keep source prompt IDs, model ID, usage metadata, teacher response hash, and review status for provenance.
4. Validate arithmetic with deterministic code, code tasks with tests, and factual claims against trustworthy sources. Kimi output alone is not ground truth.
5. Split by scenario before generation/review so paraphrases cannot leak across training and validation.
6. Require independent human review of the exact dataset hashes before a training run.
7. Train the student's own dense weights using the approved NeuroCore trainer; keep the base checkpoint immutable and save a separate resumable candidate.
8. Compare against the unmodified baseline on held-out Hindi, English, Indic, math, logic, science, code, and self-correction tasks before promotion.

## Important project boundary

The current repository has training mechanics and a bounded full-weight Dhīr/NeuroCore trainer, but a green unit test is not a Kimi API run and is not proof of any trained checkpoint. No Kimi request, dataset generation, optimizer step, or model-weight change is performed by this permission-gate feature.
