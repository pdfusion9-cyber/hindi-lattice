# NeuroCore reasoning SFT candidate v2 — quality audit

Status: **PENDING INDEPENDENT HUMAN REVIEW — NO OPTIMIZER STEPS AUTHORIZED**

## Candidate inventory
- 40 training rows: 20 Hindi/English paired scenarios.
- 20 held-out validation rows: 10 Hindi/English paired scenarios.
- 10 training task families? The validator reports the exact distribution on every run.
- Topics include multi-step arithmetic, algebra, formal logic, physics, chemistry, biology, scientific method, planning, probability, geometry, units, critical thinking and statistics.

## Checks implemented
- Strict JSONL schema and exact inventory checks.
- Hindi/English pair integrity per scenario.
- Train/validation scenario disjointness.
- Prompt and ID uniqueness.
- Required-answer-point presence in each response.
- Basic Devanagari language sanity checks.
- Pattern scan for common email, Indian phone, Aadhaar-like and PAN-like strings.
- Minimum reasoning-response length.
- Dataset language and task-family balance.
- Exact SHA-256 for train and validation files.

## Limits and required human review
These checks establish internal consistency, not factual truth. The examples are repository-authored synthetic material and have not been independently reviewed by subject-matter experts or a separate Hindi editor. A pattern scan is not a complete privacy audit. Reviewers must check every row for correctness, ambiguity, natural Hindi/English equivalence, pedagogical soundness, overlap, bias and rights/ownership. The exact training, validation and Dhīr tokenizer hashes must be approved before any optimizer step.

## Training guard
The manifest explicitly sets `internal_training_allowed=false` and `requires_independent_review_before_optimizer_steps=true`. The LoRA runner will reject the candidate before loading Dhīr or creating an optimizer unless a reviewer records an approval ID, reviewer identity, date, and exact train/validation/tokenizer hashes in the manifest. More than four steps additionally require explicit internal-training permission. Commercial use, public redistribution, canonical merge and scale training remain denied.

## 20-step sampling design
Once approved, the runner will sample unique paired scenarios across task families, alternate languages, and never load validation rows into the optimizer. It will record exact row IDs, scenario IDs, seed, language counts, training loss, validation loss, step timing, peak RSS, and adapter SHA-256.
