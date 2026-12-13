# Preliminary editorial audit — Human Values SFT candidate

**Status:** Model-assisted editorial scan only. This is not independent human review, legal approval, ethics-board approval, rights clearance or training authorization.

## Current candidate snapshot

- Training: 188 rows = 94 Hindi–English pairs.
- Validation: 46 rows = 23 Hindi–English pairs.
- Total: 234 rows / 117 bilingual scenarios.
- Original 188 training rows were not modified in this validation refresh.
- Validation was replaced with 23 newly authored scenarios across research integrity and reproducibility, participant consent, peer review, contributor credit, public procurement, archaeology and museum provenance, copyright, astronomy, wildlife corridors, research grants, scientific uncertainty, engineering safety and related domains.
- Exact prompt duplicates and cross-split exact prompt overlap are checked by the validator.
- Each bilingual pair has a scenario-family record; CI rejects missing/duplicate pair mapping and any train/validation family-ID collision.

## Important limitation: taxonomy is not human approval

Scenario-family IDs and labels were authored as an editorial classification. A zero ID collision is a mechanical property, not proof that two scenarios are semantically unrelated. A reviewer must inspect the actual prompts and responses, merge any families that are substantively the same, and confirm the validation holdout is suitable.

High-level values (truthfulness, fairness, consent, dignity, accountability) may intentionally recur across different domains. This is meant to test whether a principle transfers to an unfamiliar situation. The reviewer should identify overlap at the concrete-scenario level, not treat every recurring value as leakage.

## Preliminary quality observations

1. The new validation set is more domain-diverse than the previous set, which repeated several training themes too closely.
2. Hindi and English versions are separately authored translations intended to preserve the same decision problem. Qualified bilingual review is still required for naturalness, omissions, overstatement and terminology.
3. Legal and regulatory references are deliberately kept general. Review any eventual legal claims against current Indian law and the relevant jurisdiction.
4. Dhamma-inspired content elsewhere in the training set must remain attributed to Ambedkar's interpretation and must not prescribe religion or conversion.
5. The corpus consists of short single-turn examples. It may shape answer preferences but cannot, by itself, establish broad reasoning, factual competence or moral understanding.
6. Regex PII detection is limited and does not identify all names, addresses, sensitive narratives or indirect identifiers.

## CI and training state

The preceding audit-only commit passed CI Run #37. This validation refresh adds new scenario-family checks and tests; its own CI result must be checked before treating the new version as structurally verified.

- Training approval: denied pending review.
- Optimizer steps: 0.
- Model weights: unchanged.
- Tokenizer vocabulary: unchanged.
- Independent review: pending.
- Scenario-family semantic approval: pending.

## Required reviewer actions

Use `review_pairs.jsonl` and `scenario_families.json` to inspect all 117 pairs. Record accept/revise/reject decisions, Hindi/English equivalence, factuality, bias/safety, consent, privacy and source attribution. Reclassify or merge scenario families where situations materially overlap.

Do not approve training until qualified reviewers approve the exact dataset hashes, the scenario taxonomy, the intended use and all applicable rights.
