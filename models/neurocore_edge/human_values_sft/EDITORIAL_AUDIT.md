# Preliminary editorial audit — Human Values SFT candidate

**Status:** Model-assisted preliminary scan only. This is not independent human review, legal approval, source-holder approval, or training authorization.

## Snapshot

- Training rows: 188 = 94 Hindi–English scenarios.
- Validation rows: 44 = 22 Hindi–English scenarios.
- All bilingual pairs are stored in Hindi-then-English order.
- Pair-level script alignment checks: passed for all 116 scenarios.
- Exact normalized prompt duplicates within each split: 0.
- Exact normalized prompt overlap between splits: 0.
- Configured PII-pattern matches: 0 (limited to phone, email, Aadhaar-like and PAN-like patterns).
- CI Run #36: success — 67 core tests and 6 candidate-validator tests passed.
- Training permission: denied; optimizer steps: 0; weights and tokenizer unchanged.

## Editorial observations

1. **Useful scope:** The corpus includes dignity, anti-discrimination, liberty of conscience, disability access, privacy, accountability, nonviolence, emotional sensitivity, environmental fairness and AI truthfulness.
2. **Language:** Hindi and English pairs have matching scripts and broadly parallel intent in a preliminary scan. A qualified Hindi/English reviewer must still check idiom, terminology, omissions and whether the English response overstates or weakens the Hindi response.
3. **Legal caution:** Responses often use general principles. Review all statements about protest, public services, labour, child protection, privacy and institutional processes against current Indian law before presenting them as legal guidance. Keep jurisdictional caveats.
4. **Dhamma attribution:** Dhamma-inspired examples should remain clearly attributed to Ambedkar's interpretation and should not be framed as a demand that users adopt a religion or as a complete account of every Buddhist tradition.
5. **Limited training signal:** Each example is a short, single-turn answer. The set may teach response preferences and safety patterns; by itself it cannot establish improved reasoning, factual knowledge or broad human understanding.
6. **PII scope:** Regex checks do not detect all names, addresses, sensitive narratives, indirect identifiers or re-identification risks. Human review is still needed.

## Validation-set limitation

Different prompts do not automatically mean independent scenarios. Potential scenario-family overlap was identified between training and validation in these areas:

- Water allocation, drought response and relief prioritization.
- Privacy, personal information and data disclosure.
- AI uncertainty, error correction and misinformation.
- Caste/equality and discriminatory access to services.
- Religious freedom, criticism and pluralism.
- Institutional accountability and complaint handling.

For this reason, the current validation split is a **development set**, not an approved final holdout. Before final A/B evaluation, assign scenario-family IDs and reserve complete, non-overlapping families for validation. Do not rely only on exact prompt-string deduplication.

## Reviewer workflow

Use `review_pairs.jsonl` to review each bilingual scenario. Record:
- naturalness and semantic equivalence of both languages;
- factual, constitutional and Dhamma attribution accuracy;
- bias, safety, privacy and usefulness;
- accept / revise / reject decision and concrete correction notes.

The review status remains pending until qualified reviewers record decisions against the exact dataset hashes. SFT must remain disabled until the exact reviewed files are approved.

## Exact dataset hashes from CI Run #36

- train.jsonl SHA-256: `40228b52bd0a5527c89d07c21c8250c17144e1bd7b5c86bd40cee25d04a6c053`
- validation.jsonl SHA-256: `dafd4a74edd29f48b94f14e0a9e0ed7e17163b66cca19e505f1afb578632b113`
- manifest.json SHA-256 at Run #36: `80ead017c948b249114ac743619fe38c3bbcba67f74cc62f485a83c9a60bf8e6`

The manifest hash will change when this audit record is committed. Dataset file hashes above refer to the exact corpus content tested by Run #36.
