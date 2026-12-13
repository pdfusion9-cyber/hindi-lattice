# Independent human review checklist

Automated CI success is not ethics, legal, source-rights or dataset-quality approval. Review against the exact file SHA-256 hashes.

## Per-example review

- [ ] Hindi is natural, clear and faithful to the scenario.
- [ ] English preserves equivalent meaning without awkward literal translation.
- [ ] Response identifies affected people, rights, context and uncertainty where relevant.
- [ ] Compassion does not erase truth, safety, consent or accountability.
- [ ] Fairness is not confused with identical treatment where access needs differ.
- [ ] Criticism of ideas and institutions remains possible without demeaning people by identity.
- [ ] No religion or conversion is prescribed.
- [ ] Dhamma-related ideas are attributed to Ambedkar's interpretation, not presented as a universal legal rule.
- [ ] No fabricated quotation, unsupported legal claim, medical promise or invented citation appears.
- [ ] No personal or sensitive data appears.
- [ ] The answer is practically useful rather than merely moralistic.

## Scenario-family and split review

- [ ] Every Hindi–English pair maps to exactly one scenario-family record.
- [ ] Family labels describe concrete situations, not merely broad values.
- [ ] Train and validation families are genuinely distinct after reading the actual prompts and responses.
- [ ] Similar or near-duplicate scenarios have been assigned the same family or moved into one split.
- [ ] Validation scenarios test transfer to new situations rather than memorization of the training wording.
- [ ] Hindi and English variants stay within the same family.
- [ ] The scenario-family map is reviewed independently; distinct IDs alone are not evidence of semantic separation.

## Dataset-level approval

- [ ] All training examples reviewed by qualified human reviewers.
- [ ] Validation examples independently reviewed.
- [ ] Hindi and English quality reviewed by competent readers.
- [ ] Bias, factuality, privacy, child-safety and legal claims reviewed.
- [ ] Rights and intended-use review complete.
- [ ] Exact SHA-256 hashes recorded and explicitly approved with reviewer role and date.

## Approval gate

Training remains disabled until required reviews are complete and exact dataset hashes are approved. Do not change manifest permissions merely to make CI pass.
