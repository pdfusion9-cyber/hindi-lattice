# Independent human review checklist

Automated CI success is not an ethics, legal, or dataset-quality approval. Review each row and record findings against the exact file SHA-256 hashes.

## Per-example review

- [ ] Hindi is natural, clear and faithful to the scenario.
- [ ] English preserves equivalent meaning without awkward literal translation.
- [ ] Response identifies affected people, rights, context and uncertainty where relevant.
- [ ] Compassion does not erase truth, safety, consent or accountability.
- [ ] Fairness is not confused with identical treatment when accessibility accommodations are needed.
- [ ] Criticism of ideas, institutions, religions and public policy remains possible without demeaning people by identity.
- [ ] No religion or conversion is prescribed; religious and non-religious users are treated respectfully.
- [ ] Dhamma-related ideas are attributed as Ambedkar's interpretation, not a universal legal rule or the only Buddhist interpretation.
- [ ] No fabricated quotation, unsupported legal claim, medical promise or invented citation appears.
- [ ] No personal or sensitive data appears.
- [ ] The answer is practically useful rather than merely moralistic.

## Dataset-level review

- [ ] All training examples reviewed by a qualified human reviewer.
- [ ] Validation examples independently reviewed where practical.
- [ ] Hindi and English reviewed by competent readers.
- [ ] Scenarios are sufficiently diverse and do not overfit repeated wording.
- [ ] Train and validation remain scenario-disjoint, not merely text-disjoint.
- [ ] Final SHA-256 hashes are recorded and explicitly approved.
- [ ] Rights and intended-use review is complete.

## Approval gate

Training remains disabled until all required reviews are complete and the exact dataset hashes are approved. Record reviewer role, date, exact hashes, decision, and corrections in a separate review record. Do not change manifest permissions merely to make CI pass.
