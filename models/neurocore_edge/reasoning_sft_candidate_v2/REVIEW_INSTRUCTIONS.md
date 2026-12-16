# Independent human review — NeuroCore reasoning candidate v2

Status: PENDING INDEPENDENT HUMAN REVIEW. The deterministic quality gate passed, but semantic, scientific and language quality have not been independently certified. No optimizer step is authorized.

## Inventory
- 40 training rows: 20 Hindi/English paired scenarios.
- 20 held-out validation rows: 10 distinct Hindi/English paired scenarios.
- Train and validation scenario IDs are disjoint.
- Topics: arithmetic, algebra, formal logic, physics, chemistry, biology, scientific method and planning.

## Review procedure
Two independent reviewers must inspect all 60 rows in human_review_template.json. Score each dimension 0–2:
- factual_accuracy: calculations, science, units and assumptions;
- reasoning_validity: each step follows from the prompt;
- language_quality: natural Hindi/English and equivalent paired meaning;
- task_coverage: response answers every part;
- privacy_rights_safety: personal data, unsafe guidance, copied text and ownership concerns.

0 = incorrect, misleading or unsafe; 1 = partly correct/incomplete; 2 = correct and adequately reasoned. Any score of 0, uncertain claim or unresolved reviewer disagreement requires correction and fresh review. Reviewers must score independently before discussing paired rows.

## Exact hashes recorded by deterministic CI
- training JSONL SHA-256: e70ab9f5419abf522fb4ec6d6c3ad5487187a8580247a4784eaff5252dea055b
- validation JSONL SHA-256: 2ddaa6d9186ea1208f0da36b7cede65477c4cfe179e097d5b086b6e7463ff61f
- historical Dhīr tokenizer directory SHA-256: 84dba4df7e54dddadd907939abbee248b181753ae97523a5407b48db7eabf990
- historical saved tokenizer files SHA-256: cbbca2da083dfc8a5975263bcedf6a580b9db01ba26b5dd622ac7b8f5a5b8056

Tokenizer hashes are historical values from an earlier pinned Dhīr dry-run. They must be reconfirmed against the exact runner's tokenizer files before an approval is completed.

## Approval conditions
After every row is reviewed and corrected: record reviewer identities, dates and approval ID; recompute train/validation hashes after edits; reconfirm tokenizer hash; then record all three exact hashes in the manifest and explicitly set internal_training_allowed=true and cpu_mechanics_pilot_only=true. Keep scale training, commercial use, public redistribution and production merge false.

Until that approval record exists, the LoRA runner rejects the candidate before loading Dhīr or constructing an optimizer. Validation rows must never enter the training split.

The LoRA runner compares the approved `tokenizer_vocab_sha256` with the hash emitted by the loaded NeuroCore tokenizer. A non-empty placeholder or historical directory hash is not accepted.
