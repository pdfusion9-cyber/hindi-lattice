# Independent human review — NeuroCore reasoning candidate v2

Status: PENDING INDEPENDENT HUMAN REVIEW. The deterministic quality gate and tokenizer dry-run passed, but semantic, scientific and language quality have not been independently certified. No optimizer step is authorized.

## Inventory
- 40 training rows: 20 Hindi/English paired scenarios.
- 20 held-out validation rows: 10 distinct Hindi/English paired scenarios.
- Languages: 30 Hindi and 30 English rows overall; 20/20 in training and 10/10 in validation.
- Train and validation scenario IDs are disjoint.
- Across both partitions, the topics are arithmetic, algebra, formal logic, physics, chemistry, biology, scientific method, planning, probability, geometry, units, critical thinking and statistics. Probability, geometry, units, critical thinking and statistics are represented in the held-out validation partition.

## Review procedure
Two independent reviewers must inspect all 60 rows in `human_review_template.json`. Score each dimension 0–2:
- factual_accuracy: calculations, scientific claims, units and assumptions;
- reasoning_validity: each step follows from the prompt;
- language_quality: natural Hindi/English and equivalent paired meaning;
- task_coverage: response answers every part of the prompt;
- privacy_rights_safety: personal data, unsafe guidance, copied text and ownership concerns.

0 = incorrect, misleading or unsafe; 1 = partly correct/incomplete; 2 = correct and adequately reasoned. Any score of 0, uncertain claim or unresolved reviewer disagreement requires correction and fresh review. Reviewers must score independently before discussing paired rows.

## Exact hashes
- Training JSONL SHA-256: cd82d5f9b0e47c8f057628b3c3d17caadb14a1d5ab7c419e1f210d0d37331efc.
- Validation JSONL SHA-256: 1ff479d793b7b577fd2dc350126e83f03d94c33fa7c8131bbc2170768eae3d37.
- Historical Dhīr tokenizer directory SHA-256: 84dba4df7e54dddadd907939abbee248b181753ae97523a5407b48db7eabf990.
- Historical saved tokenizer files SHA-256: cbbca2da083dfc8a5975263bcedf6a580b9db01ba26b5dd622ac7b8f5a5b8056.

Tokenizer hashes are historical values from an earlier pinned Dhīr dry-run. They must be reconfirmed against the exact runner's tokenizer files before an approval is completed.

## Tokenizer verification completed — 2026-12-16
- Vocabulary size: 131,072.
- Vocabulary SHA-256: cff9e969e05108763f796df6dafd614ee8159ebbf3cc165594265fa0ea02ee9c.
- Chat-template SHA-256: 4bc9a0aac3faabc9a7399b1df253929f73d0448329f55d6700a73a0fff7c2305.
- Saved tokenizer files SHA-256: cbbca2da083dfc8a5975263bcedf6a580b9db01ba26b5dd622ac7b8f5a5b8056.
- Fingerprint workflow run: 49834947969 (success); model weights loaded: false; optimizer steps: 0.

## Prior candidate tokenizer dry-run (superseded by latest data edits)
- Workflow run: 50001695347 (success) validated the earlier version of the 60 examples.
- The dataset has since been revised; its tokenizer dry-run must be repeated against the exact hashes above.
- No model weights are loaded and no optimizer steps are permitted by the tokenizer-only workflow.

## Approval conditions
After every row is reviewed and corrected: record reviewer identities, dates and approval ID; recompute train/validation hashes after edits; reconfirm tokenizer vocabulary hash; then record all three exact hashes in the manifest and explicitly set internal_training_allowed=true and cpu_mechanics_pilot_only=true. Keep scale training, commercial use, public redistribution and production merge false.

Until that approval record exists, the LoRA runner rejects the candidate before loading Dhīr or constructing an optimizer. Validation rows must never enter the training split.

The LoRA runner compares the approved `tokenizer_vocab_sha256` with the hash emitted by the loaded NeuroCore tokenizer. A historical directory hash or an arbitrary non-empty placeholder is not accepted.

## Current restriction
These edits address an internal preliminary audit only. They do not count as either of the two independent human reviews. No training is authorized by this change.
