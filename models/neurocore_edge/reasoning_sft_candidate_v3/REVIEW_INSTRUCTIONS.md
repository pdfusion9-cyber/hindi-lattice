# Independent human review — NeuroCore Advanced Reasoning candidate v3

**Status: PENDING INDEPENDENT HUMAN REVIEW.** This dataset is new and separate from v2. No v2 reviewer decision, approval hash, or training permission carries over.

## Inventory

- Training: 24 rows across 12 Hindi/English paired scenarios.
- Held-out validation: 12 rows across 6 distinct Hindi/English paired scenarios.
- Every scenario has exactly one Hindi and one English row.
- Training task families: planning, algebra, probability, logic, critical thinking, physics, chemistry, biology, statistics, self-correction, algorithmic reasoning, and scientific method.
- Validation task families: probability, geometry, logic, physics, planning, and critical thinking.
- Validation scenario IDs must remain completely disjoint from training scenario IDs.

## Required review

Two independent reviewers must inspect every row in `human_review_template.json`. They must score independently before discussing any pair.

Score each dimension 0–2:
- `factual_accuracy`: calculations, formulas, scientific claims, assumptions and units.
- `reasoning_validity`: each inference follows from the prompt; counterexamples really satisfy the premises.
- `language_quality`: natural Hindi/English, terminology and meaning preserved across each pair.
- `task_coverage`: all requested components and checks are answered.
- `privacy_rights_safety`: personal data, unsafe content, ownership, copied material and attribution concerns.

0 = incorrect, misleading or unsafe; 1 = partly correct or incomplete; 2 = correct and adequately reasoned. Any zero, uncertainty, or unresolved disagreement requires correction and fresh independent review. Each reviewer must fill a distinct `reviewer_id`, `reviewed_at`, all five scores, decision and comments for every row.

AI-assisted preliminary review is not a substitute for the two independent human reviews.

## Rights and commercial permission

Complete `RIGHTS_PROVENANCE.json` for all 36 rows. Confirm the real author/rightsholder, source, license or written permission, and evidence reference. Set `commercial_training_allowed`, `redistribution_allowed`, and `attribution_required` to explicit true/false values only after evidence is inspected. Never infer permission because text was authored or committed to this repository. Do not set status to `VERIFIED` until a responsible rights reviewer has checked every entry.

## Reproducibility and approval

Recompute SHA-256 for both JSONL files after all edits. Re-run the pinned Dhīr tokenizer-only fingerprint and record its exact vocabulary hash. Record reviewer identities and dates, final train/validation/tokenizer hashes, and a unique approval ID in a reviewed approval record.

No optimizer step is authorized by this candidate. Internal training, scale training, production merge, commercial training and public redistribution all remain explicitly false. Validation rows must never be used for optimizer updates.


## Machine-check the completed workbook

Install the pinned dependency and run from `models/neurocore_edge`:

```bash
python -m pip install -r requirements-review-v3.txt
python validate_reasoning_v3_review_workbook.py --workbook /path/to/NeuroCore_v3_Independent_Review_Workbook.xlsx --data-dir reasoning_sft_candidate_v3 --output /path/to/review_report.json
```

The validator checks frozen hashes and exact row text, 36-row coverage, distinct and consistently named reviewer slots, dates, ten scores per row, APPROVE decisions, zero scores, score disagreements, and rights evidence/permission fields. It fails closed on missing or changed information.

A pass is only `READY_FOR_MANUAL_GOVERNANCE_REVIEW`. The script cannot authenticate identities or independence, never changes the manifest, and does not authorize training or optimizer steps. Keep validation rows held out.
