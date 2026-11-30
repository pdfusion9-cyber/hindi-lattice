# Dhīr-2B Expert 16 independent-test protocol

## Purpose

The four-row Expert 16 checkpoint-selection validation split is not an independent final test. This protocol creates a separate, read-only evaluation path. It does not authorize training, optimizer steps, commercial use, or public redistribution.

## Required inputs

1. A separately authored and reviewed JSONL test corpus with structured \`prompt\` and \`response\` fields.
2. An owner-attested approval manifest based on \`independent_test_approval.template.json\`. It must bind the exact test file with SHA-256, an immutable dataset revision, approval ID, reviewer, review date, and \`internal_research_only\` scope.
3. The exact approved Expert 16 training corpus (SHA-256 pinned in the evaluator).
4. The checkpoint-selection validation corpus, kept separate from the final test corpus.
5. A trained Expert 16 adapter checkpoint with matching base-model, architecture, corpus, tokenizer, and checkpoint provenance.

The evaluator fails closed if the approval manifest is missing or incomplete, its SHA-256 differs, the training corpus hash is unexpected, the trained adapter is unavailable, or normalized prompts overlap between train, checkpoint-selection validation, and final test.

## Recommended review coverage

Create a balanced, separately authored set covering Hindi, English, and Hinglish. Include self-correction, arithmetic/unit checking, evidence and uncertainty calibration, contradictory premises, instruction-following boundaries, and safe refusal cases. Include both cases where the prior answer is correct and cases where it is wrong, so the model is not rewarded for changing every answer. Have a human reviewer check every item and its reference answer before setting the approval manifest to approved.

A practical first evaluation batch is 100–200 examples, with the final count set by review capacity. This is a recommendation, not an existing approval or dataset.

## Invocation

From \`models/neurocore_edge\`, run:

\`\`\`bash
python evaluate_dhir2b_expert.py \\
  --model-dir /path/to/verified-base-model \\
  --validation-data /private/path/independent_test.jsonl \\
  --evaluation-role independent_test \\
  --independent-test-approval /private/path/independent_test_approval.json \\
  --training-data-for-leak-check synthetic_sft/expert16_self_correction_train.jsonl \\
  --checkpoint-selection-validation-data synthetic_sft/expert16_self_correction_validation.jsonl \\
  --expert-checkpoint /private/path/expert16-adapter.pt \\
  --output /private/path/independent-test-report.json
\`\`\`

Use private paths for the dataset, approval manifest, checkpoint, and report. Never upload raw prompts, reference answers, base weights, adapter weights, or private test data to this public repository or public Actions artifacts.

## Limits

The overlap check detects exact prompts after Unicode NFKC normalization, case-folding, and whitespace normalization. It cannot detect paraphrase leakage, shared source passages, near-duplicates, contamination from pretraining, or semantic overlap. Loss is a token-prediction diagnostic, not a substitute for blinded human scoring of factual correctness, instruction adherence, calibration, and safety.

No independent corpus or approval is included in this change. No training was run. The previous Run #5 adapter was not retained, so an independent evaluation of that trained adapter cannot proceed unless a valid private checkpoint is recovered; do not assume it can be recovered from the old public report.
