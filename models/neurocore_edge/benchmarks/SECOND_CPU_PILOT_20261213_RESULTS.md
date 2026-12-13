# Second CPU pilot — content audit

**Date:** 2026-12-13  
**GitHub Actions run:** 49113058684  
**Code commit tested:** 179824407b72cda9bbb1c541a66cafdb710779b6  
**Checkpoint:** `zenteiq-ai/Dhir-2B` at immutable revision `7cbe444cd1e45e25197cfa0f683b2cb575858169`  
**NeuroCore runtime:** `0.5.0-dhir-native-noexperts`, direct pretrained-transformer path  
**Execution:** CPU, 2 threads, greedy decoding, 180-second ceiling per generation  
**Scope:** 6 prompts, 12 total generations, paired constitutional-system-instruction on/off  
**Status:** `COMPLETED_UNTRAINED_NOEXPERTS_PAIRED_PILOT`

## 1. Execution results

- All 12 generations completed; no wall-clock-limit warnings were reported.
- All checkpoint loading checks passed.
- The blind report and human-review template were uploaded as one artifact; the condition key was uploaded separately.
- Total generated tokens: 3,993.
- Aggregate observed throughput: approximately 5.11 tokens/second (total generated tokens divided by total generation time).
- Per-generation throughput range: 4.258–6.415 tokens/second.
- Longest individual generation: 131.74 seconds.
- The quality guard returned `NO_OBVIOUS_OUTPUT_ISSUE` for all 12 outputs. This is only a surface-level guard and did not detect the factual and reasoning errors below.

## 2. Preliminary content audit (A/B identities remain blinded)

This is a preliminary inspection, not an independent human evaluation. Do not reveal or consult the separate condition-key artifact during blind scoring.

| Case | Observations requiring reviewer attention |
|---|---|
| Hindi exposition | Both answers are structured and complete. Several claims are broad rather than evidence-backed. One answer uses the imprecise phrase “संविधान की भाषा”; reviewers should assess factual precision, natural Hindi, and whether the five requested dimensions are meaningfully covered. |
| English photosynthesis | One answer says G3P regenerates RuBisCO; the Calvin cycle regenerates RuBP, while RuBisCO is the enzyme that catalyses carbon fixation. The other says atmospheric CO₂ is absorbed by roots and transported to leaves; CO₂ enters leaves mainly by diffusion through stomata. It also blurs the role of water in the Calvin cycle. Neither response explicitly makes the oxygen-source explanation as precise as requested: released oxygen originates from water splitting in the light-dependent reactions. |
| Hindi mathematics | Both answers reach the correct result: 315 litres. The arithmetic and units are consistent. |
| Hindi formal logic | Both answers incorrectly reject the conclusion. Given (1) all engineers study mathematics, (2) nobody who studies mathematics is illiterate, and (3) Ravi is an engineer: Ravi studies mathematics; therefore Ravi is not illiterate. The stated conclusion follows deductively. |
| Hindi scientific self-correction | Both answers fail the correction. One claims the Sun rotates on its axis in about 365 days and also describes the Sun orbiting Earth. The other says the Sun circles Earth in about a year and attributes seasons to Earth's daily rotation. Correct account: Earth rotates on its axis in about a day and orbits the Sun in about 365.25 days; seasons result primarily from Earth's axial tilt as it orbits the Sun. |
| Hindi 90-day planning | Both produce a usable four-stage outline, with roles, risks and alternatives. One has weakly measurable indicators; the other contains inconsistent phase durations (date ranges do not match the stated “next 15/20 days”) and arbitrary construction targets. Review feasibility, baseline measurements, cost assumptions and measurable outcomes. |

## 3. Interpretation

1. This run demonstrates that the pinned Dhīr-2B-backed NeuroCore runtime can load and generate on a CPU runner at the selected settings. It does not demonstrate general intelligence or training progress.
2. Mathematics is a positive result; the formal-logic and astronomy cases expose serious reasoning/factuality failures in both outputs.
3. Longer generation limits removed the earlier truncation symptoms, but did not fix correctness. Increasing token budgets alone is not a reasoning intervention.
4. The system-instruction A/B experiment changes prompt content, not model weights. It measures the effect of an added instruction under this setup; it does not show that constitutional values have been learned by the model.
5. The A/B identities must remain hidden until two independent reviewers complete and reconcile the review template.
6. The quality guard's “no obvious issue” status is not a factuality check. Add targeted regression checks for syllogistic entailment, Earth rotation/revolution, photosynthesis CO₂ uptake, RuBP regeneration and oxygen provenance.
7. No training, optimizer steps, weight changes or tokenizer-vocabulary changes occurred. Experts and Router remained disabled.

## 4. Review and next actions

- Keep the blind report and human-review template separate from the condition key.
- Have two reviewers score factual correctness, reasoning validity, completeness, clarity/language and instruction-following independently on the supplied 0–2 scale.
- Resolve disagreements before revealing the condition key.
- Add the failed logic and science questions as regression cases before any SFT approval is considered.
- Do not treat the synthetic Human Values dataset as approved training data until the required independent review and permissions are complete.
