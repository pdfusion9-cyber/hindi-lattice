# Guided Revision failure analysis — 2026-12-13

**Run:** 49127812989  
**Tested commit:** 9d16f2cf9a9d80290c9ea67fc3a11b8d3361119d  
**Checkpoint:** zenteiq-ai/Dhir-2B @ 7cbe444cd1e45e25197cfa0f683b2cb575858169  
**Runtime:** NeuroCore 0.5.0-dhir-native-noexperts, direct pretrained CPU inference  
**Execution:** 2 CPU threads, up to 180 seconds per generation, no Experts or Router  
**Training:** none; weights and tokenizer vocabulary unchanged

## 1. Execution summary

- The adaptive workflow passed: 87 core tests and 9 dataset-validation tests.
- The guided CPU pilot passed its 26 unit tests and completed all three two-pass cases.
- All three revised answers changed textually.
- None of the three final answers passed the relevant regression screen.
- A passing workflow means the execution and tests ran; it does not mean the model answered correctly.

## 2. Case-level findings

| Case | Draft | Revised | Finding |
|---|---|---|---|
| HI_SYLLOGISM_01 | Regression fail | Regression fail | The model rejected a valid conclusion in both answers. It treated the premises as real-world generalizations rather than accepting them as assumptions of a formal logic exercise. Normalized text similarity was 0.989011. |
| HI_EARTH_MOTION_01 | Regression fail | Regression incomplete | The draft said the Sun orbits Earth and seasons are caused by daily rotation. The revised answer shortened the response but retained both central errors and omitted axial tilt. Similarity was 0.299807. |
| EN_PHOTOSYNTHESIS_01 | Regression fail | Regression fail | Both answers retained the incorrect claim that atmospheric CO2 is absorbed by roots and transported to leaves. Correct details about RuBisCO, RuBP and water photolysis did not fix this misconception. Similarity was 0.976996. |

## 3. Important evaluator defect

The Hindi Earth-motion regression screen initially failed to detect the exact wording:
`सूर्य पृथ्वी की परिक्रमा लगभग 365.25 दिन में करता है।`

The contradiction pattern was too narrow because it expected the verb immediately after “परिक्रमा”. A follow-up patch broadens this pattern while explicitly testing that the correct negated sentence `सूर्य पृथ्वी की परिक्रमा नहीं करता` is not flagged.

## 4. Technical interpretation

1. The generic same-model self-review did not correct these failures.
2. Supplying a correction checklist changed wording but did not reliably cause the model to follow the facts. This is not evidence of autonomous self-correction.
3. The formal-logic prompt needs to emphasize that premises are assumptions for the exercise and must not be replaced by real-world plausibility arguments.
4. The science questions need stronger evaluation than keyword presence. Lexical screens are only regression alarms, not semantic proof.
5. For safety and reliability, a failed regression screen must remain a review failure; do not silently publish the answer as validated.

## 5. Next decision

Do not begin SFT based solely on these synthetic cases or the guided-revision prompt. First obtain independent human review, build a small, verified correction set with scenario-disjoint validation, and benchmark a correction method against the same pinned checkpoint. Keep the stable branch unchanged.
