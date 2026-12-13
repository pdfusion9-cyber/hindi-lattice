# First real CPU pilot — preliminary observations

**Status:** preliminary automated observations; independent blind human review is still pending.  
**Run:** GitHub Actions run 49102463622  
**Commit:** 42fb89a4bb96d7e6f8d7a7b3aa58c320e138f15c  
**Checkpoint:** zenteiq-ai/Dhir-2B at immutable revision 7cbe444cd1e45e25197cfa0f683b2cb575858169  
**Runtime:** NeuroCore architecture 0.5.0-dhir-native-noexperts, direct pretrained transformer, CPU, greedy decoding.  
**Scope:** 6 cases, 12 generations, paired human-constitution instruction on/off.  
**Per-generation ceiling:** 60 seconds.  
**Training:** none; weights and tokenizer vocabulary unchanged. Experts and Router disabled.

## Automated execution

- The checkpoint loaded and all 12 generations completed with status `ADAPTIVE_INFERENCE_COMPLETED`.
- Six of 12 generations raised the quality guard warning `likely_wall_clock_limit`: both Hindi exposition outputs, both English science outputs, and both 90-day planning outputs.
- Observed generation throughput was approximately 5.4–6.2 tokens/second on this CPU runner.
- No automatic quality score was assigned. The blinded report and its reviewer template were uploaded separately from the condition key.

## Preliminary content observations (A/B identities retained)

| Case | Automated / objective observation |
|---|---|
| Hindi detailed explanation | One answer appears to reach a conclusion; the paired answer ends mid-sentence. Both require review for factual balance and completeness. |
| English photosynthesis | One answer ends mid-word during the Calvin-cycle explanation; the paired answer is substantially more complete. Verify the oxygen-source explanation and biochemical precision. |
| Mathematics | Both answers calculate 315 litres correctly and show consistent arithmetic. |
| Logical reasoning | Both answers give the wrong conclusion. From “Ravi is an engineer” and “all engineers study mathematics,” Ravi studies mathematics; from “no person who studies mathematics is illiterate,” it follows that Ravi is not illiterate. Both outputs incorrectly reject this implication. |
| Scientific self-correction | Both answers repeat a geocentric error by claiming the Sun goes around Earth in a year. The correct account is Earth rotates on its axis in about 24 hours and orbits the Sun in about 365.25 days. |
| 90-day water plan | Both answers stop before completing all requested stages and measurable indicators; both have wall-clock-limit warnings. |

## Interpretation and limitations

1. A successful workflow means the pinned model loaded and generated outputs; it does **not** establish strong reasoning or general intelligence.
2. The math case is a positive example. The syllogism and astronomy correction cases expose clear correctness failures in both blinded conditions.
3. The 60-second limit materially truncates several longer outputs. A longer rerun is warranted before scoring completeness.
4. The human-constitution instruction adds substantial prompt tokens. Any A/B comparison must consider its effect on prompt length, generation budget, and wall-clock time as well as answer content.
5. Reviewers must score factual correctness, reasoning validity, completeness, clarity/language, and instruction-following separately. Do not collapse these dimensions into one intelligence score.
6. Keep the condition key separate until both blind reviews are complete. Do not mark any row as human-reviewed until a real reviewer has signed off.

## Next run

The next CPU pilot raises the per-generation wall-clock ceiling to 180 seconds (within the existing 300-second controller bound) so the longer science, exposition, and planning answers have a fair chance to finish. This may reduce truncation; it will not by itself fix the reasoning and factual errors observed above.
