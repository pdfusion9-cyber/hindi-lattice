# Dhīr teacher-to-dense NeuroCore bridge

## Why Dhīr-5B-A1.7B is the nearest structural donor

The public Dhīr technical report identifies a common 131,072-entry tokenizer and 28 decoder blocks across Dhīr-2B and Dhīr-5B. Their published architecture differences are material:

| Property | Dhīr-2B student | Dhīr-5B teacher |
|---|---:|---:|
| Hidden width | 2,048 | 2,560 |
| Query heads | 16 | 20 |
| KV heads | 8 | 5 |
| Head width | 128 | 128 |
| FFN | Dense SwiGLU, 8,192 | 12 MoE experts, 1,536 each |
| Expert routing | None | Top-2 |
| RoPE base | 1,000,000 | 10,000,000 |
| Embedding/output | Tied | Separate |

Both models were trained from independent random initializations. Therefore, the same tokenizer, layer count and head width do not make their learned hidden coordinates or raw weights interchangeable.

## Transfer decision

The bridge refuses raw cross-model tensor copies. It also refuses to:
- add teacher experts, routers, LoRA or adapters to NeuroCore;
- append a projection module to the final student architecture;
- average/concatenate expert weights and claim that this is equivalent to one dense MLP;
- claim that vocabulary identity proves embedding vectors are compatible.

When tokenizers match byte-for-byte by token ID and vocabulary string, the same input IDs can be used for paired teacher/student forwards. The 28 corresponding layers can then be calibrated one-to-one.

## Layerwise dense distillation

1. Resolve and pin an immutable teacher revision; verify the model license, tokenizer hash, config and every safetensors shard hash.
2. Prepare deduplicated calibration prompts and a held-out validation split. Both teacher and student receive the exact same Dhīr token IDs.
3. Run the frozen Dhīr-5B MoE teacher and the existing Dhīr-2B dense student. The teacher's own top-2 routing is used only inside its frozen forward pass.
4. For each of the 28 paired layers, capture teacher hidden states (2,560) and student hidden states (2,048). Each layer has a separate streaming ridge projector. Twenty CPU workers can accumulate sufficient statistics on disjoint prompt shards and merge them exactly.
5. Use those projectors only as training-time representation targets. They are not attached to the student checkpoint.
6. Train the existing Dhīr-2B dense parameters using a combined objective: next-token KL/logit loss plus projected hidden-state loss. Fit the single dense SwiGLU student FFN to the teacher's routed expert function through outputs, not by importing expert modules.
7. Evaluate on held-out Hindi, English, Indic, reasoning, mathematics and general-language checks. Save the original and candidate checkpoints separately; promote only after measured improvements.

## Activation projection mathematics

For each layer, let X be teacher activations and Y be student activations for exactly corresponding tokens. Fit P using

P = argmin_P ||XP-Y||_F^2 + lambda ||P||_F^2.

The reader stores only XTX, XTY, and validation statistics, so each runner can process a separate prompt shard without retaining complete activations. Merged statistics give the same ridge solution as a single combined pass. The held-out split is never included in fitting.

The projection is a calibration target map, not a NeuroCore layer and not an adapter. Only the original dense student parameters are trainable.

## Implementation status

dhir_dense_teacher_bridge.py provides:
- immutable revision checks;
- tokenizer ID-space fingerprinting;
- architecture mismatch and policy report;
- mergeable streaming ridge activation projectors;
- held-out projection error measurement.

The unit tests exercise the Dhīr-5B-to-2B decision and the Qwen4-to-Dhīr mismatch. This stage does not yet download Dhīr-5B weights, run teacher/student inference, or train/save a NeuroCore checkpoint. A source-specific, hash-reviewed MoE loader and pinned Dhīr-5B revision are prerequisites for that subsequent runtime stage.
