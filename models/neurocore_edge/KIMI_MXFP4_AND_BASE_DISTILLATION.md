# Kimi MXFP4 decoding and full NeuroCore base distillation bridge

## Decoder format contract

This implementation decodes only explicitly named routed-expert `.weight_packed` and paired `.weight_scale` tensors. It validates the pinned Kimi config quantization group (`compressed-tensors`, `mxfp4-pack-quantized`, 4-bit E2M1, group size 32, U8 E8M0 scale storage). Packed byte nibble order is low then high; E2M1 magnitude codes are 0, 0.5, 1, 1.5, 2, 3, 4, 6, with sign bit 3. E8M0 scale is `2**(code-127)`; reserved code 255 is rejected rather than silently treated as a numeric scale. Decoded output is streamed row-by-row as little-endian float32 and guarded by a 2 GiB default output cap.

The decoder is a tensor inspection/export utility. It does not turn the output into compatible Dhīr/NeuroCore weights. Source config and key pairing must be verified against the exact pinned checkpoint before decoding large tensors.

## Kimi teacher → NeuroCore native base

`kimi_base_teacher.py` provides a local-only frozen Kimi teacher adapter and connects it to the existing `TeacherToStudentBaseDistiller`. It trains the full existing NeuroCore student (not a new external expert) on teacher-generated sequences, using the student's own tokenizer and causal next-token labels. Teacher parameters are frozen; NeuroCore native parameters are trainable. The result is a provisional checkpoint, not an automatically promoted release.

The adapter deliberately does not auto-download. It requires the full local snapshot, immutable revision, license acceptance flag, and explicit remote-code review flag. Model loading may require substantial memory/GPU/accelerator capacity. Do not assume a standard GitHub runner or phone can load the full 2.8T teacher.

## Commands

Decode a selected pair:

```bash
python models/neurocore_edge/kimi_mxfp4_decoder.py \
  --packed-shard /local/model/shard.safetensors \
  --scale-shard /local/model/shard.safetensors \
  --config /local/model/config.json \
  --packed-key 'model.layers.1.mlp.experts.7.gate_proj.weight_packed' \
  --scale-key 'model.layers.1.mlp.experts.7.gate_proj.weight_scale' \
  --output /local/output/expert7-gate.f32 --max-output-gib 2
```

For full base distillation, first load the local model with `KimiFrozenBaseTeacher.from_local_checkpoint(...)` after reviewing upstream license and code, then call `run_kimi_neurocore_base_distillation(...)` with the existing NeuroCore model/tokenizer and approved prompt corpus. The call saves a provisional full-student checkpoint and does not alter the release model in place.

## Status

Decoder golden tests and teacher-adapter tests are added to CI. This does not mean the 1.56 TB checkpoint has been downloaded, a Kimi tensor decoded from real source, or NeuroCore trained against Kimi. Actual model loading and training remain a separate local/accelerator job. The custom upstream license and remote model code require review before running or distributing derivatives.
