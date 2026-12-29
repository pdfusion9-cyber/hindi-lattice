# NeuroCore Family-Wide Weight Sampling

This stage follows the validated full internal parameter atlas. It samples real weight bytes from all native tensors plus stratified routed-expert MXFP4 samples.

## Coverage
- All 2,748 native tensors contribute one deterministic row or their complete small vector.
- Routed MXFP4: eight evenly spaced experts from each of 92 MoE layers, all W1/W2/W3 projections, four contiguous rows each.
- Families: KDA, DSA/MLA, routed experts, routed latent path, shared experts, router, normalization, AttnRes, dense MLP, vision, multimodal projector, token embedding and output head.
- The deterministic plan contains 4,956 tasks and is balanced over 20 workers.

## Execution
The GitHub Actions workflow creates the range plan, runs 20 parallel sample workers (10-minute timeout each), then verifies the decoded sample archives and runs a held-out canonical-atom benchmark (10-minute timeout).

Only HTTP byte ranges are fetched. Complete source shards are never downloaded. BF16/F32 values are decoded to FP32; MXFP4 values are decoded with their paired E8M0 scale bytes.

## Benchmark
A balanced shared dictionary is compared against per-operation-family specialist dictionaries. The report includes held-out relative RMSE, zlib archive estimates, dictionary size and an estimated source-bytes comparison for each family.

This is a sampling/representation experiment only. It does not demonstrate full-model compression, reconstruction, inference quality or perplexity equivalence. The 10,000x compression target and 1GB archive cap remain unproven until a full, resumable encoding/reconstruction stage completes.
