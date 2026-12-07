NEUROCORE PHOTON EXPERIMENTAL TRACK

Status: isolated CPU compatibility preflight only. Not integrated into canonical NeuroCore.

PROTECTED BASELINE
This branch starts from No-Experts baseline commit e2ce6be6d8deba0d10e1f32458c992eca59396ff. The canonical direct Dhīr runtime, W158 ternary-residual checkpoint, tokenizer, and validation workflow are not modified. No Experts or router are introduced.

PINNED INPUTS
PHOTON Rebuilt: c3a242c7cd7fe75e4ad0927ea9a104b7cf719afa
Zenteiq Dhīr-support llama.cpp: e4503163bdb5636369779bfebfee742deb2a3a61
Dhīr-2B: zenteiq-ai/Dhir-2B at 7cbe444cd1e45e25197cfa0f683b2cb575858169

WHY COMPATIBILITY IS NOT ASSUMED
PHOTON Rebuilt documents a different llama.cpp base commit (527b67126edabbaec810786ef4ffa98046f6e7b0). The Dhīr-support fork has a separate older lineage. The workflow must prove that the PHOTON native worker builds against Dhīr-support headers and libraries.

CPU PREFLIGHT
1. Fetch pinned external repositories.
2. Build Dhīr-support llama.cpp shared libraries using CPU-only options.
3. Build PHOTON native worker against those exact headers and libraries.
4. Convert the pinned Dhīr-2B checkpoint to unsplit BF16 GGUF using DhirForCausalLM converter support.
5. Compare Hugging Face Dhīr tokenizer IDs with GGUF tokenizer IDs on Hindi, English and mixed-script prompts.
6. Run PHOTON check-portable on CPU. This checks decoder support and token-ID versus continuous-embedding input behavior.

A pass proves only successful build, sampled tokenizer parity and the tested embedding interface. It does not prove PHOTON hierarchy calibration, .photon bundle conversion, language quality, long-context accuracy, lower CPU RAM or faster CPU inference.

SECOND-STAGE GATE
Only after this preflight passes should a separate experiment calibrate a hierarchy sidecar, keeping Dhīr base weights frozen and recoverable. Compare Dhīr and PHOTON with identical Hindi, English, arithmetic, reasoning and long-context prompts. Measure 1K, 8K and 32K contexts first, including first-token latency, decode tokens/second, peak RSS, bundle size and answer quality. Reject PHOTON if quality regresses materially or CPU speed/memory does not improve.

ARCHITECTURE BOUNDARY
PHOTON addresses long-context processing. It does not itself implement native ternary integer GEMM or eliminate NeuroCore ternary unpacking cost. The W158 baseline remains unchanged and available as fallback.

LICENSING
PHOTON Rebuilt is an unofficial independent implementation, not Fujitsu's official software. Its Noncommercial No-Fee License permits noncommercial experimentation but restricts commercial product development and paid services unless separate prior written permission is obtained. The workflow checks out PHOTON only in the temporary runner; it does not vendor PHOTON source into NeuroCore. All upstream model and llama.cpp terms remain separate.

DECISION
This is an isolated experiment. Failure to build, tokenizer mismatch or failed check-portable stops the path. A preflight pass authorizes only a second-stage calibration and CPU generation experiment, not automatic promotion into NeuroCore.
