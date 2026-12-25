# NeuroCore Canonical Basis Atom Factorization (NC-BAF)

This experimental codec goes beyond duplicate byte-block sharing. Exactly one model-wide canonical atom dictionary is stored once in the archive. Every layer, matrix, neuron block, and expert stores only references to this same global set of Atom IDs, coefficients, and compact residual corrections. There are no per-tensor or per-layer atom dictionaries. Duplicate atom vectors are canonicalized to one unique ID. `fit_model_atoms()` derives the codebook jointly from deterministic tiles sampled across all supplied model tensors; `encode_model()` then encodes every tensor against that one bank.

## Status and guarantees
- CPU prototype, deterministic atom fitting and tensor composition implemented.
- One global dictionary serialized exactly once for all tensors in the model archive; every tensor refers to the same ID namespace.
- Added `fit_model_atoms()` to sample weight tiles across all layer/expert tensors and jointly fit the shared dictionary.
- Added cross-layer test asserting that identical weight tiles in different layers resolve to the same canonical Atom ID after archive save/load.
- Hash-checked archive roundtrip and strict tensor name/shape validation.
- This is a lossy representation: FP16 atoms/coefficients and int8 residuals imply reconstruction error. Benchmark MSE, max error, storage ratio, and full model behavior before adoption.
- It is not a full Kimi checkpoint conversion or NeuroCore runtime integration. No 10,000x or quality-preservation claim is made.
- Keep source weights as rollback. Next step: stream real checkpoint shards, sample/factorize across layers, measure compression/quality, then add a validated runtime loader.

## Tests
`python -m unittest -v test_canonical_basis_factorization.py`
