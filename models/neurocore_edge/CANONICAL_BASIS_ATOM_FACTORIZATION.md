# NeuroCore Canonical Basis Atom Factorization (NC-BAF)

This experimental codec goes beyond exact duplicate byte-block sharing. A single global model-wide dictionary stores FP16-canonicalized basis atoms. Each weight tile is represented as sparse atom IDs plus coefficients and compact int8 residual correction. Layers/experts refer to the same dictionary; duplicate atom vectors are canonicalized to one unique entry.

## Status and guarantees
- CPU prototype, deterministic atom fitting and tensor composition implemented.
- One global dictionary serialized once for all tensors in the model archive.
- Hash-checked archive roundtrip and strict tensor name/shape validation.
- This is a lossy representation: FP16 atoms/coefficients and int8 residuals imply reconstruction error. Benchmark MSE, max error, storage ratio, and full model behavior before adoption.
- It is not a full Kimi checkpoint conversion or NeuroCore runtime integration. No 10,000x or quality-preservation claim is made.
- Keep source weights as rollback. Next step: stream real checkpoint shards, sample/factorize across layers, measure compression/quality, then add a validated runtime loader.

## Tests
`python -m unittest -v test_canonical_basis_factorization.py`
