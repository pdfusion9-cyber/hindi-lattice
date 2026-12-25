# NeuroCore Canonical Basis Atom Factorization (NC-BAF v2)

## Global shared atom principle
One canonical atom dictionary is trained jointly from representative weight tiles sampled across the entire model. It is serialized once. All layers, matrices, neurons and experts use the same global Atom ID namespace; no layer-specific/tensor-specific dictionaries are permitted. FP16-identical atoms are canonicalized to one entry.

## Encoding
Each weight tile is represented by:
1. A small list of global Atom IDs.
2. FP16 coefficients for the selected atoms.
3. A residual scale and sparse top-k residual coordinates (position + signed INT8 value).

Unlike the earlier dense-residual prototype, the v2 residual only stores selected positions. `residual_keep=0` yields atom-only reconstruction; larger values trade archive size for reconstruction error. `fit_model_atoms()` samples across all model tensors and `encode_model()` uses the same bank for every tensor.

## Validation
Archive serialization includes a SHA-256 digest and validates atom uniqueness, shapes, ID ranges, residual counts, sparse positions, and tensor inventory. Tests cover global ID sharing across layers, joint dictionary fit, sparse residual limits, roundtrip, shape guard and corruption detection.

## Quality / size caveat
This is an experimental lossy codec, not yet a production model loader. FP16 atoms/coefficients and omitted residual coordinates change reconstructed weights. Compression ratio must be measured on real checkpoint shards and full-model inference quality evaluated against the source model. No 10,000x compression or no-quality-loss guarantee is claimed. Keep source checkpoint unchanged as rollback.

## CPU tests
`python -m py_compile canonical_basis_factorization.py test_canonical_basis_factorization.py`
`python -m unittest -v test_canonical_basis_factorization.py`
