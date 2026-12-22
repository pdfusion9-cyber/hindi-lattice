# NeuroCore Vocabulary Computation Bank

The complete pinned Dhīr tokenizer vocabulary is enumerated by unchanged IDs.
The bank stores compact normalized token vectors derived from the native
embedding table. It does not create new vocabulary rows or alter model weights.

Exact tokenization is reusable across inference and dataset preparation.
Token and phrase vectors are composed lazily from native rows and memoized by
the exact ordered token-ID sequence. Approximate vocabulary neighbour proposals
use a locality-sensitive bucket index over the full precomputed vocabulary.
They are suggestions, not facts.

All possible pairs and triples are not precomputed: 131,072 vocabulary entries
already imply more than 8.5 billion unordered pairs. New combinations are
computed when encountered and reused afterward.

Training uses cached token IDs but retains autograd for trainable embeddings.
Detached composition values and frozen-bank neighbour matches are not reused
when embeddings are trainable. Rebuild the bank for every new trained model
checkpoint before using its vector index.
