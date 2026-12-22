# NeuroCore exact primitive vocabulary table

This tokenizer-bound table enumerates each token ID in the pinned Dhīr vocabulary
and each Unicode code point in its token strings. It stores UTF-8 bytes, code
points, Unicode names/categories, script heuristics, digits, numeric values,
operators, punctuation and token-to-character membership.

Indic akshara-like clusters use combining marks, common viramas and joiners.
This is an approximation, not full Unicode UAX #29 grapheme segmentation.

The build writes numeric_primitives.json: ten unary digit fact groups and all
100 ordered decimal digit-pair cells for carry/borrow, multiplication, reduced
division ratios and comparisons. Larger integer calculations reuse these cells.
It does not claim every possible expression was precomputed.

Inference loads the committed default table once per process and places exact
supported integer-expression results in the model prompt as deterministic
calculation context. Division by zero is marked undefined.

Training reuses immutable tokenizer IDs through a bounded chat-token cache with
both an entry limit and a total token-ID budget. It never stores activations,
hidden states or embedding tensors. Trainable embeddings are looked up live with
autograd; frozen embedding statistics are tied to their exact SHA-256.

The approximate cosine-neighbour vocabulary bank is retired from the NeuroCore
inference and training execution path.
