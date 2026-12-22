# NeuroCore exact primitive arithmetic / Unicode facts
This module precomputes ten decimal digit fact rows and all 100 ordered digit-pair cells:
addition with carry-in, subtraction with borrow-in, multiplication, reduced division ratio,
and comparison. Large non-negative decimal integer addition/subtraction/multiplication reuse
these pair lookup cells; exact expression results are held in a bounded LRU cache.

Unicode digit normalization uses unicodedata.decimal at point of use, avoiding a million-codepoint
startup scan. Per-character metadata includes code point, name, category, combining class,
decimal/numeric values and whitespace. Indic combining marks, common viramas and joiners are
grouped into pragmatic grapheme-like clusters; this is explicitly not a complete UAX #29
implementation.

This is a deterministic calculator/table—not an approximate semantic-neighbour bank and not a
replacement for the model's native forward pass. Token IDs may be cached by tokenizer identity,
but trainable embeddings, hidden states and transformer activations must remain live and connected
to autograd. This CI builds primitive tables and tests code only: it does not load Dhīr-2B,
train, perform optimizer steps, or modify model weights.
