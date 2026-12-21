"""Pure-Python helpers for the decoding strategy benchmark."""
from __future__ import annotations

import hashlib
from collections import Counter

STRATEGIES = {
    "greedy": {
        "do_sample": False, "repetition_penalty": 1.0,
        "description": "Deterministic greedy baseline",
    },
    "greedy_rep_penalty_1_10": {
        "do_sample": False, "repetition_penalty": 1.10,
        "description": "Greedy with mild repetition penalty",
    },
    "sample_temp_0_2_top_p_0_9": {
        "do_sample": True, "temperature": 0.2, "top_p": 0.9,
        "repetition_penalty": 1.0,
        "description": "Low-temperature nucleus sampling",
    },
    "sample_temp_0_5_top_p_0_9": {
        "do_sample": True, "temperature": 0.5, "top_p": 0.9,
        "repetition_penalty": 1.0,
        "description": "Moderate-temperature nucleus sampling",
    },
}


def stable_seed(sample_seed: int, example_id: str, strategy: str) -> int:
    payload = f"{sample_seed}|{example_id}|{strategy}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "big") & 0x7FFFFFFF


def repeated_ngram_ratio(token_ids: list[int], n: int = 3) -> float:
    if len(token_ids) < n:
        return 0.0
    grams = [tuple(token_ids[i:i+n]) for i in range(len(token_ids)-n+1)]
    counts = Counter(grams)
    repeated = sum(count - 1 for count in counts.values() if count > 1)
    return repeated / len(grams)
