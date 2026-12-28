#!/usr/bin/env python3
"""Decode saved Kimi K3.1 LM-head Top-K IDs with the pinned tokenizer.

This consumes an already verified LM-head report. It does not rerun the
93-layer decoder, recompute logits, or claim autoregressive generation.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any

from kimi_k31_neurocore_adapter import KimiK31NeuroCoreTokenizer

MODEL_ID = "moonshotai/Kimi-K3.1-Pro"
REVISION = "c51ef0766d2cef8b78c972f97710245f9866c939"
VOCAB_SIZE = 163840
EXPECTED_LM_STATUS = "PASS_KIMI_K31_STREAMED_LM_HEAD_LOGITS"
EXPECTED_SOURCE_STATUS = "PASS_REAL_KIMI_93_LAYER_DECODER_TO_LM_HEAD_FULL_VOCAB_LOGITS"


def read_candidates(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    report = json.loads(path.read_text(encoding="utf-8"))
    if report.get("status") != EXPECTED_SOURCE_STATUS:
        raise RuntimeError("source report is not a verified real Kimi decoder-to-LM-head result")
    if report.get("model_id") != MODEL_ID or report.get("revision") != REVISION:
        raise RuntimeError("source report is not pinned to the expected Kimi revision")
    if report.get("autoregressive_generation") is not False:
        raise RuntimeError("source report unexpectedly claims autoregressive generation")
    lm = report.get("lm_head_report")
    if not isinstance(lm, dict) or lm.get("status") != EXPECTED_LM_STATUS:
        raise RuntimeError("LM-head report status is missing or invalid")
    if (lm.get("model_id") != MODEL_ID or lm.get("revision") != REVISION
            or lm.get("tensor") != "language_model.lm_head.weight"
            or lm.get("tensor_shape") != [VOCAB_SIZE, 7168]
            or lm.get("vocab_range") != [0, VOCAB_SIZE]
            or lm.get("complete_vocabulary_logits") is not True
            or lm.get("logit_count") != VOCAB_SIZE):
        raise RuntimeError("LM-head report does not certify complete pinned vocabulary projection")
    digest = lm.get("logits_sha256")
    if (not isinstance(digest, str) or len(digest) != 64
            or any(c not in "0123456789abcdef" for c in digest)):
        raise RuntimeError("LM-head logits SHA-256 is malformed")
    raw = lm.get("top_k")
    if not isinstance(raw, list) or not raw:
        raise RuntimeError("LM-head Top-K candidates are missing")
    candidates: list[dict[str, Any]] = []
    seen: set[int] = set()
    previous = math.inf
    for index, item in enumerate(raw):
        if not isinstance(item, dict):
            raise RuntimeError(f"Top-K item {index} is not an object")
        token_id, logit = item.get("token_id"), item.get("logit")
        if type(token_id) is not int or not 0 <= token_id < VOCAB_SIZE:
            raise RuntimeError(f"Top-K item {index} has an invalid token ID")
        if token_id in seen:
            raise RuntimeError("Top-K contains duplicate token IDs")
        if isinstance(logit, bool) or not isinstance(logit, (int, float)) or not math.isfinite(float(logit)):
            raise RuntimeError(f"Top-K item {index} has an invalid logit")
        if float(logit) > previous:
            raise RuntimeError("Top-K logits are not sorted in descending order")
        seen.add(token_id)
        previous = float(logit)
        candidates.append({"rank": index + 1, "token_id": token_id, "logit": float(logit)})
    return report, candidates


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache/kimi-tokenizer"))
    parser.add_argument("--token", default=os.environ.get("HF_TOKEN"))
    args = parser.parse_args()

    source, candidates = read_candidates(args.report)
    tokenizer = KimiK31NeuroCoreTokenizer.from_pretrained(
        token=args.token, cache_dir=args.cache_dir,
    )
    decoded = []
    for item in candidates:
        piece = tokenizer.decode([item["token_id"]], skip_special_tokens=False)
        decoded.append({**item, "piece": piece, "piece_repr": repr(piece)})

    best = decoded[0]
    output = {
        "status": "PASS_KIMI_LM_HEAD_TOPK_DECODED_WITH_PINNED_TOKENIZER",
        "model_id": MODEL_ID,
        "revision": REVISION,
        "source_report_status": source["status"],
        "source_decoder_sequence_length": source.get("decoder_sequence_length"),
        "source_decoder_input_token_ids": source.get("decoder_input_token_ids"),
        "source_full_prompt_context": source.get("full_prompt_context"),
        "lm_head_logits_sha256": source["lm_head_report"]["logits_sha256"],
        "tokenizer": tokenizer.tokenizer_contract,
        "tokenizer_files_sha256": tokenizer.tokenizer_files_sha256,
        "greedy_next_token_candidate": best,
        "top_k_decoded": decoded,
        "candidate_decoded_only": True,
        "autoregressive_generation": False,
        "full_prompt_context": False,
        "attention_state_checkpoint_available": False,
        "note": "The source run exported vectors and state coverage, not the actual KDA/DSA state tensors. A further token step requires a state checkpoint or a decoder replay.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
