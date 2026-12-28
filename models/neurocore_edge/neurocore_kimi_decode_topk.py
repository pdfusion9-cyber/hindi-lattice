#!/usr/bin/env python3
"""Decode Kimi K3.1 streamed LM-head top-k IDs with the exact pinned tokenizer."""
from __future__ import annotations

import argparse
import json
import math
import os
import re
from pathlib import Path
from typing import Any, Mapping

from kimi_k31_neurocore_adapter import (
    MODEL_ID,
    REVISION,
    KimiK31NeuroCoreTokenizer,
)

VOCAB_SIZE = 163840


class KimiTopKDecodeError(ValueError):
    """LM-head report or tokenizer output violates the pinned decode contract."""


def validate_lm_head_report(report: Mapping[str, Any]) -> list[dict[str, Any]]:
    if report.get("status") != "PASS_REAL_KIMI_93_LAYER_DECODER_TO_LM_HEAD_FULL_VOCAB_LOGITS":
        raise KimiTopKDecodeError("input report is not a successful real decoder-to-LM-head run")
    if report.get("model_id") != MODEL_ID or report.get("revision") != REVISION:
        raise KimiTopKDecodeError("input report is not from the pinned Kimi K3.1 revision")
    if report.get("decoder_sequence_length") != 1 or report.get("decoder_dimensions") != [7168]:
        raise KimiTopKDecodeError("expected one real [1,7168] decoder output")
    if report.get("full_prompt_context") is not False:
        raise KimiTopKDecodeError("single-token decode report must not claim full prompt context")
    for field, label in (("decoder_vector_sha256", "decoder vector"),):
        digest = report.get(field)
        if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
            raise KimiTopKDecodeError(f"{label} SHA-256 must be 64 lowercase hexadecimal characters")
    head = report.get("lm_head_report")
    if not isinstance(head, Mapping):
        raise KimiTopKDecodeError("LM-head subreport is missing")
    if head.get("status") != "PASS_KIMI_K31_STREAMED_LM_HEAD_LOGITS":
        raise KimiTopKDecodeError("LM-head streamed logits status is not PASS")
    if head.get("tensor_shape") != [VOCAB_SIZE, 7168]:
        raise KimiTopKDecodeError("LM-head tensor geometry is not [163840,7168]")
    if head.get("vocab_range") != [0, VOCAB_SIZE] or head.get("logit_count") != VOCAB_SIZE:
        raise KimiTopKDecodeError("report does not cover the complete Kimi vocabulary")
    if head.get("complete_vocabulary_logits") is not True:
        raise KimiTopKDecodeError("full-vocabulary logits flag is false")
    logits_digest = head.get("logits_sha256")
    if not isinstance(logits_digest, str) or re.fullmatch(r"[0-9a-f]{64}", logits_digest) is None:
        raise KimiTopKDecodeError("LM-head logits SHA-256 must be 64 lowercase hexadecimal characters")
    if report.get("autoregressive_generation") is not False:
        raise KimiTopKDecodeError("source report unexpectedly claims autoregressive generation")
    topk = head.get("top_k")
    if not isinstance(topk, list) or not 1 <= len(topk) <= 50:
        raise KimiTopKDecodeError("top_k must contain between 1 and 50 candidates")
    normalized: list[dict[str, Any]] = []
    seen: set[int] = set()
    for rank, item in enumerate(topk, 1):
        if not isinstance(item, Mapping):
            raise KimiTopKDecodeError(f"top_k item {rank} is not an object")
        token_id = item.get("token_id")
        logit = item.get("logit")
        if type(token_id) is not int or not 0 <= token_id < VOCAB_SIZE:
            raise KimiTopKDecodeError(f"top_k item {rank} has an invalid token ID")
        if token_id in seen:
            raise KimiTopKDecodeError("top_k contains duplicate token IDs")
        if isinstance(logit, bool) or not isinstance(logit, (int, float)) or not math.isfinite(float(logit)):
            raise KimiTopKDecodeError(f"top_k item {rank} has a non-finite logit")
        seen.add(token_id)
        normalized.append({"rank": rank, "token_id": token_id, "logit": float(logit)})
    if any(normalized[i]["logit"] < normalized[i + 1]["logit"] for i in range(len(normalized) - 1)):
        raise KimiTopKDecodeError("top_k logits are not sorted in descending order")
    return normalized


def decode_topk_report(
    report: Mapping[str, Any],
    tokenizer: Any,
) -> dict[str, Any]:
    candidates = validate_lm_head_report(report)
    special_tokens = getattr(tokenizer, "special_tokens", {})
    special_by_id: dict[int, str] = {}
    if isinstance(special_tokens, Mapping):
        for marker, token_id in special_tokens.items():
            if type(token_id) is int:
                special_by_id[token_id] = str(marker)

    decoded = []
    for candidate in candidates:
        token_id = candidate["token_id"]
        piece = tokenizer.decode([token_id], skip_special_tokens=False)
        if not isinstance(piece, str):
            raise KimiTopKDecodeError(f"tokenizer returned non-text for token {token_id}")
        decoded.append({
            **candidate,
            "decoded_piece": piece,
            "special_token_marker": special_by_id.get(token_id),
            "is_special_token": token_id in special_by_id,
        })

    return {
        "status": "PASS_KIMI_K31_TOPK_TOKEN_DECODE",
        "model_id": MODEL_ID,
        "revision": REVISION,
        "source_lm_head_logits_sha256": report["lm_head_report"]["logits_sha256"],
        "decoder_vector_sha256": report["decoder_vector_sha256"],
        "decoder_input_token_id": report["decoder_input_token_id"],
        "decoder_sequence_length": report["decoder_sequence_length"],
        "full_vocabulary_logits_verified": True,
        "candidate_count": len(decoded),
        "top_k_decoded": decoded,
        "one_step_next_token_candidates_only": True,
        "autoregressive_generation": False,
        "full_prompt_context": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lm-head-report", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--tokenizer-cache", type=Path, default=Path(".cache/kimi-k31-tokenizer"))
    parser.add_argument("--token", default=os.environ.get("HF_TOKEN"))
    args = parser.parse_args()

    try:
        report = json.loads(args.lm_head_report.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f"cannot read LM-head JSON report: {exc}") from exc
    if not isinstance(report, Mapping):
        raise SystemExit("LM-head report root must be a JSON object")

    tokenizer = KimiK31NeuroCoreTokenizer.from_pretrained(
        token=args.token, cache_dir=args.tokenizer_cache,
    )
    result = decode_topk_report(report, tokenizer)
    result["tokenizer_contract"] = tokenizer.tokenizer_contract
    result["tokenizer_files_sha256"] = tokenizer.tokenizer_files_sha256
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
