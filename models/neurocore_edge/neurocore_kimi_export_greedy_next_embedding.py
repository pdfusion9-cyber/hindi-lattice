#!/usr/bin/env python3
"""Export one chosen next-token embedding row from the pinned Kimi checkpoint."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

from kimi_full_model_map_codec import decode_full_model_map
from kimi_k31_neurocore_adapter import (
    MODEL_ID, REVISION, HIDDEN_SIZE, EMBEDDING_TENSOR,
    KimiK31NeuroCoreTokenizer, fetch_real_embedding_rows,
)

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", required=True, type=Path)
    parser.add_argument("--decoded-topk-report", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache/kimi-tokenizer"))
    parser.add_argument("--token", default=os.environ.get("HF_TOKEN"))
    args = parser.parse_args()

    decoded = json.loads(args.decoded_topk_report.read_text(encoding="utf-8"))
    if decoded.get("status") != "PASS_KIMI_LM_HEAD_TOPK_DECODED_WITH_PINNED_TOKENIZER":
        raise RuntimeError("Top-K report is not a verified pinned-tokenizer decode")
    if decoded.get("model_id") != MODEL_ID or decoded.get("revision") != REVISION:
        raise RuntimeError("Top-K report is not from the pinned Kimi revision")
    if decoded.get("autoregressive_generation") is not False:
        raise RuntimeError("Top-K decode report has an invalid generation claim")
    candidate = decoded.get("greedy_next_token_candidate")
    if not isinstance(candidate, dict) or type(candidate.get("token_id")) is not int:
        raise RuntimeError("greedy next-token candidate is missing")
    token_id = candidate["token_id"]
    if not 0 <= token_id < 163840:
        raise RuntimeError("greedy next-token candidate is outside vocabulary")

    catalog = decode_full_model_map(args.map)
    if catalog.get("model_id") != MODEL_ID or catalog.get("revision") != REVISION:
        raise RuntimeError("tensor map is not pinned to Kimi K3.1")
    tokenizer = KimiK31NeuroCoreTokenizer.from_pretrained(
        token=args.token, cache_dir=args.cache_dir,
    )
    embedding = fetch_real_embedding_rows(
        catalog, {}, [token_id], token=args.token, max_gap_rows=0,
        include_vectors=True,
    )
    row = embedding.get("rows", {}).get(str(token_id))
    vector = embedding.get("vectors", {}).get(str(token_id))
    if not isinstance(row, dict) or row.get("dimension") != HIDDEN_SIZE or row.get("row_bytes") != HIDDEN_SIZE * 2:
        raise RuntimeError("pinned embedding row metadata is invalid")
    if not isinstance(vector, list) or len(vector) != HIDDEN_SIZE:
        raise RuntimeError("pinned embedding row vector is invalid")
    packed = __import__("numpy").asarray(vector, dtype="float32").view("uint32")
    packed = (packed >> 16).astype("<u2").tobytes()
    digest = hashlib.sha256(packed).hexdigest()
    if digest != row.get("sha256"):
        raise RuntimeError("decoded BF16 embedding row hash does not match source bytes")

    payload = {
        "model_id": MODEL_ID,
        "revision": REVISION,
        "token_id": token_id,
        "token_text": tokenizer.decode([token_id], skip_special_tokens=False),
        "source_tensor": EMBEDDING_TENSOR,
        "source_dtype": "BF16",
        "source_row_sha256": digest,
        "source_row_bytes": row["row_bytes"],
        "hidden_size": HIDDEN_SIZE,
        "vector": vector,
        "selected_from_lm_head_logits_sha256": decoded.get("lm_head_logits_sha256"),
        "selected_rank": candidate.get("rank"),
        "selected_logit": candidate.get("logit"),
        "input_context_token_ids": decoded.get("source_decoder_input_token_ids"),
        "full_prompt_context_processed": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(args.output.suffix + ".part")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + chr(10), encoding="utf-8")
    tmp.replace(args.output)
    print(json.dumps({
        "status": "PASS_REAL_KIMI_NEXT_TOKEN_EMBEDDING_EXPORTED",
        "token_id": token_id,
        "token_text": payload["token_text"],
        "embedding_dimensions": HIDDEN_SIZE,
        "source_row_sha256": digest,
        "source_row_bytes": row["row_bytes"],
        "full_prompt_context_processed": False,
    }, ensure_ascii=False, indent=2))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
