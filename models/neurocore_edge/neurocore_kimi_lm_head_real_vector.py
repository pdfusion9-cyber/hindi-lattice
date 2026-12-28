#!/usr/bin/env python3
"""Project a verified real 93-layer decoder vector through pinned Kimi K3.1 LM head."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

from kimi_full_model_map_codec import decode_full_model_map
from neurocore_kimi_lm_head_stream import (
    HIDDEN_SIZE, MODEL_ID, REVISION, stream_lm_head_topk,
)


def read_decoder_vector(path: Path) -> tuple[dict[str, Any], list[float]]:
    try:
        raw_text = path.read_text(encoding="utf-8")
        # Backward compatibility for the first exported vector artifact, whose
        # writer appended the two literal characters backslash+n.
        if raw_text.endswith("\\\\n"):
            raw_text = raw_text[:-2]
        payload = json.loads(raw_text)
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"decoder vector JSON cannot be read: {exc}") from exc
    if not isinstance(payload, dict):
        raise RuntimeError("decoder vector export must be a JSON object")
    if payload.get("status") != "PASS_REAL_KIMI_93_LAYER_DECODER_OUTPUT_VECTOR":
        raise RuntimeError("decoder vector is not marked as a verified real 93-layer output")
    if payload.get("model_id") != MODEL_ID or payload.get("revision") != REVISION:
        raise RuntimeError("decoder vector is not from the pinned Kimi checkpoint")
    if payload.get("sequence_length") != 1 or payload.get("dimensions") != [HIDDEN_SIZE]:
        raise RuntimeError("decoder vector must be a single [1,7168] output")
    if payload.get("output_kind") != "final_decoder_hidden_state_after_output_attnres_and_model_norm":
        raise RuntimeError("decoder vector is not the final normalized decoder output")
    if payload.get("input_vector_source") != "pinned_kimi_embedding_vector_json":
        raise RuntimeError("decoder vector input was not sourced from pinned tokenizer embedding")
    vector = payload.get("vector")
    if not isinstance(vector, list) or len(vector) != HIDDEN_SIZE:
        raise RuntimeError("decoder vector must contain exactly 7168 values")
    values = [float(value) for value in vector]
    if any(not math.isfinite(value) for value in values):
        raise RuntimeError("decoder vector contains NaN or infinity")
    digest = hashlib.sha256(
        json.dumps(values, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()
    if payload.get("vector_sha256") != digest:
        raise RuntimeError("decoder vector SHA-256 mismatch")
    return payload, values


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", required=True, type=Path)
    parser.add_argument("--decoder-vector-json", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--token", default=os.environ.get("HF_TOKEN"))
    parser.add_argument("--chunk-rows", type=int, default=1024)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--retries", type=int, default=5)
    args = parser.parse_args()

    catalog = decode_full_model_map(args.map)
    if catalog.get("model_id") != MODEL_ID or catalog.get("revision") != REVISION:
        raise RuntimeError("tensor map is not the pinned Kimi K3.1 Pro revision")
    vector_report, vector = read_decoder_vector(args.decoder_vector_json)
    logits_report = stream_lm_head_topk(
        catalog, vector, token=args.token,
        chunk_rows=args.chunk_rows, top_k=args.top_k, retries=args.retries,
    )
    if not logits_report.get("complete_vocabulary_logits"):
        raise RuntimeError("full 163840-token vocabulary projection did not complete")
    report = {
        "status": "PASS_REAL_KIMI_93_LAYER_DECODER_TO_LM_HEAD_FULL_VOCAB_LOGITS",
        "model_id": MODEL_ID,
        "revision": REVISION,
        "decoder_vector_sha256": vector_report["vector_sha256"],
        "decoder_input_token_id": vector_report["input_token_id"],
        "decoder_sequence_length": vector_report["sequence_length"],
        "decoder_dimensions": vector_report["dimensions"],
        "lm_head_report": logits_report,
        "autoregressive_generation": False,
        "full_prompt_context": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\\n", encoding="utf-8")
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
