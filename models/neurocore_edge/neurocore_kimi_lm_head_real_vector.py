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
        if raw_text.endswith("\\n"):
            raw_text = raw_text[:-2]
        payload = json.loads(raw_text)
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"decoder vector JSON cannot be read: {exc}") from exc
    if not isinstance(payload, dict):
        raise RuntimeError("decoder vector export must be a JSON object")
    if payload.get("model_id") != MODEL_ID or payload.get("revision") != REVISION:
        raise RuntimeError("decoder vector is not from the pinned Kimi checkpoint")
    if payload.get("status") == "PASS_REAL_KIMI_93_LAYER_STATE_RESUME_ONE_TOKEN_OUTPUT_VECTOR":
        if payload.get("sequence_length") != 1 or payload.get("dimensions") != [HIDDEN_SIZE]:
            raise RuntimeError("resumed decoder vector must be one [7168] output")
        if payload.get("output_kind") != "final_decoder_hidden_state_after_output_attnres_and_model_norm":
            raise RuntimeError("resumed decoder vector is not final normalized output")
        if payload.get("restored_from_state_checkpoint") is not True:
            raise RuntimeError("resumed decoder vector was not produced from restored state")
        if payload.get("greedy_continuation_step") is not True:
            raise RuntimeError("resumed decoder vector does not certify a greedy continuation step")
        vector = payload.get("vector")
        if not isinstance(vector, list) or len(vector) != HIDDEN_SIZE:
            raise RuntimeError("resumed decoder vector must contain exactly 7168 values")
        values = [float(value) for value in vector]
        if any(not math.isfinite(value) for value in values):
            raise RuntimeError("resumed decoder vector contains NaN or infinity")
        digest = hashlib.sha256(json.dumps(values, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
        if payload.get("vector_sha256") != digest:
            raise RuntimeError("resumed decoder vector SHA-256 mismatch")
        return payload, values

    if payload.get("status") == "PASS_REAL_KIMI_93_LAYER_DECODER_OUTPUT_VECTOR":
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

    if payload.get("status") != "PASS_REAL_KIMI_93_LAYER_INCREMENTAL_DECODER_VECTORS":
        raise RuntimeError("decoder vectors are not marked as verified incremental 93-layer output")
    if payload.get("sequence_length") != 2 or payload.get("dimensions") != [2, HIDDEN_SIZE]:
        raise RuntimeError("incremental decoder vector artifact must contain two [7168] vectors")
    if payload.get("full_prompt_context_processed") is not False or payload.get("autoregressive_generation") is not False:
        raise RuntimeError("incremental teacher-forced vector artifact claims unsupported context/generation")
    token_ids = payload.get("token_ids")
    vectors = payload.get("vectors")
    hashes = payload.get("decoder_vector_sha256s")
    if not isinstance(token_ids, list) or len(token_ids) != 2:
        raise RuntimeError("incremental decoder artifact token IDs missing")
    if not isinstance(vectors, list) or len(vectors) != 2:
        raise RuntimeError("incremental decoder artifact vectors missing")
    if not isinstance(hashes, list) or len(hashes) != 2:
        raise RuntimeError("incremental decoder artifact vector hashes missing")
    for index, vector in enumerate(vectors):
        if not isinstance(vector, list) or len(vector) != HIDDEN_SIZE:
            raise RuntimeError(f"incremental decoder vector {index} must contain 7168 values")
        values = [float(value) for value in vector]
        if any(not math.isfinite(value) for value in values):
            raise RuntimeError(f"incremental decoder vector {index} contains NaN or infinity")
        digest = hashlib.sha256(
            json.dumps(values, separators=(",", ":"), allow_nan=False).encode()
        ).hexdigest()
        if hashes[index] != digest:
            raise RuntimeError(f"incremental decoder vector {index} SHA-256 mismatch")
    return payload, [float(value) for value in vectors[-1]]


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
    input_token_ids = vector_report.get("token_ids")
    if not isinstance(input_token_ids, list):
        single_token_id = vector_report.get("input_token_id")
        input_token_ids = [single_token_id] if single_token_id is not None else []
    vector_hashes = vector_report.get("decoder_vector_sha256s")
    selected_vector_sha256 = (
        vector_hashes[-1]
        if isinstance(vector_hashes, list) and vector_hashes
        else vector_report.get("vector_sha256")
    )
    if not isinstance(selected_vector_sha256, str) or len(selected_vector_sha256) != 64:
        raise RuntimeError("selected decoder output vector SHA-256 is missing")
    report = {
        "status": "PASS_REAL_KIMI_93_LAYER_DECODER_TO_LM_HEAD_FULL_VOCAB_LOGITS",
        "model_id": MODEL_ID,
        "revision": REVISION,
        "decoder_vector_sha256": selected_vector_sha256,
        "decoder_input_token_id": input_token_ids[-1] if input_token_ids else None,
        "decoder_sequence_length": vector_report["sequence_length"],
        "decoder_input_token_ids": input_token_ids,
        "decoder_projection_vector_index": -1,
        "decoder_dimensions": [HIDDEN_SIZE],
        "decoder_input_artifact_status": vector_report["status"],
        "lm_head_report": logits_report,
        "autoregressive_generation": False,
        "full_prompt_context": False,
        "resume_without_decoder_reexecution": True,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
