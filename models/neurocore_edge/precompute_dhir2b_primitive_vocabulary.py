#!/usr/bin/env python3
"""Build exact Dhīr-2B tokenizer primitives and stream the frozen embedding tensor.

The full transformer is never instantiated. Only the one Safetensors shard that
contains the tied token embedding is downloaded and read in bounded row slices.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import torch
from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.errors import EntryNotFoundError
from safetensors import safe_open
from transformers import PreTrainedTokenizerFast

from neurocore_tokenizer import NeuroCoreTokenizer, tokenizer_vocab_sha256
from primitive_vocabulary_table import PrimitiveVocabularyTable

MODEL_CONFIG_PATH = Path(__file__).with_name("dhir2b_config.json")
EMBEDDING_KEY_PREFERENCES = (
    "model.embed_tokens.weight",
    "model.language_model.embed_tokens.weight",
    "language_model.embed_tokens.weight",
    "transformer.wte.weight",
    "tok_embeddings.weight",
    "model.tok_embeddings.weight",
)


def _load_pinned_config() -> dict[str, Any]:
    return json.loads(MODEL_CONFIG_PATH.read_text(encoding="utf-8"))


def _validate_remote_config(remote: dict[str, Any], reviewed: dict[str, Any]) -> None:
    expected = {
        "vocab_size": int(reviewed["vocab_size"]),
        "hidden_size": int(reviewed["hidden_size"]),
    }
    for key, value in expected.items():
        observed = remote.get(key)
        if observed is None or int(observed) != value:
            raise ValueError(f"pinned Hub config {key} mismatch: {observed!r} != {value}")
    if remote.get("tie_word_embeddings") is not True:
        raise ValueError("pinned Hub config must declare tie_word_embeddings=true")


def _resolve_embedding_key(weight_map: dict[str, str]) -> tuple[str, str]:
    available = set(weight_map)
    for candidate in EMBEDDING_KEY_PREFERENCES:
        if candidate in available:
            return candidate, str(weight_map[candidate])
    suffix_matches = [
        key for key in sorted(available)
        if key.endswith(".embed_tokens.weight") or key.endswith(".tok_embeddings.weight")
    ]
    if len(suffix_matches) == 1:
        key = suffix_matches[0]
        return key, str(weight_map[key])
    raise KeyError(
        "could not identify one unambiguous tied token-embedding tensor; "
        f"candidate_matches={suffix_matches[:20]}, available_keys={len(available)}"
    )


def _resolve_single_file_embedding(path: str) -> str:
    with safe_open(path, framework="pt", device="cpu") as handle:
        available = set(handle.keys())
    for candidate in EMBEDDING_KEY_PREFERENCES:
        if candidate in available:
            return candidate
    matches = sorted(
        key for key in available
        if key.endswith(".embed_tokens.weight") or key.endswith(".tok_embeddings.weight")
    )
    if len(matches) == 1:
        return matches[0]
    raise KeyError(
        "could not identify one unambiguous token-embedding tensor in the single Safetensors file; "
        f"candidate_matches={matches[:20]}, available_keys={len(available)}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--chunk-rows", type=int, default=256)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--min-free-gib", type=float, default=6.0)
    args = parser.parse_args()

    reviewed_config = _load_pinned_config()
    model_id = reviewed_config["base_model_id"]
    revision = reviewed_config["base_revision"]
    architecture = reviewed_config["base_architecture"]
    if args.chunk_rows < 1 or not 1 <= args.threads <= 32:
        raise ValueError("invalid chunk size or thread count")

    output = args.output_dir.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"output directory is not empty: {output}")
    free = shutil.disk_usage(output.parent).free
    minimum = int(args.min_free_gib * 1024**3)
    if free < minimum:
        raise RuntimeError(f"insufficient free disk: {free} bytes; minimum={minimum}")

    info = HfApi().model_info(model_id, revision=revision)
    if info.sha != revision:
        raise RuntimeError(f"Hub resolved a different checkpoint revision: {info.sha} != {revision}")

    remote_config_path = hf_hub_download(
        repo_id=model_id, filename="config.json", revision=revision
    )
    remote_config = json.loads(Path(remote_config_path).read_text(encoding="utf-8"))
    _validate_remote_config(remote_config, architecture)

    raw_tokenizer = PreTrainedTokenizerFast.from_pretrained(
        model_id, revision=revision, trust_remote_code=False
    )
    neurocore_tokenizer = NeuroCoreTokenizer.from_tokenizer(
        raw_tokenizer,
        base_model_id=model_id,
        base_revision=revision,
        expected_vocab_size=int(architecture["vocab_size"]),
    )
    if len(raw_tokenizer) != int(architecture["vocab_size"]):
        raise ValueError("native Dhīr tokenizer vocabulary size differs from reviewed config")
    vocab_sha = tokenizer_vocab_sha256(raw_tokenizer)

    try:
        index_path = hf_hub_download(
            repo_id=model_id,
            filename="model.safetensors.index.json",
            revision=revision,
        )
    except EntryNotFoundError:
        index_path = None

    if index_path is not None:
        index = json.loads(Path(index_path).read_text(encoding="utf-8"))
        weight_map = index.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError("Safetensors index has no valid weight_map")
        embedding_key, shard_name = _resolve_embedding_key(weight_map)
        shard_path = hf_hub_download(
            repo_id=model_id, filename=shard_name, revision=revision
        )
        shard_index_name = "model.safetensors.index.json"
    else:
        shard_path = hf_hub_download(
            repo_id=model_id, filename="model.safetensors", revision=revision
        )
        embedding_key = _resolve_single_file_embedding(shard_path)
        shard_name = Path(shard_path).name
        shard_index_name = None

    report = PrimitiveVocabularyTable.build_from_safetensors(
        shard_path,
        embedding_key,
        raw_tokenizer,
        output,
        model_id=model_id,
        model_revision=revision,
        expected_vocab_size=int(architecture["vocab_size"]),
        expected_hidden_size=int(architecture["hidden_size"]),
        expected_dtype="BF16",
        chunk_size=args.chunk_rows,
        threads=args.threads,
    )

    table = PrimitiveVocabularyTable(
        output,
        model_id=model_id,
        model_revision=revision,
        tokenizer=raw_tokenizer,
    )
    vocab = raw_tokenizer.get_vocab()
    if len(table.token_records) != len(raw_tokenizer):
        raise RuntimeError("full token record count does not match the Dhīr tokenizer")
    for token_id, record in enumerate(table.token_records):
        if record["token_id"] != token_id or vocab.get(record["token"]) != token_id:
            raise RuntimeError(f"token-to-row identity mismatch at token ID {token_id}")
    required_stat_keys = ("l2_norm", "squared_l2_norm", "mean", "max_abs")
    if any(table.embedding_stats[key].numel() != len(raw_tokenizer) for key in required_stat_keys):
        raise RuntimeError("embedding statistics do not cover the full tokenizer vocabulary")

    with safe_open(str(shard_path), framework="pt", device="cpu") as handle:
        tensor = handle.get_slice(embedding_key)
        sample_ids = sorted({0, len(raw_tokenizer) // 2, len(raw_tokenizer) - 1})
        for token_id in sample_ids:
            row = tensor[token_id:token_id + 1].float()
            checks = {
                "l2_norm": torch.linalg.vector_norm(row, dim=1).item(),
                "squared_l2_norm": (row * row).sum(1).item(),
                "mean": row.mean(1).item(),
                "max_abs": row.abs().amax(1).item(),
            }
            for key, expected in checks.items():
                observed = float(table.embedding_stats[key][token_id].item())
                if abs(observed - expected) > max(1e-5, abs(expected) * 1e-6):
                    raise RuntimeError(
                        f"stored embedding statistic mismatch: token_id={token_id}, "
                        f"key={key}, observed={observed}, expected={expected}"
                    )

    neurocore_tokenizer.save_pretrained(output / "tokenizer")
    final_report = {
        "status": "FULL_PINNED_DHIR2B_VOCABULARY_AND_EMBEDDING_PRIMITIVES_VERIFIED",
        "base_model_id": model_id,
        "base_revision": revision,
        "hub_resolved_revision": info.sha,
        "remote_config": {
            "vocab_size": int(remote_config["vocab_size"]),
            "hidden_size": int(remote_config["hidden_size"]),
            "tie_word_embeddings": remote_config["tie_word_embeddings"],
        },
        "tokenizer": {
            "vocab_size": len(raw_tokenizer),
            "vocab_sha256": vocab_sha,
            "token_ids_preserved": True,
            "special_token_ids": neurocore_tokenizer._manifest["special_token_ids"],
            "chat_template_preserved": neurocore_tokenizer._manifest["chat_template_preserved"],
        },
        "embedding": {
            "tensor_key": embedding_key,
            "source_shard": shard_name,
            "index_file": shard_index_name,
            "shape": [int(architecture["vocab_size"]), int(architecture["hidden_size"])],
            "dtype": report["embedding_tensor_dtype"],
            "embedding_sha256": report["embedding_sha256"],
            "rows_streamed": report["embedding_rows_streamed"],
            "statistics_verified_sample_rows": sorted({0, len(raw_tokenizer) // 2, len(raw_tokenizer) - 1}),
        },
        "primitive_table": {
            "token_primitive_count": report["token_primitive_count"],
            "distinct_character_count": report["distinct_character_count"],
            "numeric_primitive_pair_count": report["numeric_primitive_pair_count"],
            "manifest": "manifest.json",
            "token_records": "token_primitives.jsonl",
            "character_records": "character_primitives.jsonl",
            "embedding_statistics": "embedding_statistics.safetensors",
            "numeric_primitives": "numeric_primitives.json",
        },
        "safety": {
            "full_transformer_instantiated": False,
            "weights_modified": False,
            "training_performed": False,
            "optimizer_created": False,
            "optimizer_steps": 0,
        },
    }
    (output / "precompute_report.json").write_text(
        json.dumps(final_report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(final_report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
