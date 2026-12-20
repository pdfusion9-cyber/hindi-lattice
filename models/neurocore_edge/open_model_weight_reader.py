#!/usr/bin/env python3
"""Read open-model tokenizers and Safetensors weights in bounded-memory chunks.

Inspection only: no remote model code is executed, no full model is loaded, and no
NeuroCore parameter is changed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import struct
from pathlib import Path
from typing import Any, BinaryIO, Mapping

DHIR_MODEL_ID = "zenteiq-ai/Dhir-2B"
DHIR_REVISION = "7cbe444cd1e45e25197cfa0f683b2cb575858169"
REVISION_RE = re.compile(r"^[0-9a-f]{40}$")
LAYER_RE = re.compile(r"(?:^|\.)(?:layers|h|blocks)\.(\d+)(?:\.|$)", re.IGNORECASE)
DTYPE_BYTES = {
    "BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1, "F8_E8M0": 1,
    "U16": 2, "I16": 2, "F16": 2, "BF16": 2,
    "U32": 4, "I32": 4, "F32": 4,
    "U64": 8, "I64": 8, "F64": 8,
}
CONFIG_ALIASES = {
    "model_type": ("model_type",),
    "hidden_size": ("hidden_size", "n_embd", "d_model", "dim"),
    "num_hidden_layers": ("num_hidden_layers", "n_layer", "num_layers"),
    "num_attention_heads": ("num_attention_heads", "n_head", "num_heads"),
    "num_key_value_heads": ("num_key_value_heads", "num_kv_heads", "num_key_value_groups"),
    "intermediate_size": ("intermediate_size", "n_inner", "ffn_dim", "intermediate_dim"),
    "vocab_size": ("vocab_size",),
    "tie_word_embeddings": ("tie_word_embeddings",),
}
METADATA_PATTERNS = [
    "config.json", "tokenizer.json", "tiktoken.model", "tokenizer_config.json",
    "special_tokens_map.json", "*.safetensors.index.json", "README.md",
    "README-tokenizer.md", "LICENSE*",
]


def sha256_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(chunk_bytes), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_json(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"required metadata file is missing: {path}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object in {path}")
    return value


def load_vocab(tokenizer_path: Path) -> dict[int, str]:
    """Read tokenizer.json without executing custom tokenizer/model code."""
    data = load_json(tokenizer_path)
    model = data.get("model") or {}
    raw_vocab = model.get("vocab")
    vocab: dict[int, str] = {}
    if isinstance(raw_vocab, dict):
        for token, token_id in raw_vocab.items():
            if not isinstance(token, str) or isinstance(token_id, bool) or not isinstance(token_id, int):
                raise ValueError("tokenizer model.vocab contains an invalid token/id entry")
            if token_id < 0 or token_id in vocab:
                raise ValueError(f"duplicate or negative token ID: {token_id}")
            vocab[token_id] = token
    elif isinstance(raw_vocab, list):
        for token_id, item in enumerate(raw_vocab):
            token = item[0] if isinstance(item, (tuple, list)) and item else item
            if not isinstance(token, str):
                raise ValueError("tokenizer model.vocab list contains a non-string token")
            vocab[token_id] = token
    else:
        raise ValueError("tokenizer.json has no supported model.vocab mapping")

    for added in data.get("added_tokens") or []:
        if not isinstance(added, dict):
            raise ValueError("tokenizer added_tokens contains a malformed entry")
        token, token_id = added.get("content"), added.get("id")
        if not isinstance(token, str) or isinstance(token_id, bool) or not isinstance(token_id, int) or token_id < 0:
            raise ValueError("tokenizer added_tokens contains an invalid token/id entry")
        existing = vocab.get(token_id)
        if existing is not None and existing != token:
            raise ValueError(f"added token ID {token_id} conflicts with the base vocabulary")
        vocab[token_id] = token
    if not vocab:
        raise ValueError("tokenizer vocabulary is empty")
    return vocab


def load_model_vocab(model_dir: Path) -> tuple[dict[int, str], dict[str, str], str]:
    """Read either HF tokenizer.json or Qwen-style tiktoken BPE without remote code."""
    model_dir = Path(model_dir)
    tokenizer_json = model_dir / "tokenizer.json"
    tiktoken_model = model_dir / "tiktoken.model"
    tokenizer_config = model_dir / "tokenizer_config.json"

    if tokenizer_json.is_file():
        vocab = load_vocab(tokenizer_json)
        tokenizer_format = "huggingface_tokenizer_json"
        tokenizer_files = {"tokenizer.json": sha256_file(tokenizer_json)}
        if tokenizer_config.is_file():
            tokenizer_files["tokenizer_config.json"] = sha256_file(tokenizer_config)
        special_map = model_dir / "special_tokens_map.json"
        if special_map.is_file():
            tokenizer_files["special_tokens_map.json"] = sha256_file(special_map)
    elif tiktoken_model.is_file() and tokenizer_config.is_file():
        from tiktoken.load import load_tiktoken_bpe

        mergeable_ranks = load_tiktoken_bpe(str(tiktoken_model))
        vocab = {}
        for token_bytes, token_id in mergeable_ranks.items():
            if isinstance(token_id, bool) or not isinstance(token_id, int) or token_id < 0:
                raise ValueError("tiktoken.model has an invalid token rank")
            if token_id in vocab:
                raise ValueError(f"duplicate tiktoken rank: {token_id}")
            # Hex preserves the exact byte sequence even for invalid UTF-8 BPE pieces.
            vocab[token_id] = "bytes:" + bytes(token_bytes).hex()

        tokenizer_config_data = load_json(tokenizer_config)
        added = tokenizer_config_data.get("added_tokens_decoder") or {}
        if not isinstance(added, dict):
            raise ValueError("tokenizer_config.json added_tokens_decoder must be an object")

        model_config = load_json(model_dir / "config.json")
        config_sources = [model_config]
        for section in ("text_config", "language_config", "llm_config"):
            nested = model_config.get(section)
            if isinstance(nested, dict):
                config_sources.append(nested)
        declared_vocab_size = next(
            (source["vocab_size"] for source in config_sources
             if isinstance(source.get("vocab_size"), int) and not isinstance(source.get("vocab_size"), bool)),
            None,
        )
        base_vocab_size = len(mergeable_ranks)
        ranks = list(mergeable_ranks.values())
        if not ranks or min(ranks) != 0 or max(ranks) + 1 != base_vocab_size:
            raise ValueError("tiktoken BPE ranks must be unique and contiguous from zero")
        if declared_vocab_size is None or declared_vocab_size < base_vocab_size:
            raise ValueError("config.json must declare a vocab_size >= the tiktoken BPE rank count")

        known_specials: dict[int, str] = {}
        for raw_id, item in added.items():
            try:
                token_id = int(raw_id)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"invalid added-token ID: {raw_id!r}") from exc
            if (
                token_id < base_vocab_size or token_id >= declared_vocab_size
                or not isinstance(item, dict) or not isinstance(item.get("content"), str)
            ):
                raise ValueError(f"malformed or out-of-range added-token entry for ID {raw_id!r}")
            if token_id in known_specials:
                raise ValueError(f"duplicate added-token ID: {token_id}")
            known_specials[token_id] = item["content"]

        # The official Qwen4 tokenizer reserves the entire post-BPE ID range.
        # Named added tokens keep their upstream content; unnamed slots receive
        # deterministic reserved-token names, matching the reference tokenizer.
        for token_id in range(base_vocab_size, declared_vocab_size):
            token_repr = (
                "special:" + known_specials[token_id]
                if token_id in known_specials
                else f"reserved:<|reserved_token_{token_id}|>"
            )
            vocab[token_id] = token_repr

        tokenizer_format = "tiktoken_bpe_plus_named_and_reserved_special_tokens"
        tokenizer_files = {
            "tiktoken.model": sha256_file(tiktoken_model),
            "tokenizer_config.json": sha256_file(tokenizer_config),
        }
        special_map = model_dir / "special_tokens_map.json"
        if special_map.is_file():
            tokenizer_files["special_tokens_map.json"] = sha256_file(special_map)
    else:
        raise FileNotFoundError(
            f"{model_dir}: supported tokenizer files not found; expected tokenizer.json, "
            "or tiktoken.model plus tokenizer_config.json"
        )

    if not vocab:
        raise ValueError("tokenizer vocabulary is empty")
    return vocab, tokenizer_files, tokenizer_format


def inspect_model_metadata(model_dir: Path) -> dict[str, Any]:
    config_path = model_dir / "config.json"
    config = load_json(config_path)
    vocab, tokenizer_files, tokenizer_format = load_model_vocab(model_dir)
    ordered_vocab = [[token_id, vocab[token_id]] for token_id in sorted(vocab)]

    # Some multimodal repositories nest language dimensions under text_config.
    config_sources = [config]
    for section in ("text_config", "language_config", "llm_config"):
        nested = config.get(section)
        if isinstance(nested, dict):
            config_sources.append(nested)

    config_signature = {}
    for canonical, aliases in CONFIG_ALIASES.items():
        for source in config_sources:
            found = False
            for alias in aliases:
                if alias in source:
                    config_signature[canonical] = source[alias]
                    found = True
                    break
            if found:
                break
    declared_vocab_size = config_signature.get("vocab_size")
    if (
        isinstance(declared_vocab_size, int) and not isinstance(declared_vocab_size, bool)
        and len(vocab) != declared_vocab_size
    ):
        raise ValueError(
            f"tokenizer vocabulary has {len(vocab)} IDs but model config declares {declared_vocab_size}"
        )

    return {
        "config": config,
        "config_sha256": sha256_file(config_path),
        "tokenizer_sha256": sha256_json(tokenizer_files),
        "tokenizer_file_hashes": tokenizer_files,
        "tokenizer_format": tokenizer_format,
        "vocab_sha256": sha256_json(ordered_vocab),
        "vocab_entries": len(vocab),
        "vocab_max_id": max(vocab),
        "vocab": vocab,
        "architecture_signature": config_signature,
    }

def compare_models(source: Mapping[str, Any], target: Mapping[str, Any],
                   source_model_id: str, source_revision: str,
                   target_model_id: str, target_revision: str) -> dict[str, Any]:
    source_sig = source["architecture_signature"]
    target_sig = target["architecture_signature"]
    compared = sorted(set(source_sig) | set(target_sig))
    differences = {
        key: {"source": source_sig.get(key), "target": target_sig.get(key)}
        for key in compared if source_sig.get(key) != target_sig.get(key)
    }
    required = ("model_type", "hidden_size", "num_hidden_layers", "num_attention_heads", "vocab_size")
    required_present = all(key in source_sig and key in target_sig for key in required)
    shape_compatible = required_present and not differences
    same_tokenizer = source["tokenizer_sha256"] == target["tokenizer_sha256"]
    identical_checkpoint = (
        source_model_id == target_model_id and source_revision == target_revision
        and shape_compatible and same_tokenizer
    )
    if identical_checkpoint:
        classification = "IDENTICAL_CHECKPOINT"
    elif shape_compatible and same_tokenizer:
        classification = "STRUCTURAL_MATCH_ONLY_NOT_PROOF_OF_WEIGHT_ALIGNMENT"
    else:
        classification = "READ_ONLY_ANALYSIS_ONLY"
    return {
        "classification": classification,
        "architecture_fields_compared": compared,
        "architecture_differences": differences,
        "required_architecture_fields_present": required_present,
        "architecture_shape_compatible": shape_compatible,
        "tokenizer_byte_fingerprint_match": same_tokenizer,
        "source_and_target_are_same_pinned_checkpoint": identical_checkpoint,
        "direct_weight_copy_allowed": identical_checkpoint,
        "warning": (
            "Equal tensor shapes and equal token strings do not align independently trained "
            "models' hidden-state coordinate systems. No cross-model tensor transplant is authorized."
        ),
    }


def _parse_safetensors_header(stream: BinaryIO, path: Path) -> tuple[dict[str, Any], int, int]:
    prefix = stream.read(8)
    if len(prefix) != 8:
        raise ValueError(f"{path}: truncated Safetensors length prefix")
    header_length = struct.unpack("<Q", prefix)[0]
    file_size = path.stat().st_size
    if header_length < 2 or header_length > min(file_size - 8, 100 * 1024 * 1024):
        raise ValueError(f"{path}: invalid Safetensors header length {header_length}")
    raw_header = stream.read(header_length)
    if len(raw_header) != header_length:
        raise ValueError(f"{path}: truncated Safetensors header")
    try:
        header = json.loads(raw_header.decode("utf-8").rstrip(" "))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{path}: malformed Safetensors JSON header") from exc
    if not isinstance(header, dict):
        raise ValueError(f"{path}: Safetensors header is not an object")
    data_start = 8 + header_length
    return header, data_start, file_size - data_start


def _shape_numel(shape: Any, key: str) -> int:
    if not isinstance(shape, list) or any(isinstance(dim, bool) or not isinstance(dim, int) or dim < 0 for dim in shape):
        raise ValueError(f"{key}: invalid tensor shape")
    count = 1
    for dim in shape:
        count *= dim
    return count


def read_safetensors_shard(path: Path, *, chunk_bytes: int) -> dict[str, Any]:
    """Hash every tensor by bounded sequential reads; never materialize a tensor."""
    if chunk_bytes < 1:
        raise ValueError("chunk_bytes must be a positive integer")
    path = Path(path)
    tensor_reports = []
    segments = []
    with path.open("rb") as stream:
        header, data_start, data_size = _parse_safetensors_header(stream, path)
        for key, metadata in header.items():
            if key == "__metadata__":
                continue
            if not isinstance(metadata, dict):
                raise ValueError(f"{path}:{key}: invalid tensor metadata")
            dtype = metadata.get("dtype")
            if dtype not in DTYPE_BYTES:
                raise ValueError(f"{path}:{key}: unsupported Safetensors dtype {dtype!r}")
            shape = metadata.get("shape")
            numel = _shape_numel(shape, key)
            offsets = metadata.get("data_offsets")
            if not isinstance(offsets, list) or len(offsets) != 2:
                raise ValueError(f"{path}:{key}: invalid data_offsets")
            start, end = offsets
            if any(isinstance(v, bool) or not isinstance(v, int) for v in offsets):
                raise ValueError(f"{path}:{key}: non-integer data_offsets")
            expected_bytes = numel * DTYPE_BYTES[dtype]
            if start < 0 or end < start or end > data_size or end - start != expected_bytes:
                raise ValueError(f"{path}:{key}: tensor byte range/shape mismatch")
            if end > start:
                segments.append((start, end, key))
            layer_match = LAYER_RE.search(key)
            tensor_reports.append({
                "name": key,
                "shape": shape,
                "dtype": dtype,
                "bytes": expected_bytes,
                "data_offset": [start, end],
                "layer_index": int(layer_match.group(1)) if layer_match else None,
                "role_hint": (
                    "token_embedding_candidate"
                    if any(term in key.casefold() for term in ("embed_tokens", "word_embeddings", "tok_embeddings", ".wte."))
                    else "output_head_candidate" if "lm_head" in key.casefold() else "other"
                ),
                "_digest": hashlib.sha256(),
                "_chunks": [],
            })
        segments.sort()
        for previous, current in zip(segments, segments[1:]):
            if current[0] < previous[1]:
                raise ValueError(f"{path}: overlapping tensor byte ranges: {previous[2]} and {current[2]}")

        for report in tensor_reports:
            start, end = report["data_offset"]
            tensor_digest = report["_digest"]
            relative = 0
            while relative < end - start:
                amount = min(chunk_bytes, end - start - relative)
                stream.seek(data_start + start + relative)
                block = stream.read(amount)
                if len(block) != amount:
                    raise ValueError(f"{path}:{report['name']}: truncated tensor payload")
                tensor_digest.update(block)
                report["_chunks"].append({
                    "offset": relative,
                    "bytes": amount,
                    "sha256": hashlib.sha256(block).hexdigest(),
                })
                relative += amount
            report["sha256"] = tensor_digest.hexdigest()
            report["chunks"] = report.pop("_chunks")
            report.pop("_digest", None)

    return {
        "file": path.name,
        "file_bytes": path.stat().st_size,
        "file_sha256": sha256_file(path),
        "tensor_count": len(tensor_reports),
        "tensors": tensor_reports,
        "data_bytes": data_size,
    }


def _load_weight_index(model_dir: Path, available_files: list[str]) -> tuple[dict[str, list[str]], list[str]]:
    index_paths = sorted(model_dir.glob("*.safetensors.index.json"))
    if len(index_paths) > 1:
        raise ValueError("multiple Safetensors index files found; specify a single model checkpoint")
    if index_paths:
        index = load_json(index_paths[0])
        weight_map = index.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError("Safetensors index has no non-empty weight_map")
        mapping: dict[str, list[str]] = {}
        for key, filename in weight_map.items():
            if not isinstance(key, str) or not isinstance(filename, str):
                raise ValueError("Safetensors weight_map contains invalid entries")
            if Path(filename).name != filename or not filename.endswith(".safetensors"):
                raise ValueError(f"unsafe or unsupported weight shard path: {filename}")
            mapping.setdefault(filename, []).append(key)
        missing = sorted(set(mapping) - set(available_files))
        if missing:
            raise FileNotFoundError("indexed weight shards missing from repository: " + ", ".join(missing))
        return mapping, sorted(mapping)
    shards = sorted(name for name in available_files if name.endswith(".safetensors"))
    if not shards:
        raise FileNotFoundError("no Safetensors weight shards found; pickle-based .bin weights are intentionally unsupported")
    return {}, shards


def _model_info_files(repo_id: str, revision: str, token: str | None) -> list[str]:
    from huggingface_hub import HfApi
    info = HfApi(token=token).model_info(repo_id=repo_id, revision=revision, files_metadata=True)
    return sorted(item.rfilename for item in (info.siblings or []))


def download_metadata(repo_id: str, revision: str, token: str | None) -> tuple[Path, list[str]]:
    from huggingface_hub import snapshot_download
    files = _model_info_files(repo_id, revision, token)
    tokenizer_json_present = "tokenizer.json" in files
    tiktoken_present = "tiktoken.model" in files and "tokenizer_config.json" in files
    if "config.json" not in files or not (tokenizer_json_present or tiktoken_present):
        raise ValueError(
            f"{repo_id}@{revision} must publish config.json and either tokenizer.json "
            "or tiktoken.model plus tokenizer_config.json; no remote custom code will be executed"
        )
    directory = Path(snapshot_download(
        repo_id=repo_id, revision=revision, token=token,
        allow_patterns=METADATA_PATTERNS,
    ))
    return directory, files


def _byte_to_unicode_map() -> dict[int, str]:
    """Reproduce the lossless byte-to-unicode view used by GPT-2-style BPE tokenizers."""
    byte_values = list(range(ord("!"), ord("~") + 1))
    byte_values += list(range(ord("¡"), ord("¬") + 1))
    byte_values += list(range(ord("®"), ord("ÿ") + 1))
    codepoints = list(byte_values)
    extra = 0
    for value in range(256):
        if value not in byte_values:
            byte_values.append(value)
            codepoints.append(256 + extra)
            extra += 1
    return {value: chr(codepoint) for value, codepoint in zip(byte_values, codepoints)}


_BYTE_TO_UNICODE = _byte_to_unicode_map()


def display_vocab_token(token: str) -> str:
    if token.startswith("bytes:"):
        raw = bytes.fromhex(token[6:])
        return "".join(_BYTE_TO_UNICODE[value] for value in raw)
    if token.startswith("special:"):
        return token[len("special:"):]
    if token.startswith("reserved:"):
        return token[len("reserved:"):]
    return token

def run_reader(args: argparse.Namespace) -> dict[str, Any]:
    if not REVISION_RE.fullmatch(args.source_revision):
        raise ValueError("--source-revision must be an immutable 40-character commit SHA")
    if not REVISION_RE.fullmatch(args.target_revision):
        raise ValueError("--target-revision must be an immutable 40-character commit SHA")
    if args.worker_count < 1 or not 0 <= args.worker_index < args.worker_count:
        raise ValueError("worker index must be in [0, worker_count)")
    if args.chunk_mib < 1 or args.chunk_mib > 1024:
        raise ValueError("--chunk-mib must be between 1 and 1024")
    token = args.token or os.environ.get("HF_TOKEN")

    source_dir, source_files = download_metadata(args.source_model_id, args.source_revision, token)
    target_dir, _ = download_metadata(args.target_model_id, args.target_revision, token)
    source_meta = inspect_model_metadata(source_dir)
    target_meta = inspect_model_metadata(target_dir)
    compatibility = compare_models(
        source_meta, target_meta,
        args.source_model_id, args.source_revision,
        args.target_model_id, args.target_revision,
    )
    index_mapping, shard_names = _load_weight_index(source_dir, source_files)
    assigned = [
        name for position, name in enumerate(shard_names)
        if position % args.worker_count == args.worker_index
    ]

    shard_dir = source_dir
    if assigned:
        from huggingface_hub import snapshot_download
        shard_dir = Path(snapshot_download(
            repo_id=args.source_model_id,
            revision=args.source_revision,
            token=token,
            allow_patterns=assigned,
        ))

    shard_reports = []
    expected_tensor_keys = []
    for name in assigned:
        report = read_safetensors_shard(shard_dir / name, chunk_bytes=args.chunk_mib * 1024 * 1024)
        if index_mapping:
            expected = set(index_mapping[name])
            observed = {tensor["name"] for tensor in report["tensors"]}
            if observed != expected:
                missing = sorted(expected - observed)[:10]
                extra = sorted(observed - expected)[:10]
                raise ValueError(f"{name}: index/header tensor mismatch; missing={missing}, extra={extra}")
            expected_tensor_keys.extend(sorted(expected))
        shard_reports.append(report)

    license_files = sorted(
        name for name in source_files
        if Path(name).name.lower().startswith("license") or Path(name).name.lower() in {"copying", "copyright"}
    )
    vocab_dump_path = None
    vocab_dump_sha256 = None
    if args.worker_index == 0:
        vocab_dump_path = args.output.with_name(args.output.stem + ".vocab.jsonl")
        vocab_dump_path.parent.mkdir(parents=True, exist_ok=True)
        with vocab_dump_path.open("w", encoding="utf-8") as vocab_stream:
            for token_id in sorted(source_meta["vocab"]):
                token_value = source_meta["vocab"][token_id]
                vocab_stream.write(json.dumps({
                    "token_id": token_id,
                    "token": token_value,
                    "display_token": display_vocab_token(token_value),
                }, ensure_ascii=False, separators=(",", ":")) + "\n")
        vocab_dump_sha256 = sha256_file(vocab_dump_path)

    report = {
        "schema_version": 1,
        "reader": "NeuroCore Open-Weight Reader",
        "mode": "INSPECTION_ONLY_NO_MODEL_MUTATION",
        "source": {
            "model_id": args.source_model_id,
            "revision": args.source_revision,
            "config_sha256": source_meta["config_sha256"],
            "tokenizer_sha256": source_meta["tokenizer_sha256"],
            "tokenizer_format": source_meta["tokenizer_format"],
            "tokenizer_file_hashes": source_meta["tokenizer_file_hashes"],
            "vocab_sha256": source_meta["vocab_sha256"],
            "vocab_dump_file": vocab_dump_path.name if vocab_dump_path else None,
            "vocab_dump_sha256": vocab_dump_sha256,
            "vocab_entries": source_meta["vocab_entries"],
            "vocab_max_id": source_meta["vocab_max_id"],
            "architecture_signature": source_meta["architecture_signature"],
            "candidate_license_files": license_files,
        },
        "target": {
            "model_id": args.target_model_id,
            "revision": args.target_revision,
            "config_sha256": target_meta["config_sha256"],
            "tokenizer_sha256": target_meta["tokenizer_sha256"],
            "tokenizer_format": target_meta["tokenizer_format"],
            "tokenizer_file_hashes": target_meta["tokenizer_file_hashes"],
            "vocab_sha256": target_meta["vocab_sha256"],
            "vocab_entries": target_meta["vocab_entries"],
            "architecture_signature": target_meta["architecture_signature"],
        },
        "compatibility": compatibility,
        "parallel_assignment": {
            "worker_index": args.worker_index,
            "worker_count": args.worker_count,
            "expected_shards": shard_names,
            "assigned_shards": assigned,
            "complete": len(assigned) == len(shard_names),
        },
        "weight_summary": {
            "shards_read": len(shard_reports),
            "tensors_read": sum(item["tensor_count"] for item in shard_reports),
            "weight_bytes_read": sum(item["data_bytes"] for item in shard_reports),
            "chunk_mib": args.chunk_mib,
            "indexed_tensor_keys": len(expected_tensor_keys),
            "token_embedding_candidates": [
                tensor["name"]
                for shard in shard_reports for tensor in shard["tensors"]
                if tensor["role_hint"] == "token_embedding_candidate"
                and tensor["shape"] and tensor["shape"][0] == source_meta["architecture_signature"].get("vocab_size")
            ],
        },
        "shards": shard_reports,
        "safety": {
            "remote_code_executed": False,
            "weights_loaded_into_model": False,
            "neurocore_parameters_modified": False,
            "direct_cross_model_weight_copy_performed": False,
            "training_started": False,
            "note": "Vocabulary alignment and raw tensor inspection do not transfer learned behavior. Independent models need a validated conversion or distillation method.",
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Inspect a pinned open model tokenizer and Safetensors weights in bounded-memory chunks.")
    parser.add_argument("--source-model-id", required=True)
    parser.add_argument("--source-revision", required=True, help="immutable 40-character Hugging Face commit SHA")
    parser.add_argument("--target-model-id", default=DHIR_MODEL_ID)
    parser.add_argument("--target-revision", default=DHIR_REVISION)
    parser.add_argument("--worker-count", type=int, default=1)
    parser.add_argument("--worker-index", type=int, default=0, help="zero-based shard worker index")
    parser.add_argument("--chunk-mib", type=int, default=16, help="maximum bytes read per tensor chunk, in MiB")
    parser.add_argument("--token", default=None, help="optional Hugging Face token; prefer HF_TOKEN environment variable")
    parser.add_argument("--output", type=Path, default=Path("artifacts/open-weight-reader/report.json"))
    return parser


def main() -> int:
    args = build_parser().parse_args()
    report = run_reader(args)
    print(json.dumps({
        "output": str(args.output),
        "source": report["source"]["model_id"],
        "revision": report["source"]["revision"],
        "worker": report["parallel_assignment"],
        "weight_summary": report["weight_summary"],
        "compatibility": report["compatibility"]["classification"],
        "training_started": report["safety"]["training_started"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
