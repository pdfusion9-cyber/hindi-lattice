"""Autonomous, fail-closed intake and vocabulary alignment for NeuroCore.

This module inspects local Hugging Face-style checkpoints without executing
remote Python code. It only permits direct tensor transfer when architecture
and tokenizer identities are exact; all other model families are routed to
teacher-sequence distillation or an explicitly reviewed embedding alignment.
"""
from __future__ import annotations

import hashlib
import json
import math
import unicodedata
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch


_ARCH_KEYS = (
    "model_type", "architectures", "hidden_size", "n_embd", "d_model",
    "intermediate_size", "num_hidden_layers", "n_layer", "num_layers",
    "num_attention_heads", "n_head", "num_key_value_heads", "head_dim",
    "vocab_size", "max_position_embeddings", "tie_word_embeddings",
    "hidden_act", "rope_theta",
)


def _canonical_sha256(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_tokenizer_vocab(root: Path) -> dict[str, int] | None:
    tokenizer_json = root / "tokenizer.json"
    if tokenizer_json.is_file():
        payload = json.loads(tokenizer_json.read_text(encoding="utf-8"))
        model_vocab = payload.get("model", {}).get("vocab")
        vocab: dict[str, int] = {}
        if isinstance(model_vocab, dict):
            vocab.update({str(token): int(index) for token, index in model_vocab.items()})
        for item in payload.get("added_tokens", []):
            if isinstance(item, dict) and "content" in item and "id" in item:
                vocab[str(item["content"])] = int(item["id"])
        if vocab:
            return vocab
    vocab_json = root / "vocab.json"
    if vocab_json.is_file():
        payload = json.loads(vocab_json.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            return {str(token): int(index) for token, index in payload.items()}
    return None


def architecture_signature(config: Mapping[str, Any]) -> dict[str, Any]:
    """Keep only structural fields; ignore local paths and descriptive metadata."""
    signature = {key: config[key] for key in _ARCH_KEYS if key in config}
    if not signature.get("model_type") and not signature.get("architectures"):
        raise ValueError("config does not identify a supported model architecture")
    return signature


def inspect_local_checkpoint(directory: str | Path, *, hash_weight_shards: bool = False) -> dict[str, Any]:
    """Read config/tokenizer/index metadata; never executes model code or pickle."""
    root = Path(directory).resolve()
    config_path = root / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"missing Hugging Face config.json in {root}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    signature = architecture_signature(config)
    vocab = _read_tokenizer_vocab(root)
    tokenizer_files = sorted(
        p for p in root.iterdir()
        if p.is_file() and (
            p.name.startswith("tokenizer") or p.name in
            {"vocab.json", "merges.txt", "special_tokens_map.json"}
        )
    )
    if not tokenizer_files:
        raise FileNotFoundError("checkpoint has no inspectable tokenizer assets")

    index_paths = [root / "model.safetensors.index.json",
                   root / "pytorch_model.safetensors.index.json"]
    shard_names: list[str] = []
    index_path = next((p for p in index_paths if p.is_file()), None)
    if index_path:
        index = json.loads(index_path.read_text(encoding="utf-8"))
        shard_names = sorted(set(index.get("weight_map", {}).values()))
    else:
        shard_names = [p.name for p in sorted(root.glob("*.safetensors"))
                       if not p.name.endswith(".index.json")]
    if not shard_names:
        raise FileNotFoundError("no safetensors weight files found; pickle .bin files are not accepted")

    shards = []
    for name in shard_names:
        path = root / name
        if not path.is_file():
            raise FileNotFoundError(f"weight shard listed but missing: {name}")
        item = {"name": name, "bytes": path.stat().st_size}
        if hash_weight_shards:
            item["sha256"] = sha256_file(path)
        shards.append(item)

    tokenizer_hashes = {p.name: sha256_file(p) for p in tokenizer_files}
    vocab_fingerprint = None
    if vocab is not None:
        vocab_fingerprint = _canonical_sha256(
            sorted([[token, index] for token, index in vocab.items()],
                   key=lambda item: (item[1], item[0]))
        )
    return {
        "status": "LOCAL_CHECKPOINT_INSPECTED",
        "root": str(root),
        "architecture": signature,
        "architecture_fingerprint": _canonical_sha256(signature),
        "tokenizer_vocab_size": len(vocab) if vocab is not None else config.get("vocab_size"),
        "tokenizer_vocab": vocab,
        "tokenizer_vocab_fingerprint": vocab_fingerprint,
        "config_sha256": sha256_file(config_path),
        "tokenizer_file_sha256": tokenizer_hashes,
        "weight_shards": shards,
        "remote_code_executed": False,
        "pickle_weights_loaded": False,
    }


def align_vocabularies(source_vocab: Mapping[str, int],
                       target_vocab: Mapping[str, int]) -> dict[str, Any]:
    """Match lexical strings, preferring exact matches and avoiding collisions.

    Target token IDs are never changed. Normalized matches are accepted only
    when the normalized spelling is unique on both sides.
    """
    source_items = {str(token): int(index) for token, index in source_vocab.items()}
    target_items = {str(token): int(index) for token, index in target_vocab.items()}
    target_by_normalized: dict[str, list[tuple[str, int]]] = {}
    source_by_normalized: dict[str, list[tuple[str, int]]] = {}
    for token, index in target_items.items():
        target_by_normalized.setdefault(unicodedata.normalize("NFKC", token), []).append((token, index))
    for token, index in source_items.items():
        source_by_normalized.setdefault(unicodedata.normalize("NFKC", token), []).append((token, index))

    pairs: list[dict[str, Any]] = []
    used_source: set[int] = set()
    used_target: set[int] = set()
    for token, source_id in sorted(source_items.items(), key=lambda x: (x[1], x[0])):
        if token in target_items:
            target_id = target_items[token]
            if source_id not in used_source and target_id not in used_target:
                pairs.append({"token": token, "source_id": source_id,
                              "target_id": target_id, "match": "exact"})
                used_source.add(source_id)
                used_target.add(target_id)
                continue
        normalized = unicodedata.normalize("NFKC", token)
        src_group = source_by_normalized.get(normalized, [])
        tgt_group = target_by_normalized.get(normalized, [])
        if (len(src_group) == 1 and len(tgt_group) == 1
                and source_id not in used_source and tgt_group[0][1] not in used_target):
            pairs.append({"token": token, "target_token": tgt_group[0][0],
                          "source_id": source_id, "target_id": tgt_group[0][1],
                          "match": "unicode_nfkc"})
            used_source.add(source_id)
            used_target.add(tgt_group[0][1])

    return {
        "matched_count": len(pairs),
        "exact_matches": sum(x["match"] == "exact" for x in pairs),
        "normalized_matches": sum(x["match"] == "unicode_nfkc" for x in pairs),
        "source_only_count": len(set(source_items.values()) - used_source),
        "target_only_count": len(set(target_items.values()) - used_target),
        "source_to_target_ids": {str(x["source_id"]): x["target_id"] for x in pairs},
        "pairs": pairs,
        "target_ids_preserved": True,
    }


def choose_transfer_path(source: Mapping[str, Any],
                         target: Mapping[str, Any]) -> dict[str, Any]:
    """Choose safe transfer; never infer tensor equivalence from matching widths."""
    same_arch = source.get("architecture_fingerprint") == target.get("architecture_fingerprint")
    same_vocab = source.get("tokenizer_vocab_fingerprint") == target.get("tokenizer_vocab_fingerprint")
    if same_arch and same_vocab:
        return {"status": "DIRECT_IMPORT_CANDIDATE", "transfer_path": "DIRECT_IMPORT",
                "allowed_after_explicit_tensor_map": True,
                "reason": "architecture and tokenizer fingerprints are identical"}
    return {
        "status": "SEQUENCE_DISTILLATION_REQUIRED",
        "transfer_path": "SEQUENCE_DISTILLATION",
        "allowed": True,
        "raw_cross_model_tensor_copy": False,
        "vocabulary_alignment_available": bool(source.get("tokenizer_vocab")
                                                and target.get("tokenizer_vocab")),
        "reason": "different architecture/tokenizer fingerprints; preserve source model semantics and re-tokenize teacher targets",
    }


def fit_embedding_projection(source_embeddings: torch.Tensor,
                             target_embeddings: torch.Tensor,
                             alignment: Mapping[str, Any], *,
                             min_shared_tokens: int = 256,
                             max_samples: int = 16384,
                             ridge: float = 1e-4) -> dict[str, Any]:
    """Fit source embedding -> target embedding ridge map from shared words.

    This is an initialization aid for new vocabulary rows, not proof that full
    transformer layers or logits are interchangeable.
    """
    if source_embeddings.ndim != 2 or target_embeddings.ndim != 2:
        raise ValueError("embedding matrices must be rank-2")
    pairs = alignment.get("pairs", [])
    valid = [p for p in pairs if 0 <= int(p["source_id"]) < source_embeddings.shape[0]
             and 0 <= int(p["target_id"]) < target_embeddings.shape[0]]
    if len(valid) < min_shared_tokens:
        raise ValueError(f"at least {min_shared_tokens} shared tokens are required; found {len(valid)}")
    valid.sort(key=lambda p: (int(p["target_id"]), int(p["source_id"])))
    if len(valid) > max_samples:
        stride = max(1, len(valid) // max_samples)
        valid = valid[::stride][:max_samples]
    source_ids = torch.tensor([int(p["source_id"]) for p in valid], dtype=torch.long)
    target_ids = torch.tensor([int(p["target_id"]) for p in valid], dtype=torch.long)
    x = source_embeddings.detach().to(device="cpu", dtype=torch.float32).index_select(0, source_ids)
    y = target_embeddings.detach().to(device="cpu", dtype=torch.float32).index_select(0, target_ids)
    x_mean, y_mean = x.mean(dim=0), y.mean(dim=0)
    xc, yc = x - x_mean, y - y_mean
    gram = xc.T @ xc
    scale = float(torch.trace(gram).item()) / max(1, gram.shape[0])
    reg = max(1e-8, ridge * scale)
    projection = torch.linalg.solve(gram + reg * torch.eye(gram.shape[0]), xc.T @ yc)
    bias = y_mean - x_mean @ projection
    predicted = x @ projection + bias
    rel_rmse = float(torch.mean((predicted - y).pow(2)).sqrt()
                     / torch.mean(y.pow(2)).sqrt().clamp_min(1e-8))
    cosine = torch.nn.functional.cosine_similarity(predicted, y, dim=-1).mean().item()
    return {
        "projection": projection,
        "bias": bias,
        "shared_tokens_used": len(valid),
        "relative_rmse": rel_rmse,
        "mean_cosine_similarity": float(cosine),
        "source_hidden_size": int(source_embeddings.shape[1]),
        "target_hidden_size": int(target_embeddings.shape[1]),
        "method": "ridge_regression_shared_vocabulary",
    }


def _is_lexical_token(token: str) -> bool:
    if not token or len(token) > 48 or any(ch.isspace() for ch in token):
        return False
    if token.startswith(("<", ">", "▁", "Ġ", "##", "[", "]")):
        return False
    return any(ch.isalnum() or unicodedata.category(ch).startswith("M") for ch in token)


def extend_student_vocabulary(tokenizer: Any, student_model: Any,
                              source_vocab: Mapping[str, int], *,
                              source_embeddings: torch.Tensor | None = None,
                              embedding_projection: torch.Tensor | None = None,
                              embedding_bias: torch.Tensor | None = None,
                              max_new_tokens: int = 2048) -> dict[str, Any]:
    """Append reviewed lexical tokens and resize the student before quantization.

    Existing target IDs and rows are preserved. New rows use a projected source
    embedding only when a projection is explicitly supplied; otherwise they are
    initialized from the student's existing subword rows.
    """
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be positive")
    get_vocab = getattr(tokenizer, "get_vocab", None)
    add_tokens = getattr(tokenizer, "add_tokens", None)
    if not callable(get_vocab) or not callable(add_tokens):
        raise TypeError("tokenizer must expose get_vocab() and add_tokens()")
    if not callable(getattr(student_model, "resize_token_embeddings", None)):
        raise TypeError("student model must expose resize_token_embeddings()")
    input_module = student_model.get_input_embeddings()
    if input_module is None or not hasattr(input_module, "weight"):
        raise TypeError("student input embedding must be a dense weight matrix; expand before ternary packing")

    old_vocab = {str(k): int(v) for k, v in get_vocab().items()}
    old_size = len(tokenizer)
    old_weight = input_module.weight.detach().clone()
    if old_weight.shape[0] != old_size:
        raise ValueError("student tokenizer and embedding row counts disagree")
    if source_embeddings is not None:
        if source_embeddings.ndim != 2 or source_embeddings.shape[0] <= max(source_vocab.values(), default=-1):
            raise ValueError("source embedding matrix does not cover source vocabulary IDs")
        if embedding_projection is not None:
            if embedding_projection.shape != (source_embeddings.shape[1], old_weight.shape[1]):
                raise ValueError("embedding projection has incompatible dimensions")
            if embedding_bias is not None and embedding_bias.shape != (old_weight.shape[1],):
                raise ValueError("embedding projection bias has incompatible dimensions")

    candidates = []
    for token, source_id in sorted(source_vocab.items(), key=lambda item: (int(item[1]), str(item[0]))):
        token = str(token)
        if token in old_vocab or not _is_lexical_token(token):
            continue
        candidates.append((token, int(source_id)))
        if len(candidates) >= max_new_tokens:
            break

    # Preserve target-subword decompositions before adding each new token.
    decompositions = {}
    for token, _ in candidates:
        try:
            ids = tokenizer.encode(token, add_special_tokens=False)
        except Exception:
            ids = []
        decompositions[token] = [int(i) for i in ids if 0 <= int(i) < old_size]

    tokens = [token for token, _ in candidates]
    added = int(add_tokens(tokens, special_tokens=False)) if tokens else 0
    new_vocab = {str(k): int(v) for k, v in get_vocab().items()}
    for token, old_id in old_vocab.items():
        if new_vocab.get(token) != old_id:
            raise RuntimeError(f"existing NeuroCore token ID changed during expansion: {token!r}")
    if len(tokenizer) != len(new_vocab):
        raise RuntimeError("tokenizer length does not match its vocabulary map")

    student_model.resize_token_embeddings(len(tokenizer))
    new_input = student_model.get_input_embeddings().weight
    with torch.no_grad():
        # Resizing must not perturb any existing NeuroCore embedding row.
        if not torch.equal(new_input[:old_size].to(old_weight.dtype), old_weight):
            new_input[:old_size].copy_(old_weight.to(device=new_input.device, dtype=new_input.dtype))
        for token, source_id in candidates:
            target_id = new_vocab.get(token)
            if target_id is None or target_id < old_size:
                continue
            if source_embeddings is not None and embedding_projection is not None:
                vector = source_embeddings[int(source_id)].detach().to(device="cpu", dtype=torch.float32)
                vector = vector @ embedding_projection.to(torch.float32)
                if embedding_bias is not None:
                    vector = vector + embedding_bias.to(torch.float32)
                new_input[target_id].copy_(vector.to(device=new_input.device, dtype=new_input.dtype))
            else:
                pieces = decompositions[token]
                if pieces:
                    seed = old_weight.index_select(0, torch.tensor(pieces)).mean(dim=0)
                else:
                    seed = old_weight.mean(dim=0)
                new_input[target_id].copy_(seed.to(device=new_input.device, dtype=new_input.dtype))

        output_module = student_model.get_output_embeddings() if hasattr(student_model, "get_output_embeddings") else None
        tied = output_module is not None and output_module.weight.data_ptr() == new_input.data_ptr()
        if output_module is not None and not tied and output_module.weight.shape[0] == len(tokenizer):
            # A conservative initialization; subsequent native training/distillation must calibrate it.
            for token, _ in candidates:
                target_id = new_vocab.get(token)
                if target_id is not None and target_id >= old_size:
                    output_module.weight[target_id].copy_(new_input[target_id].to(output_module.weight.dtype))
            if getattr(output_module, "bias", None) is not None:
                output_module.bias[old_size:].zero_()

    return {
        "status": "VOCABULARY_EXPANDED" if added else "VOCABULARY_UNCHANGED",
        "old_vocab_size": old_size,
        "new_vocab_size": len(tokenizer),
        "tokens_added": added,
        "requested_candidates": len(candidates),
        "existing_token_ids_preserved": True,
        "new_token_initialization": (
            "projected_teacher_embeddings" if source_embeddings is not None and embedding_projection is not None
            else "student_subword_mean"
        ),
        "tokenizer_vocab_fingerprint": _canonical_sha256(
            sorted([[token, index] for token, index in new_vocab.items()],
                   key=lambda item: (item[1], item[0]))
        ),
        "must_retrain_or_distil_new_rows": True,
        "must_run_before_ternary_packing": True,
    }
