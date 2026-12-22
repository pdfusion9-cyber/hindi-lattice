"""Full vocabulary vector precomputation and lazy compositional reuse."""
from __future__ import annotations
from collections import OrderedDict
import hashlib, json, math, re
from pathlib import Path
from typing import Any, Mapping, Sequence
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from neurocore_tokenizer import tokenizer_vocab_sha256

SCHEMA_VERSION = 1

def _weight(embedding):
    value = getattr(embedding, "weight", embedding)
    if not isinstance(value, torch.Tensor) or value.ndim != 2:
        raise TypeError("embedding must expose a [vocab, hidden] weight tensor")
    return value

def _tokens_by_id(tokenizer):
    vocab = tokenizer.get_vocab()
    size = len(tokenizer)
    if not isinstance(vocab, Mapping) or len(vocab) != size:
        raise ValueError("tokenizer vocabulary size mismatch")
    values = [None] * size
    for token, raw_id in vocab.items():
        token_id = int(raw_id)
        if not 0 <= token_id < size or values[token_id] is not None:
            raise ValueError("tokenizer IDs must be unique and contiguous")
        values[token_id] = str(token)
    if any(item is None for item in values):
        raise ValueError("tokenizer vocabulary has unassigned IDs")
    return values

def _ids(value):
    if isinstance(value, Mapping):
        value = value.get("input_ids")
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().reshape(-1).tolist()
    elif value and isinstance(value[0], (list, tuple)):
        if len(value) != 1:
            raise ValueError("only one token sequence is supported")
        value = value[0]
    if value is None:
        raise ValueError("input_ids missing")
    return [int(item) for item in value]

def _json_bytes(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")

class VocabularyComputationBank:
    """Full-vocabulary int8 unit-vector index plus bounded token-ID caches."""

    def __init__(self, directory, *, model_id, model_revision, tokenizer,
                 composition_cache_entries=512, bucket_cache_entries=12):
        self.root = Path(directory).expanduser().resolve()
        manifest_path = self.root / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError("vocabulary computation bank manifest missing")
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if self.manifest.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("unsupported vocabulary computation bank schema")
        if self.manifest.get("model_id") != model_id:
            raise ValueError("vocabulary bank model ID mismatch")
        if self.manifest.get("model_revision") != model_revision:
            raise ValueError("vocabulary bank revision mismatch")
        self.vocab_sha = tokenizer_vocab_sha256(tokenizer)
        if self.manifest.get("tokenizer_vocab_sha256") != self.vocab_sha:
            raise ValueError("vocabulary bank tokenizer fingerprint mismatch")
        self.tokens = json.loads((self.root / "tokens.json").read_text(encoding="utf-8"))
        self.vocab_size = int(self.manifest["vocab_size"])
        self.hidden_size = int(self.manifest["hidden_size"])
        self.bucket_bits = int(self.manifest["bucket_bits"])
        if len(self.tokens) != self.vocab_size or not 4 <= self.bucket_bits <= 12:
            raise ValueError("vocabulary bank dimensions invalid")
        self.model_id, self.model_revision = model_id, model_revision
        self.special_ids = {int(x) for x in self.manifest.get("special_token_ids", [])}
        self.projection = load_file(str(self.root / "projection.safetensors"), device="cpu")["projection"].float()
        if tuple(self.projection.shape) != (self.hidden_size, self.bucket_bits):
            raise ValueError("projection dimensions mismatch")
        self.composition_cache = OrderedDict()
        self.tokenization_cache = OrderedDict()
        self.bucket_cache = OrderedDict()
        self.composition_limit = int(composition_cache_entries)
        self.bucket_limit = int(bucket_cache_entries)
        if min(self.composition_limit, self.bucket_limit) < 1:
            raise ValueError("cache limits must be positive")
        self.bound_embedding_version = None
        self.counters = {"composition_hits": 0, "composition_misses": 0,
                         "tokenization_hits": 0, "tokenization_misses": 0,
                         "bucket_hits": 0, "bucket_misses": 0, "neighbour_queries": 0}

    @classmethod
    def build(cls, embedding, tokenizer, directory, *, model_id, model_revision,
              bucket_bits=8, chunk_size=1024, seed=20261222, threads=4):
        weight = _weight(embedding)
        if weight.requires_grad:
            raise ValueError("precomputation requires frozen embeddings")
        if not 4 <= int(bucket_bits) <= 12 or int(chunk_size) < 1 or not 1 <= int(threads) <= 32:
            raise ValueError("invalid bucket, chunk or CPU thread setting")
        if not model_id or not re.fullmatch(r"[0-9a-f]{40}", str(model_revision)):
            raise ValueError("model ID and immutable revision are required")
        tokens = _tokens_by_id(tokenizer)
        vocab_size, hidden = map(int, weight.shape)
        if vocab_size != len(tokens):
            raise ValueError("tokenizer and embedding table row counts differ")
        root = Path(directory).expanduser().resolve()
        if root.exists() and any(root.iterdir()):
            mp = root / "manifest.json"
            if mp.is_file():
                previous = json.loads(mp.read_text(encoding="utf-8"))
                if (previous.get("model_id") == model_id
                    and previous.get("model_revision") == model_revision
                    and previous.get("tokenizer_vocab_sha256") == tokenizer_vocab_sha256(tokenizer)
                    and previous.get("hidden_size") == hidden
                    and previous.get("bucket_bits") == int(bucket_bits)):
                    return {"status": "ALREADY_PRECOMPUTED_MATCHING_IDENTITY", **previous}
            raise FileExistsError("bank output directory is non-empty and identity differs")
        root.mkdir(parents=True, exist_ok=True)
        torch.set_num_threads(int(threads))
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        projection = F.normalize(torch.randn(hidden, int(bucket_bits), generator=gen), p=2, dim=0)
        buckets = [[] for _ in range(1 << int(bucket_bits))]
        for start in range(0, vocab_size, int(chunk_size)):
            end = min(vocab_size, start + int(chunk_size))
            ix = torch.arange(start, end, device=weight.device)
            rows = weight.detach().index_select(0, ix).to("cpu", torch.float32)
            unit = F.normalize(rows, p=2, dim=1, eps=1e-12)
            bits = unit.matmul(projection) >= 0
            signatures = torch.zeros(end - start, dtype=torch.int64)
            for bit in range(int(bucket_bits)):
                signatures |= bits[:, bit].long() << bit
            for offset, bucket_id in enumerate(signatures.tolist()):
                buckets[int(bucket_id)].append(start + offset)
        save_file({"projection": projection.contiguous()}, str(root / "projection.safetensors"))
        (root / "tokens.json").write_text(
            json.dumps(tokens, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
        vector_bytes, written = 0, 0
        for bucket_id, token_ids in enumerate(buckets):
            if not token_ids:
                continue
            ix = torch.tensor(token_ids, dtype=torch.long, device=weight.device)
            rows = weight.detach().index_select(0, ix).to("cpu", torch.float32)
            unit = F.normalize(rows, p=2, dim=1, eps=1e-12)
            q = torch.round(unit * 127).clamp(-127, 127).to(torch.int8)
            path = root / ("bucket_%04d.safetensors" % bucket_id)
            save_file({"token_ids": ix.cpu().to(torch.int32), "unit_vectors_int8": q.contiguous()},
                      str(path), metadata={"model_revision": model_revision, "bucket_id": str(bucket_id)})
            vector_bytes += path.stat().st_size
            written += len(token_ids)
        if written != vocab_size:
            raise AssertionError("full vocabulary row count mismatch")
        special = sorted({int(x) for x in (getattr(tokenizer, "all_special_ids", []) or [])
                          if 0 <= int(x) < vocab_size})
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "status": "FULL_VOCABULARY_NORMALIZED_VECTOR_BANK_PRECOMPUTED",
            "model_id": model_id, "model_revision": model_revision,
            "tokenizer_vocab_sha256": tokenizer_vocab_sha256(tokenizer),
            "vocab_size": vocab_size, "hidden_size": hidden,
            "source_embedding_dtype": str(weight.dtype),
            "stored_vector_dtype": "int8_normalized_rows_scale_1_over_127",
            "bucket_bits": int(bucket_bits), "bucket_count": 1 << int(bucket_bits),
            "nonempty_bucket_count": sum(bool(x) for x in buckets),
            "precomputed_token_count": written, "special_token_ids": special,
            "projection_seed": int(seed), "vector_bank_bytes": vector_bytes,
            "all_token_pairs_precomputed": False,
            "composition_policy": "lazy_exact_ordered_token_id_sequence_cache",
            "training_policy": {
                "tokenization_ids_reusable": True,
                "trainable_embedding_outputs_keep_autograd": True,
                "trainable_weight_vectors_never_reused_from_frozen_bank": True,
            },
        }
        (root / "manifest.json").write_bytes(_json_bytes(manifest) + b"\n")
        return {"status": manifest["status"], **manifest}

    def validate_embedding(self, embedding):
        weight = _weight(embedding)
        if tuple(weight.shape) != (self.vocab_size, self.hidden_size):
            raise ValueError("embedding shape does not match vocabulary bank")
        version = int(getattr(weight, "_version", 0))
        if self.bound_embedding_version is None:
            self.bound_embedding_version = version
        elif version != self.bound_embedding_version and not weight.requires_grad:
            raise RuntimeError("embedding weights changed after bank attachment; rebuild the bank")
        return weight

    def encode_text(self, text, tokenizer, **kwargs):
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        key = hashlib.sha256(_json_bytes({"vocab": self.vocab_sha, "text": text, "kwargs": kwargs})).hexdigest()
        if key in self.tokenization_cache:
            self.counters["tokenization_hits"] += 1
            self.tokenization_cache.move_to_end(key)
            return list(self.tokenization_cache[key])
        ids = _ids(tokenizer(text, **kwargs))
        if any(x < 0 or x >= self.vocab_size for x in ids):
            raise ValueError("tokenizer emitted an ID outside the bank vocabulary")
        self.tokenization_cache[key] = list(ids)
        self.counters["tokenization_misses"] += 1
        while len(self.tokenization_cache) > 4096:
            self.tokenization_cache.popitem(last=False)
        return ids

    def encode_batch_cached(self, texts: Sequence[str], tokenizer, **kwargs):
        """Reuse deterministic text-to-token IDs in training-data preparation."""
        return [self.encode_text(text, tokenizer, **kwargs) for text in texts]

    def compose_embedding(self, token_ids, embedding, *, mode="mean"):
        if mode not in {"mean", "sum"}:
            raise ValueError("mode must be mean or sum")
        ids = _ids(token_ids)
        if not ids or any(x < 0 or x >= self.vocab_size for x in ids):
            raise ValueError("token sequence is empty or contains an invalid ID")
        weight = self.validate_embedding(embedding)
        key = tuple(ids) + ((-1,) if mode == "mean" else (-2,))
        if weight.requires_grad:
            rows = F.embedding(torch.tensor(ids, device=weight.device), weight)
            return rows.mean(0) if mode == "mean" else rows.sum(0)
        if key in self.composition_cache:
            self.counters["composition_hits"] += 1
            self.composition_cache.move_to_end(key)
            return self.composition_cache[key].to(device=weight.device, dtype=weight.dtype)
        rows = F.embedding(torch.tensor(ids, device=weight.device), weight)
        value = rows.mean(0) if mode == "mean" else rows.sum(0)
        self.counters["composition_misses"] += 1
        self.composition_cache[key] = value.detach().cpu().contiguous()
        while len(self.composition_cache) > self.composition_limit:
            self.composition_cache.popitem(last=False)
        return value

    def _bucket(self, bucket_id):
        if bucket_id in self.bucket_cache:
            self.counters["bucket_hits"] += 1
            self.bucket_cache.move_to_end(bucket_id)
            return self.bucket_cache[bucket_id]
        path = self.root / ("bucket_%04d.safetensors" % bucket_id)
        if not path.is_file():
            return None
        value = load_file(str(path), device="cpu")
        self.bucket_cache[bucket_id] = value
        self.counters["bucket_misses"] += 1
        while len(self.bucket_cache) > self.bucket_limit:
            self.bucket_cache.popitem(last=False)
        return value

    def suggest_related_tokens(self, token_ids, embedding, *, top_k=8, min_similarity=0.20):
        if not 1 <= int(top_k) <= 32 or not math.isfinite(float(min_similarity)):
            raise ValueError("invalid neighbour query bounds")
        weight = self.validate_embedding(embedding)
        if weight.requires_grad:
            raise RuntimeError("neighbour lookup is disabled while embeddings are trainable")
        ids = _ids(token_ids)
        if not ids:
            return []
        query = self.compose_embedding(ids, weight).detach().cpu().float()
        query = F.normalize(query, p=2, dim=0, eps=1e-12)
        bits = query.matmul(self.projection) >= 0
        signature = sum((1 << bit) for bit, flag in enumerate(bits.tolist()) if flag)
        probes = [signature] + [signature ^ (1 << bit) for bit in range(self.bucket_bits)]
        excluded = set(ids) | self.special_ids
        score_parts, id_parts = [], []
        for bucket_id in probes:
            bucket = self._bucket(bucket_id)
            if bucket is None:
                continue
            candidate_ids = bucket["token_ids"].long()
            vectors = bucket["unit_vectors_int8"].float() / 127.0
            scores = vectors.matmul(query)
            mask = torch.tensor([int(x) not in excluded for x in candidate_ids.tolist()])
            if mask.any():
                score_parts.append(scores[mask])
                id_parts.append(candidate_ids[mask])
        self.counters["neighbour_queries"] += 1
        if not score_parts:
            return []
        scores, ids = torch.cat(score_parts), torch.cat(id_parts)
        values, positions = torch.topk(scores, k=min(int(top_k), scores.numel()))
        return [
            {"token_id": int(ids[position]), "token": self.tokens[int(ids[position])],
             "cosine_similarity_approx": round(float(score), 5),
             "status": "APPROXIMATE_VOCABULARY_PROPOSAL_NOT_FACT"}
            for score, position in zip(values.tolist(), positions.tolist())
            if float(score) >= float(min_similarity)
        ]

    def suggest_related_tokens_for_text(self, text, tokenizer, embedding, *, top_k=8):
        if _weight(embedding).requires_grad:
            return {"status": "DISABLED_TRAINABLE_EMBEDDINGS_REBUILD_REQUIRED", "matches": []}
        ids = self.encode_text(text, tokenizer, add_special_tokens=False)
        return {"status": "VOCABULARY_CROSS_REUSE_READY", "query_token_count": len(ids),
                "matches": self.suggest_related_tokens(ids, embedding, top_k=top_k),
                "matches_are_factual_evidence": False}

    def stats(self):
        return {**self.counters, "vocab_size": self.vocab_size, "hidden_size": self.hidden_size,
                "precomputed_token_count": int(self.manifest["precomputed_token_count"]),
                "composition_cache_entries": len(self.composition_cache),
                "tokenization_cache_entries": len(self.tokenization_cache),
                "resident_bucket_cache_entries": len(self.bucket_cache),
                "vector_bank_bytes": int(self.manifest.get("vector_bank_bytes", 0)),
                "weights_modified": False}
