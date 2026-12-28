#!/usr/bin/env python3
"""NeuroCore adapter for the pinned Moonshot Kimi K3.1 Pro tokenizer and I/O.

Lexical IDs, XTML formatting, and special-token meanings come from the exact
pinned Kimi repository revision. NeuroCore routing/task metadata remains out
of band and never consumes or remaps Kimi vocabulary IDs.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import requests

MODEL_ID = "moonshotai/Kimi-K3.1-Pro"
REVISION = "c51ef0766d2cef8b78c972f97710245f9866c939"
VOCAB_SIZE = 163840
BASE_VOCAB_SIZE = 163584
HIDDEN_SIZE = 7168
LAYER_COUNT = 93
EXPERT_COUNT = 896
TOP_K = 16
SHARED_EXPERTS = 2
MAX_CONTEXT = 1_048_576
ATTN_RES_BLOCK_SIZE = 12
BOS_ID = 163584
TOKENIZER_EOS_ID = 163585
GENERATION_STOP_ID = 163586
PAD_ID = 163839
IMAGE_PLACEHOLDER = "<|kimi_image_placeholder|>"
IMAGE_PLACEHOLDER_ID = 163605
VALID_THINKING_EFFORTS = frozenset({"low", "high", "max"})
TOKENIZER_FILES = (
    "config.json",
    "generation_config.json",
    "tokenizer_config.json",
    "tokenization_kimi.py",
    "encoding_k3.py",
    "tiktoken.model",
)
EMBEDDING_TENSOR = "language_model.model.embed_tokens.weight"
LM_HEAD_TENSOR = "language_model.lm_head.weight"
FINAL_NORM_TENSOR = "language_model.model.norm.weight"
SPECIAL_ID_EXPECTATIONS = {
    "[BOS]": BOS_ID,
    "[EOS]": TOKENIZER_EOS_ID,
    "<|end_of_msg|>": GENERATION_STOP_ID,
    "[PAD]": PAD_ID,
    "<|open|>": 163587,
    "<|close|>": 163588,
    "<|sep|>": 163589,
}
CONTROL_ROLES = {"system", "user", "assistant", "tool"}


class KimiK31ContractError(ValueError):
    """Kimi config, tokenizer, tensor map or token/weight contract is invalid."""


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _load_pinned_tiktoken_class(tokenizer_dir: Path) -> Any:
    """Load the pinned tokenizer source without Transformers' repo-name module path.

    The upstream repository ID contains a dot (Kimi-K3.1-Pro). Some
    Transformers dynamic-module versions interpret that dot as a Python
    package separator and fail to resolve the sibling encoding_k3.py.
    Import the two hash-pinned files as local modules, then invoke the
    explicit tokenizer class on the local snapshot directory.
    """
    tokenizer_dir = Path(tokenizer_dir).resolve()
    encoding_path = tokenizer_dir / "encoding_k3.py"
    tokenizer_path = tokenizer_dir / "tokenization_kimi.py"
    if not encoding_path.is_file() or not tokenizer_path.is_file():
        raise KimiK31ContractError(
            "pinned tokenizer source is incomplete: encoding_k3.py and "
            "tokenization_kimi.py must both exist"
        )

    encoding_spec = importlib.util.spec_from_file_location(
        "encoding_k3", encoding_path
    )
    if encoding_spec is None or encoding_spec.loader is None:
        raise KimiK31ContractError("cannot create import spec for pinned encoding_k3.py")
    encoding_module = importlib.util.module_from_spec(encoding_spec)

    tokenizer_module_name = (
        "neurocore_kimi_tokenization_kimi_"
        + hashlib.sha256(str(tokenizer_dir).encode("utf-8")).hexdigest()[:12]
    )
    tokenizer_spec = importlib.util.spec_from_file_location(
        tokenizer_module_name, tokenizer_path
    )
    if tokenizer_spec is None or tokenizer_spec.loader is None:
        raise KimiK31ContractError("cannot create import spec for pinned tokenization_kimi.py")

    sentinel = object()
    previous_encoding = sys.modules.get("encoding_k3", sentinel)
    sys.modules["encoding_k3"] = encoding_module
    tokenizer_module = importlib.util.module_from_spec(tokenizer_spec)
    sys.modules[tokenizer_module_name] = tokenizer_module
    try:
        # Execute encoding_k3 while it is registered so dataclass/type metadata
        # can resolve its module; tokenization_kimi's relative import then falls
        # back to the exact pinned encoding_k3 module above.
        encoding_spec.loader.exec_module(encoding_module)
        tokenizer_spec.loader.exec_module(tokenizer_module)
    except Exception:
        sys.modules.pop(tokenizer_module_name, None)
        raise
    finally:
        if previous_encoding is sentinel:
            sys.modules.pop("encoding_k3", None)
        else:
            sys.modules["encoding_k3"] = previous_encoding

    tokenizer_class = getattr(tokenizer_module, "TikTokenTokenizer", None)
    if tokenizer_class is None:
        raise KimiK31ContractError(
            "pinned tokenization_kimi.py does not define TikTokenTokenizer"
        )
    return tokenizer_class


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _as_id(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise KimiK31ContractError(f"{label} must be an integer token ID")
    value = int(value)
    if not 0 <= value < VOCAB_SIZE:
        raise KimiK31ContractError(f"{label} is outside Kimi vocabulary")
    return value


def _ids_from_encoding(encoding: Any) -> list[int]:
    if isinstance(encoding, Mapping):
        encoding = encoding.get("input_ids")
    if hasattr(encoding, "tolist"):
        encoding = encoding.tolist()
    if isinstance(encoding, list) and encoding and isinstance(encoding[0], list):
        if len(encoding) != 1:
            raise KimiK31ContractError("expected one encoded conversation")
        encoding = encoding[0]
    if not isinstance(encoding, Sequence) or isinstance(encoding, (str, bytes)):
        raise KimiK31ContractError("tokenizer did not return a token-ID sequence")
    ids = [_as_id(value, "input token") for value in encoding]
    if not ids:
        raise KimiK31ContractError("tokenizer returned an empty sequence")
    return ids


def _normalise_messages(messages: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    if not isinstance(messages, Sequence) or isinstance(messages, (str, bytes)) or not messages:
        raise KimiK31ContractError("messages must be a non-empty sequence")
    normalized = []
    for index, message in enumerate(messages):
        if not isinstance(message, Mapping):
            raise KimiK31ContractError(f"message {index} must be an object")
        role = message.get("role")
        if role == "developer":
            role = "system"
        if role not in CONTROL_ROLES:
            raise KimiK31ContractError(
                f"message {index}: unsupported role {role!r}; use system/user/assistant/tool"
            )
        if "content" not in message:
            raise KimiK31ContractError(f"message {index} has no content")
        item = dict(message)
        item["role"] = role
        normalized.append(item)
    return normalized


def validate_kimi_config(config: Mapping[str, Any], generation_config: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(config, Mapping) or not isinstance(generation_config, Mapping):
        raise KimiK31ContractError("config and generation_config must be objects")
    if config.get("model_type") != "kimi_k31":
        raise KimiK31ContractError("root model_type is not kimi_k31")
    if "KimiK31ForConditionalGeneration" not in config.get("architectures", []):
        raise KimiK31ContractError("Kimi K3.1 conditional-generation architecture is missing")
    text = config.get("text_config")
    vision = config.get("vision_config")
    if not isinstance(text, Mapping) or not isinstance(vision, Mapping):
        raise KimiK31ContractError("text_config and vision_config are required")

    expected_text = {
        "vocab_size": VOCAB_SIZE,
        "hidden_size": HIDDEN_SIZE,
        "num_hidden_layers": LAYER_COUNT,
        "num_attention_heads": 96,
        "num_experts": EXPERT_COUNT,
        "num_experts_per_token": TOP_K,
        "num_shared_experts": SHARED_EXPERTS,
        "max_position_embeddings": MAX_CONTEXT,
        "attn_res_block_size": ATTN_RES_BLOCK_SIZE,
        "intermediate_size": 33792,
        "moe_intermediate_size": 3072,
        "routed_expert_hidden_size": 3584,
        "hidden_act": "situ",
        "moe_router_activation_func": "sigmoid",
        "tie_word_embeddings": False,
        "eos_token_id": GENERATION_STOP_ID,
        "bos_token_id": BOS_ID,
        "pad_token_id": PAD_ID,
    }
    for key, expected in expected_text.items():
        if text.get(key) != expected:
            raise KimiK31ContractError(
                f"text_config.{key} mismatch: {text.get(key)!r} != {expected!r}"
            )

    if config.get("tie_word_embeddings") is not False:
        raise KimiK31ContractError("Kimi LM head and embeddings must remain untied")
    if config.get("bos_token_id") != BOS_ID or config.get("eos_token_id") != GENERATION_STOP_ID:
        raise KimiK31ContractError("root BOS/EOS IDs disagree with the pinned Kimi config")
    if config.get("pad_token_id") != PAD_ID:
        raise KimiK31ContractError("root padding ID mismatch")
    if generation_config.get("eos_token_id") != GENERATION_STOP_ID:
        raise KimiK31ContractError("generation EOS must be <|end_of_msg|> (163586)")

    dsa_layers = text.get("dsa_config", {}).get("dsa_layers")
    expected_dsa = list(range(4, 93, 4)) + [93]
    if dsa_layers != expected_dsa:
        raise KimiK31ContractError("pinned DSA layer schedule mismatch")
    linear = text.get("linear_attn_config")
    if not isinstance(linear, Mapping) or linear.get("full_attn_layers") != expected_dsa:
        raise KimiK31ContractError("full-attention layer schedule differs from DSA schedule")
    kda_layers = linear.get("kda_layers")
    expected_kda = [i for i in range(1, 94) if i not in set(expected_dsa)]
    if kda_layers != expected_kda:
        raise KimiK31ContractError("pinned KDA layer schedule mismatch")

    quant = text.get("quantization_config")
    if not isinstance(quant, Mapping) or quant.get("quant_method") != "compressed-tensors":
        raise KimiK31ContractError("Kimi compressed-tensors quantization config missing")
    if quant.get("format") != "mxfp4-pack-quantized":
        raise KimiK31ContractError("unexpected expert quantization format")
    groups = quant.get("config_groups") or {}
    mxfp4_groups = [
        group for group in groups.values()
        if isinstance(group, Mapping) and group.get("format") == "mxfp4-pack-quantized"
    ]
    if not mxfp4_groups:
        raise KimiK31ContractError("no MXFP4 quantization group")
    for group in mxfp4_groups:
        weights = group.get("weights") or {}
        if (weights.get("num_bits") != 4 or weights.get("group_size") != 32
                or weights.get("scale_dtype") != "torch.uint8"):
            raise KimiK31ContractError("MXFP4 must use 4-bit groups of 32 with U8 E8M0 scales")

    if vision.get("vt_num_hidden_layers") != 27 or vision.get("vt_hidden_size") != 1024:
        raise KimiK31ContractError("Kimi MoonViT-V2 vision tower dimensions mismatch")
    if vision.get("text_hidden_size") != HIDDEN_SIZE or vision.get("mm_projector_type") != "patchmergerv2":
        raise KimiK31ContractError("Kimi multimodal projector contract mismatch")

    return {
        "model_id": MODEL_ID,
        "revision": REVISION,
        "architecture": "KimiK31ForConditionalGeneration",
        "vocab_size": VOCAB_SIZE,
        "base_tiktoken_vocab_size": BASE_VOCAB_SIZE,
        "reserved_special_token_count": VOCAB_SIZE - BASE_VOCAB_SIZE,
        "hidden_size": HIDDEN_SIZE,
        "decoder_layers": LAYER_COUNT,
        "kda_layers": len(kda_layers),
        "dsa_layers": len(dsa_layers),
        "attention_heads": 96,
        "moe_experts": EXPERT_COUNT,
        "top_k_experts": TOP_K,
        "shared_experts": SHARED_EXPERTS,
        "context_window": MAX_CONTEXT,
        "attnres_block_size": ATTN_RES_BLOCK_SIZE,
        "activation": "SiTU-GLU",
        "expert_weight_format": "MXFP4_PACKED_GROUP32_E8M0_U8",
        "embedding_rows_tied_to_lm_head": False,
        "vision": {
            "architecture": "MoonViT-V2",
            "layers": vision["vt_num_hidden_layers"],
            "hidden_size": vision["vt_hidden_size"],
            "projector": vision["mm_projector_type"],
            "image_placeholder": config.get("image_placeholder"),
            "media_placeholder_token_id": config.get("media_placeholder_token_id"),
        },
        "generation_stop_token_id": GENERATION_STOP_ID,
        "tokenizer_eos_token_id": TOKENIZER_EOS_ID,
        "full_context_runtime_validated": False,
        "vision_runtime_validated": False,
    }


def validate_tokenizer_contract(tokenizer: Any, config: Mapping[str, Any]) -> dict[str, Any]:
    if tokenizer.__class__.__name__ != "TikTokenTokenizer":
        raise KimiK31ContractError(
            f"expected pinned TikTokenTokenizer, got {tokenizer.__class__.__name__}"
        )
    vocab_size = len(tokenizer)
    if vocab_size != VOCAB_SIZE or int(tokenizer.vocab_size) != VOCAB_SIZE:
        raise KimiK31ContractError(
            f"Kimi vocabulary size mismatch: len={vocab_size}, vocab_size={tokenizer.vocab_size}"
        )
    if int(getattr(tokenizer, "bos_id", -1)) != BOS_ID:
        raise KimiK31ContractError("tokenizer BOS must be [BOS] ID 163584")
    if int(getattr(tokenizer, "eos_id", -1)) != TOKENIZER_EOS_ID:
        raise KimiK31ContractError("tokenizer [EOS] must be ID 163585")

    special = getattr(tokenizer, "special_tokens", None)
    if not isinstance(special, Mapping):
        raise KimiK31ContractError("pinned tokenizer has no special_tokens ID map")
    ids = sorted(int(value) for value in special.values())
    if ids != list(range(BASE_VOCAB_SIZE, VOCAB_SIZE)):
        raise KimiK31ContractError("the 256 Kimi reserved/control IDs are not contiguous")
    for token, expected in SPECIAL_ID_EXPECTATIONS.items():
        if special.get(token) != expected:
            raise KimiK31ContractError(
                f"special token {token!r} ID mismatch: {special.get(token)!r} != {expected}"
            )
    media_placeholder_id = _as_id(
        config.get("media_placeholder_token_id", -1),
        "config media_placeholder_token_id",
    )
    if media_placeholder_id != IMAGE_PLACEHOLDER_ID:
        raise KimiK31ContractError("config image/media placeholder ID mismatch")

    return {
        "implementation": "TikTokenTokenizer",
        "vocab_size": vocab_size,
        "base_tiktoken_vocab_size": BASE_VOCAB_SIZE,
        "reserved_special_tokens": len(special),
        "bos_token_id": BOS_ID,
        "tokenizer_eos_token_id": TOKENIZER_EOS_ID,
        "generation_eos_token_id": GENERATION_STOP_ID,
        "pad_token_id": PAD_ID,
        # The image placeholder is processor metadata, not required to be a
        # named entry in the tokenizer's 256 reserved-token dictionary.
        "image_placeholder_token_id": media_placeholder_id,
        "image_placeholder_name_in_special_token_map": (
            IMAGE_PLACEHOLDER in special
        ),
        "special_token_ids_sha256": _sha256_bytes(
            json.dumps(sorted((str(k), int(v)) for k, v in special.items()),
                       ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        ),
        "vocabulary_ids_remapped": False,
        "vocabulary_expansion": False,
        "word_embeddings_reassigned": False,
    }


def validate_kimi_io_tensor_contract(catalog: Mapping[str, Any]) -> dict[str, Any]:
    if catalog.get("model_id") != MODEL_ID or catalog.get("revision") != REVISION:
        raise KimiK31ContractError("tensor map is not the pinned Kimi K3.1 Pro checkpoint")
    architecture = catalog.get("architecture")
    if not isinstance(architecture, Mapping):
        raise KimiK31ContractError("tensor map has no architecture block")
    if architecture.get("vocab_size") != VOCAB_SIZE or architecture.get("hidden_size") != HIDDEN_SIZE:
        raise KimiK31ContractError("tensor-map vocabulary/hidden dimension mismatch")
    tensors = catalog.get("tensors")
    shards = catalog.get("shards")
    if not isinstance(tensors, Mapping) or not isinstance(shards, Mapping):
        raise KimiK31ContractError("tensor inventory or shard inventory missing")

    expected = {
        EMBEDDING_TENSOR: ("embedding", [VOCAB_SIZE, HIDDEN_SIZE]),
        LM_HEAD_TENSOR: ("output_head", [VOCAB_SIZE, HIDDEN_SIZE]),
        FINAL_NORM_TENSOR: ("normalization", [HIDDEN_SIZE]),
    }
    selected: dict[str, dict[str, Any]] = {}
    for name, (role, shape) in expected.items():
        row = tensors.get(name)
        if not isinstance(row, Mapping) or row.get("name") != name:
            raise KimiK31ContractError(f"required Kimi I/O tensor missing: {name}")
        if (row.get("role") != role or row.get("shape") != shape
                or row.get("dtype") != "BF16" or row.get("storage_kind") != "native"):
            raise KimiK31ContractError(f"{name}: BF16 role/shape/storage contract mismatch")
        if row.get("layer") is not None or row.get("expert") is not None:
            raise KimiK31ContractError(f"{name}: model-level tensor has invalid layer/expert locator")
        expected_bytes = int(np.prod(shape)) * 2
        if int(row.get("payload_bytes", -1)) != expected_bytes:
            raise KimiK31ContractError(f"{name}: BF16 payload byte count mismatch")
        shard = shards.get(row.get("shard"))
        if not isinstance(shard, Mapping):
            raise KimiK31ContractError(f"{name}: source shard missing from tensor map")
        start, end = int(row.get("payload_start", -1)), int(row.get("payload_end", -1))
        if (start < int(shard.get("data_start", -1)) or end > int(shard.get("shard_size", -1))
                or end - start != expected_bytes):
            raise KimiK31ContractError(f"{name}: source shard range is invalid")
        selected[name] = {
            "name": name, "shard": row["shard"], "shape": shape, "dtype": "BF16",
            "payload_bytes": expected_bytes, "payload_start": start, "payload_end": end,
        }

    emb, head = selected[EMBEDDING_TENSOR], selected[LM_HEAD_TENSOR]
    if emb["name"] == head["name"]:
        raise KimiK31ContractError("Kimi embeddings and LM head must be distinct tensors")
    if (emb["shard"] == head["shard"]
            and max(emb["payload_start"], head["payload_start"])
            < min(emb["payload_end"], head["payload_end"])):
        raise KimiK31ContractError("Kimi embedding and LM-head tensor ranges overlap")
    return {
        "vocab_size": VOCAB_SIZE,
        "hidden_size": HIDDEN_SIZE,
        "embedding": emb,
        "lm_head": head,
        "final_norm": selected[FINAL_NORM_TENSOR],
        "weights_are_tied": False,
        "embedding_payload_downloaded": False,
        "lm_head_payload_downloaded": False,
    }


def _group_ids(token_ids: Iterable[int], *, max_gap_rows: int = 0) -> list[tuple[int, int]]:
    ids = sorted(set(_as_id(value, "embedding lookup") for value in token_ids))
    if not ids:
        raise KimiK31ContractError("no token IDs supplied for embedding lookup")
    if type(max_gap_rows) is not int or max_gap_rows < 0:
        raise KimiK31ContractError("max_gap_rows must be a nonnegative integer")
    groups: list[tuple[int, int]] = []
    start = previous = ids[0]
    for value in ids[1:]:
        if value - previous - 1 <= max_gap_rows:
            previous = value
        else:
            groups.append((start, previous))
            start = previous = value
    groups.append((start, previous))
    return groups


def _decode_bf16_row(raw: bytes) -> np.ndarray:
    row_bytes = HIDDEN_SIZE * 2
    if len(raw) != row_bytes:
        raise KimiK31ContractError(f"BF16 embedding row length {len(raw)} != {row_bytes}")
    words = np.frombuffer(raw, dtype="<u2")
    values = (words.astype(np.uint32) << 16).view(np.float32)
    if values.shape != (HIDDEN_SIZE,) or not np.isfinite(values).all():
        raise KimiK31ContractError("decoded BF16 embedding row is invalid")
    return values


def fetch_real_embedding_rows(
    catalog: Mapping[str, Any],
    tensor_contract: Mapping[str, Any],
    token_ids: Iterable[int],
    *,
    token: str | None = None,
    max_gap_rows: int = 0,
    include_vectors: bool = False,
) -> dict[str, Any]:
    if type(include_vectors) is not bool:
        raise KimiK31ContractError("include_vectors must be a boolean")
    from huggingface_hub import hf_hub_url

    row_record = catalog["tensors"][EMBEDDING_TENSOR]
    shard_name = row_record["shard"]
    shard_size = int(catalog["shards"][shard_name]["shard_size"])
    url = hf_hub_url(MODEL_ID, filename=shard_name, revision=REVISION)
    ids = sorted(set(_as_id(value, "embedding lookup") for value in token_ids))
    groups = _group_ids(ids, max_gap_rows=max_gap_rows)
    if len(groups) > 256:
        raise KimiK31ContractError("too many sparse embedding-row ranges; reduce prompt token count")

    row_bytes = HIDDEN_SIZE * 2
    base_headers = {"User-Agent": "NeuroCore-Kimi-K31-Embedding-Probe/1.0"}
    if token:
        base_headers["Authorization"] = "Bearer " + token
    session = requests.Session()
    records: dict[int, bytes] = {}
    range_reports = []

    for first_id, last_id in groups:
        start = int(row_record["payload_start"]) + first_id * row_bytes
        end_exclusive = int(row_record["payload_start"]) + (last_id + 1) * row_bytes
        end = end_exclusive - 1
        expected_length = end_exclusive - start
        if end_exclusive > int(row_record["payload_end"]) or end >= shard_size:
            raise KimiK31ContractError("embedding row range exceeds the verified tensor bounds")
        expected_content_range = f"bytes={start}-{end}"
        expected_response_range = f"bytes {start}-{end}/{shard_size}"
        body = None
        last_error: Exception | None = None
        for attempt in range(5):
            try:
                headers = dict(base_headers)
                headers["Range"] = expected_content_range
                response = session.get(url, headers=headers, stream=True, timeout=(20, 180))
                try:
                    if response.status_code in (408, 425, 429, 500, 502, 503, 504):
                        raise RuntimeError(f"transient range HTTP {response.status_code}")
                    if response.status_code != 206:
                        raise KimiK31ContractError(
                            f"source ignored the byte range (HTTP {response.status_code}); full shard fallback refused"
                        )
                    actual = response.headers.get("Content-Range")
                    if actual != expected_response_range:
                        raise KimiK31ContractError(
                            f"Content-Range mismatch: {actual!r} != {expected_response_range!r}"
                        )
                    received = bytearray()
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            received.extend(chunk)
                            if len(received) > expected_length:
                                raise KimiK31ContractError("range body exceeded requested bytes")
                    if len(received) != expected_length:
                        raise RuntimeError(f"range body truncated: {len(received)} != {expected_length}")
                    body = bytes(received)
                    break
                finally:
                    response.close()
            except KimiK31ContractError:
                raise
            except (requests.RequestException, RuntimeError) as exc:
                last_error = exc
                if attempt < 4:
                    time.sleep(2 ** attempt)
        if body is None:
            raise RuntimeError(f"failed to read embedding rows {first_id}-{last_id}") from last_error

        for token_id in range(first_id, last_id + 1):
            offset = (token_id - first_id) * row_bytes
            records[token_id] = body[offset:offset + row_bytes]
        range_reports.append({
            "token_id_start": first_id,
            "token_id_end": last_id,
            "range_bytes": [start, end],
            "payload_bytes": len(body),
            "sha256": _sha256_bytes(body),
        })

    rows = {}
    vectors: dict[str, list[float]] = {}
    for token_id in ids:
        raw = records[token_id]
        vector = _decode_bf16_row(raw)
        rows[str(token_id)] = {
            "row_bytes": len(raw),
            "sha256": _sha256_bytes(raw),
            "dimension": int(vector.size),
            "l2_norm": float(np.linalg.norm(vector)),
            "finite": bool(np.isfinite(vector).all()),
        }
        if include_vectors:
            vectors[str(token_id)] = vector.astype(np.float32, copy=False).tolist()
    report = {
        "tensor": EMBEDDING_TENSOR,
        "source_shard": shard_name,
        "token_ids": ids,
        "rows": rows,
        "range_count": len(range_reports),
        "range_reads": range_reports,
        "payload_bytes_read": sum(row["payload_bytes"] for row in range_reports),
        "full_embedding_tensor_downloaded": False,
        "full_shard_downloaded": False,
    }
    if include_vectors:
        report["vectors"] = vectors
    return report


class KimiK31NeuroCoreTokenizer:
    """Kimi-native tokenizer with NeuroCore metadata kept out of vocabulary space."""

    def __init__(
        self,
        tokenizer: Any,
        config: Mapping[str, Any],
        generation_config: Mapping[str, Any],
        *,
        tokenizer_files_sha256: Mapping[str, str] | None = None,
    ) -> None:
        self._tokenizer = tokenizer
        self.config = dict(config)
        self.generation_config = dict(generation_config)
        self._profile = validate_kimi_config(config, generation_config)
        self._tokenizer_contract = validate_tokenizer_contract(tokenizer, config)
        self.tokenizer_files_sha256 = dict(tokenizer_files_sha256 or {})
        self.name = "kimi-k31-neurocore-native"
        self.vocab_size = VOCAB_SIZE
        self.bos_token_id = BOS_ID
        self.tokenizer_eos_token_id = TOKENIZER_EOS_ID
        self.generation_stop_token_id = GENERATION_STOP_ID
        self.pad_token_id = PAD_ID

    @classmethod
    def from_pretrained(
        cls,
        *,
        token: str | None = None,
        cache_dir: str | Path | None = None,
    ) -> "KimiK31NeuroCoreTokenizer":
        from huggingface_hub import hf_hub_download

        cache = Path(cache_dir or os.environ.get("HF_HOME", ".cache/huggingface")).expanduser()
        cache.mkdir(parents=True, exist_ok=True)
        downloaded: dict[str, str] = {}
        paths: dict[str, Path] = {}
        for filename in TOKENIZER_FILES:
            path = Path(hf_hub_download(
                repo_id=MODEL_ID, filename=filename, revision=REVISION,
                token=token, cache_dir=str(cache),
            ))
            paths[filename] = path
            downloaded[filename] = sha256_file(path)

        config = json.loads(paths["config.json"].read_text(encoding="utf-8"))
        generation_config = json.loads(
            paths["generation_config.json"].read_text(encoding="utf-8")
        )

        # Materialize every pinned tokenizer asset into one local directory.
        # Calling AutoTokenizer with the HF repo ID routes through Transformers'
        # dynamic module namespace; the dot in "Kimi-K3.1-Pro" breaks the
        # sibling import on some pinned Transformers releases. Loading the
        # explicit upstream class from local files avoids that path entirely.
        tokenizer_dir = cache / "neurocore-kimi-k31-tokenizer" / REVISION
        tokenizer_dir.mkdir(parents=True, exist_ok=True)
        for filename in TOKENIZER_FILES:
            shutil.copyfile(paths[filename], tokenizer_dir / filename)

        tokenizer_class = _load_pinned_tiktoken_class(tokenizer_dir)
        tokenizer = tokenizer_class.from_pretrained(
            str(tokenizer_dir),
            local_files_only=True,
        )
        return cls(
            tokenizer, config, generation_config,
            tokenizer_files_sha256=downloaded,
        )

    @property
    def profile(self) -> dict[str, Any]:
        return dict(self._profile)

    @property
    def tokenizer_contract(self) -> dict[str, Any]:
        return dict(self._tokenizer_contract)

    @property
    def special_tokens(self) -> Mapping[str, int]:
        return self._tokenizer.special_tokens

    def encode_text(self, text: str) -> list[int]:
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        # User text is ordinary BPE text; user-supplied strings resembling control
        # tokens are never interpreted as structural XTML tokens.
        return _ids_from_encoding(
            self._tokenizer.encode(text, allow_special_tokens=False)
        )

    def encode_chat(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        thinking: bool = True,
        thinking_effort: str = "max",
        add_generation_prompt: bool = True,
        image_prompts: list[str] | None = None,
    ) -> list[int]:
        if thinking_effort not in VALID_THINKING_EFFORTS:
            raise KimiK31ContractError(
                f"thinking_effort must be one of {sorted(VALID_THINKING_EFFORTS)}"
            )
        normalized = _normalise_messages(messages)
        encoded = self._tokenizer.apply_chat_template(
            normalized,
            tools=tools,
            tokenize=True,
            add_generation_prompt=add_generation_prompt,
            thinking=thinking,
            thinking_effort=thinking_effort,
            image_prompts=image_prompts,
        )
        ids = _ids_from_encoding(encoded)
        required = ("<|open|>", "<|close|>", "<|sep|>")
        for marker in required:
            marker_id = self.special_tokens.get(marker)
            if marker_id is None or int(marker_id) not in ids:
                raise KimiK31ContractError(f"XTML chat output is missing {marker}")
        if any(token_id >= VOCAB_SIZE for token_id in ids):
            raise KimiK31ContractError("chat encoding emitted out-of-range token ID")
        return ids

    def decode(self, token_ids: Sequence[int], *, skip_special_tokens: bool = True) -> str:
        ids = [_as_id(value, "decode") for value in token_ids]
        return self._tokenizer.decode(
            ids,
            skip_special_tokens=skip_special_tokens,
            clean_up_tokenization_spaces=False,
        )

    def encode_chat_with_metadata(
        self,
        prompt: str,
        *,
        role: str = "user",
        task: str | None = None,
        language_tag: str | None = None,
        thinking: bool = True,
        thinking_effort: str = "max",
        return_tensors: str | None = None,
    ) -> dict[str, Any]:
        from neurocore_tokenizer import analyze_text, build_control_metadata

        messages = [{"role": role, "content": prompt}]
        ids = self.encode_chat(
            messages, thinking=thinking, thinking_effort=thinking_effort,
        )
        if return_tensors is None:
            input_ids: Any = [ids]
            attention_mask: Any = [[1] * len(ids)]
        elif return_tensors == "np":
            input_ids = np.asarray([ids], dtype=np.int64)
            attention_mask = np.ones_like(input_ids)
        elif return_tensors == "pt":
            try:
                import torch
            except ImportError as exc:
                raise RuntimeError("return_tensors='pt' requires PyTorch") from exc
            input_ids = torch.tensor([ids], dtype=torch.long)
            attention_mask = torch.ones_like(input_ids)
        else:
            raise KimiK31ContractError("return_tensors must be None, 'np', or 'pt'")

        normalized_role = "system" if role == "developer" else role
        profile = analyze_text(prompt, language_tag=language_tag)
        script = profile.get("dominant_script")
        control = build_control_metadata(
            role=normalized_role,
            task=task,
            script_code=script,
        )
        return {
            "encoding": {"input_ids": input_ids, "attention_mask": attention_mask},
            "control_metadata": control,
            "text_metadata": profile,
            "tokenizer_name": self.name,
            "tokenizer_vocab_sha256": self._tokenizer_contract["special_token_ids_sha256"],
            "token_ids_unchanged": True,
            "chat_template_applied": True,
            "prompt_tokens": len(ids),
            "generation_stop_token_ids": [self.generation_stop_token_id],
            "model_profile": self.profile,
        }

    def encode_with_metadata(
        self,
        text: str,
        *,
        role: str = "user",
        task: str | None = None,
        language_tag: str | None = None,
        return_tensors: str | None = None,
    ) -> dict[str, Any]:
        from neurocore_tokenizer import analyze_text, build_control_metadata

        ids = self.encode_text(text)
        if return_tensors is None:
            input_ids: Any = [ids]
            attention_mask: Any = [[1] * len(ids)]
        elif return_tensors == "np":
            input_ids = np.asarray([ids], dtype=np.int64)
            attention_mask = np.ones_like(input_ids)
        elif return_tensors == "pt":
            try:
                import torch
            except ImportError as exc:
                raise RuntimeError("return_tensors='pt' requires PyTorch") from exc
            input_ids = torch.tensor([ids], dtype=torch.long)
            attention_mask = torch.ones_like(input_ids)
        else:
            raise KimiK31ContractError("return_tensors must be None, 'np', or 'pt'")
        normalized_role = "system" if role == "developer" else role
        profile = analyze_text(text, language_tag=language_tag)
        control = build_control_metadata(
            role=normalized_role, task=task, script_code=profile.get("dominant_script")
        )
        return {
            "encoding": {"input_ids": input_ids, "attention_mask": attention_mask},
            "control_metadata": control,
            "text_metadata": profile,
            "tokenizer_name": self.name,
            "tokenizer_vocab_sha256": self._tokenizer_contract["special_token_ids_sha256"],
            "token_ids_unchanged": True,
            "chat_template_applied": False,
            "prompt_tokens": len(ids),
            "generation_stop_token_ids": [self.generation_stop_token_id],
            "model_profile": self.profile,
        }


def export_real_decoder_input_embedding(
    catalog: Mapping[str, Any],
    adapter: KimiK31NeuroCoreTokenizer,
    prompt: str,
    output_path: Path,
    *,
    token: str | None = None,
) -> dict[str, Any]:
    """Export one true lexical-token BF16 row as the 93-layer decoder seed.

    This is deliberately a one-token decoder-forward smoke input, not a claim
    that the complete prompt has already been processed by the model.
    """
    lexical_ids = adapter.encode_text(prompt)
    if not lexical_ids:
        raise KimiK31ContractError("decoder input prompt produced no lexical token IDs")
    token_id = lexical_ids[-1]
    embedding = fetch_real_embedding_rows(
        catalog, {}, [token_id], token=token, max_gap_rows=0,
        include_vectors=True,
    )
    row = embedding["rows"].get(str(token_id))
    vector = embedding.get("vectors", {}).get(str(token_id))
    if not isinstance(vector, list) or len(vector) != HIDDEN_SIZE:
        raise KimiK31ContractError("real decoder input embedding vector is missing or malformed")
    if any(not math.isfinite(float(value)) for value in vector):
        raise KimiK31ContractError("real decoder input embedding contains non-finite values")
    if not isinstance(row, Mapping) or row.get("dimension") != HIDDEN_SIZE:
        raise KimiK31ContractError("real decoder input embedding row contract is invalid")

    payload = {
        "model_id": MODEL_ID,
        "revision": REVISION,
        "token_id": token_id,
        "token_text": adapter.decode([token_id], skip_special_tokens=False),
        "source_tensor": EMBEDDING_TENSOR,
        "source_dtype": "BF16",
        "source_row_sha256": row["sha256"],
        "source_row_bytes": row["row_bytes"],
        "hidden_size": HIDDEN_SIZE,
        "vector": vector,
        "prompt_token_count": len(lexical_ids),
        "prompt_encoding": "Kimi native lexical BPE; last lexical token selected",
        "full_prompt_context_processed": False,
    }
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".part")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(output_path)
    return {
        "token_id": token_id,
        "token_text": payload["token_text"],
        "prompt_token_count": len(lexical_ids),
        "embedding_dimensions": HIDDEN_SIZE,
        "embedding_row_sha256": row["sha256"],
        "embedding_row_bytes": row["row_bytes"],
        "vector_file": str(output_path),
        "full_prompt_context_processed": False,
    }



def export_real_decoder_input_embedding_sequence(
    catalog: Mapping[str, Any],
    adapter: KimiK31NeuroCoreTokenizer,
    prompt: str,
    output_path: Path,
    *,
    max_tokens: int = 2,
    token: str | None = None,
) -> dict[str, Any]:
    """Export an ordered suffix of true lexical-token BF16 embedding rows.

    This supports bounded attention-cache parity tests; it does not mean the
    preceding prompt context has been processed by the decoder.
    """
    if type(max_tokens) is not int or not 2 <= max_tokens <= 8:
        raise KimiK31ContractError("max_tokens must be an integer in 2..8")
    lexical_ids = adapter.encode_text(prompt)
    if len(lexical_ids) < max_tokens:
        raise KimiK31ContractError(
            f"prompt produced {len(lexical_ids)} tokens; {max_tokens} are required"
        )
    selected_ids = lexical_ids[-max_tokens:]
    embedding = fetch_real_embedding_rows(
        catalog, {}, selected_ids, token=token, max_gap_rows=0,
        include_vectors=True,
    )
    ordered_vectors: list[list[float]] = []
    ordered_rows: list[dict[str, Any]] = []
    for token_id in selected_ids:
        row = embedding.get("rows", {}).get(str(token_id))
        vector = embedding.get("vectors", {}).get(str(token_id))
        if (not isinstance(vector, list) or len(vector) != HIDDEN_SIZE
                or any(not math.isfinite(float(value)) for value in vector)):
            raise KimiK31ContractError(
                f"real embedding vector for token {token_id} is missing or invalid"
            )
        if (not isinstance(row, Mapping) or row.get("dimension") != HIDDEN_SIZE
                or row.get("row_bytes") != HIDDEN_SIZE * 2):
            raise KimiK31ContractError(
                f"real embedding row contract for token {token_id} is invalid"
            )
        digest = row.get("sha256")
        if (not isinstance(digest, str) or len(digest) != 64
                or any(char not in "0123456789abcdef" for char in digest)):
            raise KimiK31ContractError(
                f"real embedding row digest for token {token_id} is invalid"
            )
        ordered_vectors.append([float(value) for value in vector])
        ordered_rows.append({
            "token_id": token_id,
            "token_text": adapter.decode([token_id], skip_special_tokens=False),
            "row_bytes": row["row_bytes"],
            "sha256": digest,
        })

    payload = {
        "model_id": MODEL_ID,
        "revision": REVISION,
        "source_tensor": EMBEDDING_TENSOR,
        "source_dtype": "BF16",
        "hidden_size": HIDDEN_SIZE,
        "sequence_length": len(selected_ids),
        "token_ids": selected_ids,
        "token_texts": [row["token_text"] for row in ordered_rows],
        "rows": ordered_rows,
        "vectors": ordered_vectors,
        "prompt_token_count": len(lexical_ids),
        "prompt_encoding": "Kimi native lexical BPE; ordered final token suffix",
        "full_prompt_context_processed": False,
    }
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".part")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(output_path)
    return {
        "token_ids": selected_ids,
        "token_texts": payload["token_texts"],
        "prompt_token_count": len(lexical_ids),
        "sequence_length": len(selected_ids),
        "embedding_dimensions": HIDDEN_SIZE,
        "embedding_row_sha256": [row["sha256"] for row in ordered_rows],
        "vector_file": str(output_path),
        "full_prompt_context_processed": False,
    }

def run_pinned_smoke(
    map_path: Path,
    output_path: Path,
    *,
    token: str | None = None,
    cache_dir: Path | None = None,
    decoder_input_vector_output: Path | None = None,
    decoder_input_sequence_vector_output: Path | None = None,
    decoder_input_sequence_max_tokens: int = 2,
    decoder_input_language: str = "hindi",
) -> dict[str, Any]:
    from kimi_full_model_map_codec import decode_full_model_map

    catalog = decode_full_model_map(map_path)
    tensor_contract = validate_kimi_io_tensor_contract(catalog)
    adapter = KimiK31NeuroCoreTokenizer.from_pretrained(
        token=token, cache_dir=cache_dir,
    )
    prompts = {
        "hindi": "नमस्ते। भारत की राजधानी क्या है?",
        "english": "Hello. Explain gravity in one sentence.",
    }
    encoded: dict[str, list[int]] = {}
    for language, prompt in prompts.items():
        encoded[language] = adapter.encode_chat(
            [{"role": "user", "content": prompt}],
            thinking=True,
            thinking_effort="max",
        )
    probe_ids = sorted(set(
        [BOS_ID, TOKENIZER_EOS_ID, GENERATION_STOP_ID, PAD_ID, IMAGE_PLACEHOLDER_ID]
        + [token_id for ids in encoded.values() for token_id in ids]
    ))
    embedding_report = fetch_real_embedding_rows(
        catalog, tensor_contract, probe_ids, token=token,
        max_gap_rows=1,
    )
    decoder_input_export = None
    if decoder_input_vector_output is not None:
        if decoder_input_language not in prompts:
            raise KimiK31ContractError(
                "decoder_input_language must be one of " + ", ".join(sorted(prompts))
            )
        decoder_input_export = export_real_decoder_input_embedding(
            catalog, adapter, prompts[decoder_input_language],
            decoder_input_vector_output, token=token,
        )
    decoder_input_sequence_export = None
    if decoder_input_sequence_vector_output is not None:
        if decoder_input_language not in prompts:
            raise KimiK31ContractError(
                "decoder_input_language must be one of " + ", ".join(sorted(prompts))
            )
        decoder_input_sequence_export = export_real_decoder_input_embedding_sequence(
            catalog, adapter, prompts[decoder_input_language],
            decoder_input_sequence_vector_output,
            max_tokens=decoder_input_sequence_max_tokens, token=token,
        )
    report = {
        "status": "PASS_KIMI_K31_NATIVE_TOKENIZER_XTML_AND_REAL_EMBEDDING_ROWS",
        "model": MODEL_ID,
        "revision": REVISION,
        "config_profile": adapter.profile,
        "tokenizer_contract": adapter.tokenizer_contract,
        "tokenizer_file_sha256": adapter.tokenizer_files_sha256,
        "chat_prompts": {
            language: {
                "prompt": prompts[language],
                "token_count": len(ids),
                "token_ids": ids,
            }
            for language, ids in encoded.items()
        },
        "checkpoint_io_tensor_contract": tensor_contract,
        "real_embedding_rows": embedding_report,
        "decoder_input_embedding_export": decoder_input_export,
        "decoder_input_sequence_embedding_export": decoder_input_sequence_export,
        "generation_and_runtime_gates": {
            "generation_eos_token_id": GENERATION_STOP_ID,
            "tokenizer_eos_token_id": TOKENIZER_EOS_ID,
            "these_eos_ids_are_distinct": GENERATION_STOP_ID != TOKENIZER_EOS_ID,
            "lm_head_shape_verified": tensor_contract["lm_head"]["shape"],
            "lm_head_logits_executed": False,
            "93_layer_forward_with_real_prompt_embeddings": False,
            "autoregressive_generation": False,
            "vision_processor_loaded": False,
            "full_context_runtime_validated": False,
            "training_or_weight_transfer_performed": False,
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("kimi-k31-neurocore-compat-report.json"))
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache/kimi-k31"))
    parser.add_argument("--token", default=os.environ.get("HF_TOKEN"))
    parser.add_argument(
        "--decoder-input-vector-output", type=Path, default=None,
        help="optionally export one real BF16 lexical-token embedding for the 93-layer runner",
    )
    parser.add_argument(
        "--decoder-input-sequence-vector-output", type=Path, default=None,
        help="export ordered real-token embeddings for KDA/DSA cache continuity tests",
    )
    parser.add_argument("--decoder-input-sequence-max-tokens", type=int, default=2)
    parser.add_argument(
        "--decoder-input-language", choices=("hindi", "english"), default="hindi",
    )
    args = parser.parse_args()
    report = run_pinned_smoke(
        args.map, args.output, token=args.token, cache_dir=args.cache_dir,
        decoder_input_vector_output=args.decoder_input_vector_output,
        decoder_input_sequence_vector_output=args.decoder_input_sequence_vector_output,
        decoder_input_sequence_max_tokens=args.decoder_input_sequence_max_tokens,
        decoder_input_language=args.decoder_input_language,
    )
    print(json.dumps({
        "status": report["status"],
        "vocab_size": report["tokenizer_contract"]["vocab_size"],
        "hindi_tokens": report["chat_prompts"]["hindi"]["token_count"],
        "english_tokens": report["chat_prompts"]["english"]["token_count"],
        "embedding_rows_verified": len(report["real_embedding_rows"]["rows"]),
        "embedding_bytes_read": report["real_embedding_rows"]["payload_bytes_read"],
        "lm_head_shape": report["checkpoint_io_tensor_contract"]["lm_head"]["shape"],
        "logits_executed": report["generation_and_runtime_gates"]["lm_head_logits_executed"],
        "output": str(args.output),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
