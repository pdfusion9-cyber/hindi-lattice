#!/usr/bin/env python3
"""Architecture-aware bridge planning and activation alignment for dense NeuroCore.

The teacher may be MoE, but the student remains the existing dense Dhīr-2B model.
This module never copies a foreign tensor into the student. It audits compatibility
and provides a mergeable, streaming ridge projector for paired layer activations.
"""
from __future__ import annotations
import argparse, hashlib, json, math
from pathlib import Path
from typing import Any, Mapping
import numpy as np

REVISION_LENGTH = 40

def _first(configs: list[Mapping[str, Any]], names: tuple[str, ...], default=None):
    for config in configs:
        for name in names:
            if name in config and config[name] is not None:
                return config[name]
    return default

def normalize_config(config: Mapping[str, Any]) -> dict[str, Any]:
    sources = [config]
    for section in ("text_config", "language_config", "llm_config"):
        nested = config.get(section)
        if isinstance(nested, dict):
            sources.insert(0, nested)
    fields = {
        "model_type": _first(sources, ("model_type",), ""),
        "hidden_size": _first(sources, ("hidden_size", "d_model", "n_embd", "dim")),
        "num_hidden_layers": _first(sources, ("num_hidden_layers", "num_layers", "n_layer")),
        "num_attention_heads": _first(sources, ("num_attention_heads", "num_heads", "n_head")),
        "num_key_value_heads": _first(sources, ("num_key_value_heads", "num_kv_heads")),
        "head_dim": _first(sources, ("head_dim",)),
        "vocab_size": _first(sources, ("vocab_size",)),
        "intermediate_size": _first(sources, ("intermediate_size", "ffn_dim", "n_inner")),
        "expert_intermediate_size": _first(sources, ("moe_intermediate_size", "expert_intermediate_size")),
        "num_experts": _first(sources, ("num_local_experts", "num_experts", "n_routed_experts"), 0),
        "experts_per_token": _first(sources, ("num_experts_per_tok", "experts_per_token", "num_experts_per_token", "top_k"), 0),
        "rope_theta": _first(sources, ("rope_theta", "rotary_emb_base", "rope_base")),
        "tie_word_embeddings": _first(sources, ("tie_word_embeddings",), False),
        "hidden_act": _first(sources, ("hidden_act", "hidden_activation"), None),
        "attention_type": _first(sources, ("attention_type", "attn_type"), "global"),
    }
    try:
        fields["num_experts"] = int(fields["num_experts"] or 0)
        fields["experts_per_token"] = int(fields["experts_per_token"] or 0)
    except (TypeError, ValueError) as exc:
        raise ValueError("expert counts must be integers") from exc
    return fields

def _load_json(path: Path) -> dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"expected JSON object: {path}")
    return data

def tokenizer_vocab_fingerprint(tokenizer_json: Path) -> tuple[str, int]:
    """Hash token-ID/string pairs including tokenizer.json added tokens."""
    data = _load_json(tokenizer_json)
    model = data.get("model") or {}
    raw_vocab = model.get("vocab")
    by_id: dict[int, str] = {}
    if isinstance(raw_vocab, dict):
        for token, token_id in raw_vocab.items():
            if not isinstance(token, str) or isinstance(token_id, bool) or not isinstance(token_id, int):
                raise ValueError("invalid tokenizer model.vocab entry")
            if token_id < 0 or token_id in by_id:
                raise ValueError("duplicate or negative tokenizer ID")
            by_id[token_id] = token
    elif isinstance(raw_vocab, list):
        for token_id, entry in enumerate(raw_vocab):
            token = entry[0] if isinstance(entry, (tuple, list)) and entry else entry
            if not isinstance(token, str):
                raise ValueError("invalid tokenizer vocabulary list item")
            by_id[token_id] = token
    else:
        raise ValueError("tokenizer.json has no supported model.vocab")
    for item in data.get("added_tokens") or []:
        token, token_id = item.get("content"), item.get("id")
        if not isinstance(token, str) or isinstance(token_id, bool) or not isinstance(token_id, int):
            raise ValueError("invalid tokenizer added_tokens entry")
        existing = by_id.get(token_id)
        if existing is not None and existing != token:
            raise ValueError(f"token ID {token_id} conflicts with added token")
        by_id[token_id] = token
    if not by_id:
        raise ValueError("tokenizer vocabulary is empty")
    ids = sorted(by_id)
    if ids != list(range(len(ids))):
        raise ValueError("tokenizer IDs must form a contiguous range from zero")
    canonical = json.dumps([[i, by_id[i]] for i in ids], ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest(), len(by_id)

def audit_teacher_to_dense_student(
    teacher_config: Mapping[str, Any], student_config: Mapping[str, Any], *,
    teacher_vocab_sha256: str, student_vocab_sha256: str,
    teacher_vocab_size: int, student_vocab_size: int,
    teacher_model_id: str, teacher_revision: str,
    student_model_id: str, student_revision: str,
) -> dict[str, Any]:
    """Fail-closed tensor-transfer and dense-distillation decision."""
    for name, revision in (("teacher", teacher_revision), ("student", student_revision)):
        if len(revision) != REVISION_LENGTH or any(c not in "0123456789abcdef" for c in revision):
            raise ValueError(f"{name} revision must be an immutable 40-character lowercase SHA")
    teacher, student = normalize_config(teacher_config), normalize_config(student_config)
    required = ("hidden_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads", "vocab_size")
    missing_t = [key for key in required if teacher.get(key) is None]
    missing_s = [key for key in required if student.get(key) is None]
    if missing_t or missing_s:
        raise ValueError(f"missing architecture fields; teacher={missing_t}, student={missing_s}")

    same_vocab = (
        teacher_vocab_size == student_vocab_size
        and teacher["vocab_size"] == student["vocab_size"] == teacher_vocab_size
        and bool(teacher_vocab_sha256)
        and teacher_vocab_sha256 == student_vocab_sha256
    )
    same_depth = teacher["num_hidden_layers"] == student["num_hidden_layers"]
    same_head_dim = teacher.get("head_dim") is not None and teacher.get("head_dim") == student.get("head_dim")
    teacher_moe = teacher["num_experts"] > 0 or "moe" in str(teacher["model_type"]).casefold()
    student_moe = student["num_experts"] > 0 or "moe" in str(student["model_type"]).casefold()
    student_dense = not student_moe and student["num_experts"] == 0
    same_width = teacher["hidden_size"] == student["hidden_size"]
    same_attention = (
        teacher["num_attention_heads"] == student["num_attention_heads"]
        and teacher["num_key_value_heads"] == student["num_key_value_heads"]
    )
    same_rope = teacher.get("rope_theta") == student.get("rope_theta")
    same_ffn = teacher.get("intermediate_size") == student.get("intermediate_size") and teacher["num_experts"] == student["num_experts"]
    same_tying = teacher.get("tie_word_embeddings") == student.get("tie_word_embeddings")
    same_checkpoint = teacher_model_id == student_model_id and teacher_revision == student_revision
    direct_copy = same_checkpoint and same_vocab

    if direct_copy:
        decision = "IDENTICAL_PINNED_CHECKPOINT_ONLY"
    elif same_vocab and same_depth and student_dense:
        decision = "LAYERWISE_DENSE_DISTILLATION_REQUIRED"
    elif same_vocab:
        decision = "TEACHER_DISTILLATION_WITH_STRUCTURAL_REMAP_REQUIRED"
    else:
        decision = "TOKENIZER_ALIGNMENT_AND_TEACHER_DISTILLATION_REQUIRED"

    return {
        "schema_version": 1,
        "teacher": {"model_id": teacher_model_id, "revision": teacher_revision, "architecture": teacher,
                    "vocab_sha256": teacher_vocab_sha256, "vocab_size_observed": teacher_vocab_size},
        "student": {"model_id": student_model_id, "revision": student_revision, "architecture": student,
                    "vocab_sha256": student_vocab_sha256, "vocab_size_observed": student_vocab_size},
        "decision": decision,
        "compatibility": {
            "tokenizer_id_space_identical": same_vocab,
            "layer_count_identical": same_depth,
            "head_dimension_identical": same_head_dim,
            "hidden_width_identical": same_width,
            "attention_head_layout_identical": same_attention,
            "rope_base_identical": same_rope,
            "feed_forward_layout_identical": same_ffn,
            "embedding_tying_identical": same_tying,
            "teacher_is_moe": teacher_moe,
            "student_is_dense": student_dense,
            "one_to_one_layer_pairs": ([{"teacher_layer": i, "student_layer": i} for i in range(int(teacher["num_hidden_layers"]))] if same_depth else []),
        },
        "transfer_policy": {
            "direct_cross_model_tensor_copy_allowed": direct_copy,
            "teacher_tensor_overwrite_allowed": False,
            "student_checkpoint_mutated": False,
            "new_experts_allowed": False,
            "new_router_allowed": False,
            "lora_allowed": False,
            "adapters_allowed": False,
            "student_remains_dense": student_dense,
            "requires_activation_calibration": not direct_copy,
            "requires_hidden_projection": not same_width,
            "requires_attention_reparameterization": not same_attention,
            "requires_rope_reconciliation": not same_rope,
            "requires_moe_to_dense_function_distillation": teacher_moe and student_dense,
            "requires_output_embedding_tying_reconciliation": not same_tying,
            "recommended_method": (
                "Frozen teacher forward pass; paired layer activations on identical token IDs; "
                "fit per-layer teacher-to-student ridge projections; train only the existing dense "
                "student weights against teacher hidden states and next-token logits. Teacher experts "
                "are used only inside the frozen teacher forward pass and are never copied into the student."
            ),
        },
        "warnings": [
            "Matching tokenizer IDs do not make independently trained embedding vectors interchangeable.",
            "Matching layer count does not make hidden states or weight matrices share a coordinate basis.",
            "Do not average or concatenate teacher experts into the student MLP without function-level validation.",
        ],
    }

class StreamingActivationProjector:
    """Mergeable sufficient statistics for teacher-hidden to student-hidden ridge maps."""
    def __init__(self, source_dim: int, target_dim: int, ridge: float = 1e-3):
        if source_dim <= 0 or target_dim <= 0:
            raise ValueError("activation dimensions must be positive")
        if not math.isfinite(ridge) or ridge < 0:
            raise ValueError("ridge must be finite and non-negative")
        self.source_dim, self.target_dim, self.ridge = int(source_dim), int(target_dim), float(ridge)
        self.train_xtx = np.zeros((source_dim, source_dim), dtype=np.float64)
        self.train_xty = np.zeros((source_dim, target_dim), dtype=np.float64)
        self.train_y2, self.train_rows = 0.0, 0
        self.validation_xtx = np.zeros((source_dim, source_dim), dtype=np.float64)
        self.validation_xty = np.zeros((source_dim, target_dim), dtype=np.float64)
        self.validation_y2, self.validation_rows = 0.0, 0

    def add_batch(self, teacher_hidden: np.ndarray, student_hidden: np.ndarray, *, split: str,
                  valid_mask: np.ndarray | None = None) -> None:
        x, y = np.asarray(teacher_hidden, dtype=np.float64), np.asarray(student_hidden, dtype=np.float64)
        if x.ndim != 2 or y.ndim != 2 or x.shape[0] != y.shape[0]:
            raise ValueError("teacher/student activations must be 2D and have the same token count")
        if x.shape[1] != self.source_dim or y.shape[1] != self.target_dim:
            raise ValueError("activation width differs from projector configuration")
        if valid_mask is not None:
            mask = np.asarray(valid_mask, dtype=bool)
            if mask.ndim != 1 or mask.shape[0] != x.shape[0]:
                raise ValueError("valid_mask must have one boolean per token row")
            x, y = x[mask], y[mask]
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise FloatingPointError("non-finite hidden activation")
        if split == "train":
            xtx, xty = self.train_xtx, self.train_xty
            self.train_y2 += float(np.sum(y * y)); self.train_rows += x.shape[0]
        elif split == "validation":
            xtx, xty = self.validation_xtx, self.validation_xty
            self.validation_y2 += float(np.sum(y * y)); self.validation_rows += x.shape[0]
        else:
            raise ValueError("split must be exactly 'train' or 'validation'")
        xtx += x.T @ x
        xty += x.T @ y

    def merge(self, other: "StreamingActivationProjector") -> None:
        if (self.source_dim, self.target_dim, self.ridge) != (other.source_dim, other.target_dim, other.ridge):
            raise ValueError("cannot merge projector statistics with different dimensions/ridge")
        for name in ("train_xtx", "train_xty", "validation_xtx", "validation_xty"):
            getattr(self, name)[:] += getattr(other, name)
        for name in ("train_y2", "train_rows", "validation_y2", "validation_rows"):
            setattr(self, name, getattr(self, name) + getattr(other, name))

    def fit(self, *, minimum_training_rows: int = 1) -> np.ndarray:
        if self.train_rows < minimum_training_rows:
            raise ValueError(f"only {self.train_rows} training rows; need at least {minimum_training_rows}")
        system = self.train_xtx.copy()
        system.flat[:: self.source_dim + 1] += self.ridge
        try:
            projection = np.linalg.solve(system, self.train_xty)
        except np.linalg.LinAlgError as exc:
            raise RuntimeError("ridge projection solve failed") from exc
        if not np.isfinite(projection).all():
            raise FloatingPointError("projection contains non-finite values")
        return projection.astype(np.float32)

    def validation_mse(self, projection: np.ndarray) -> float:
        if self.validation_rows <= 0:
            raise ValueError("held-out validation activations are required")
        w = np.asarray(projection, dtype=np.float64)
        if w.shape != (self.source_dim, self.target_dim):
            raise ValueError("projection shape mismatch")
        quadratic = float(np.trace(w.T @ self.validation_xtx @ w))
        cross = float(np.sum(w * self.validation_xty))
        mse = (quadratic - 2.0 * cross + self.validation_y2) / (self.validation_rows * self.target_dim)
        return max(0.0, mse)

    def save(self, path: Path, projection: np.ndarray, *, layer_index: int) -> None:
        path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
        metadata = {
            "schema_version": 1,
            "kind": "calibration_projection_not_student_parameter",
            "layer_index": int(layer_index),
            "source_dim": self.source_dim, "target_dim": self.target_dim, "ridge": self.ridge,
            "training_rows": self.train_rows, "validation_rows": self.validation_rows,
            "validation_mse": self.validation_mse(projection),
            "attached_to_student_model": False,
        }
        np.savez_compressed(path, projection=np.asarray(projection, dtype=np.float32),
                            metadata=json.dumps(metadata, sort_keys=True))

def main() -> int:
    parser = argparse.ArgumentParser(description="Audit teacher-to-dense-NeuroCore structural transfer.")
    parser.add_argument("--teacher-config", type=Path, required=True)
    parser.add_argument("--student-config", type=Path, required=True)
    parser.add_argument("--teacher-tokenizer", type=Path, required=True)
    parser.add_argument("--student-tokenizer", type=Path, required=True)
    parser.add_argument("--teacher-model-id", required=True)
    parser.add_argument("--teacher-revision", required=True)
    parser.add_argument("--student-model-id", default="zenteiq-ai/Dhir-2B")
    parser.add_argument("--student-revision", default="7cbe444cd1e45e25197cfa0f683b2cb575858169")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    th, tv = tokenizer_vocab_fingerprint(args.teacher_tokenizer)
    sh, sv = tokenizer_vocab_fingerprint(args.student_tokenizer)
    report = audit_teacher_to_dense_student(
        _load_json(args.teacher_config), _load_json(args.student_config),
        teacher_vocab_sha256=th, student_vocab_sha256=sh,
        teacher_vocab_size=tv, student_vocab_size=sv,
        teacher_model_id=args.teacher_model_id, teacher_revision=args.teacher_revision,
        student_model_id=args.student_model_id, student_revision=args.student_revision,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "decision": report["decision"],
        "tokenizer_id_space_identical": report["compatibility"]["tokenizer_id_space_identical"],
        "one_to_one_layer_pairs": len(report["compatibility"]["one_to_one_layer_pairs"]),
        "direct_cross_model_tensor_copy_allowed": report["transfer_policy"]["direct_cross_model_tensor_copy_allowed"],
        "student_remains_dense": report["transfer_policy"]["student_remains_dense"],
        "output": str(args.output),
    }, ensure_ascii=False, indent=2))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
