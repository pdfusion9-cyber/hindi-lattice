"""Turn indexed user documents into a provenance-locked dense-training corpus.

This is distinct from retrieval: the resulting text sequences are targets for
causal language-model training. Source documents stay in the local document
index; this module makes no network requests and uploads nothing.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

from text_chunking import split_text_chunks

BASE_MODEL_ID = "zenteiq-ai/Dhir-2B"
BASE_MODEL_REVISION = "7cbe444cd1e45e25197cfa0f683b2cb575858169"
ARCHITECTURE_VERSION = "0.5.0-dhir-native-noexperts"
DATASET_SCHEMA_VERSION = 1


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_json(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows
    ).encode("utf-8")
    path.write_bytes(payload)
    return sha256_bytes(payload)


def _load_indexed_documents(documents_dir: Path) -> list[dict[str, Any]]:
    root = Path(documents_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"indexed documents directory not found: {root}")
    documents: list[dict[str, Any]] = []
    seen_sources: set[str] = set()
    for manifest_path in sorted(root.glob("*/manifest.json")):
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        document_id = manifest.get("document_id")
        if not isinstance(document_id, str) or not document_id:
            raise ValueError(f"invalid document_id in {manifest_path}")
        if manifest.get("status") not in {"INGESTED_LOCAL_ONLY", "INGESTED_RETRIEVAL_READY"}:
            raise PermissionError(f"document is not in a readable indexed state: {document_id}")
        text_name = manifest.get("extracted_text_file", "extracted.txt")
        if text_name != "extracted.txt":
            raise ValueError("unexpected extracted-text filename in document manifest")
        text_path = (manifest_path.parent / text_name).resolve()
        if text_path.parent != manifest_path.parent.resolve() or not text_path.is_file():
            raise ValueError(f"extracted text is missing or escaped its document directory: {document_id}")
        text = text_path.read_text(encoding="utf-8")
        digest = sha256_bytes(text.encode("utf-8"))
        if digest != manifest.get("extracted_text_sha256"):
            raise ValueError(f"extracted-text SHA-256 mismatch: {document_id}")
        source_hash = manifest.get("source_sha256")
        if not isinstance(source_hash, str) or len(source_hash) != 64:
            raise ValueError(f"source SHA-256 missing: {document_id}")
        if not text.strip() or len(text) > 20_000_000:
            raise ValueError(f"document is empty or exceeds the 20 MB text safety bound: {document_id}")
        if digest in seen_sources:
            continue
        seen_sources.add(digest)
        documents.append({
            "document_id": document_id,
            "source_sha256": source_hash,
            "text_sha256": digest,
            "source_label": str(manifest.get("source_label") or "local-document")[:200],
            "source_url": manifest.get("source_url"),
            "license_id": str(manifest.get("license_id") or "unreviewed"),
            "license_terms_url": manifest.get("license_terms_url"),
            "training_rights_confirmed": manifest.get("training_rights_confirmed") is True,
            "personal_data_reviewed": manifest.get("personal_data_reviewed") is True,
            "text": text,
        })
    if not documents:
        raise ValueError("document index contains no verified extracted documents")
    return documents


def _split_documents(
    documents: list[dict[str, Any]], *, validation_fraction: float,
    chunk_chars: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    if not 0.05 <= validation_fraction <= 0.40:
        raise ValueError("validation_fraction must be between 0.05 and 0.40")
    prepared = []
    for document in documents:
        chunks = split_text_chunks(
            document["text"], chunk_chars=chunk_chars, overlap_chars=0
        )
        chunks = [chunk for chunk in chunks if len(chunk.strip()) >= 80]
        if chunks:
            prepared.append({**document, "chunks": chunks})
    if not prepared:
        raise ValueError("no document chunks meet the minimum 80-character training bound")

    train_rows: list[dict[str, Any]] = []
    validation_rows: list[dict[str, Any]] = []
    split_audit: dict[str, Any] = {"strategy": None, "training_document_ids": [], "validation_document_ids": []}

    if len(prepared) >= 2:
        ordered = sorted(
            prepared,
            key=lambda row: hashlib.sha256(row["document_id"].encode("utf-8")).hexdigest(),
        )
        validation_count = max(1, min(len(ordered) - 1, round(len(ordered) * validation_fraction)))
        validation_docs = ordered[:validation_count]
        train_docs = ordered[validation_count:]
        split_audit["strategy"] = "document_level_hash_split_no_cross_document_leakage"
        split_audit["training_document_ids"] = [row["document_id"] for row in train_docs]
        split_audit["validation_document_ids"] = [row["document_id"] for row in validation_docs]
        for group, target in ((train_docs, train_rows), (validation_docs, validation_rows)):
            for document in group:
                for index, chunk in enumerate(document["chunks"]):
                    target.append({
                        "id": hashlib.sha256(
                            f'{document["document_id"]}:{index}:{sha256_bytes(chunk.encode("utf-8"))}'.encode("utf-8")
                        ).hexdigest()[:32],
                        "prompt": "नीचे दिए गए स्रोत-अंश को ध्यान से पढ़कर उसके तथ्यों को सही रूप में प्रस्तुत करें। अंश से बाहर की जानकारी न जोड़ें।",
                        "response": chunk,
                        "text": chunk,
                        "document_id": document["document_id"],
                        "source_sha256": document["source_sha256"],
                        "extracted_text_sha256": document["text_sha256"],
                        "source_label": document["source_label"],
                        "chunk_index": index,
                    })
    else:
        # A single long document is split into disjoint, non-overlapping
        # chunks; the final held-out chunks are never included in train rows.
        document = prepared[0]
        chunks = document["chunks"]
        if len(chunks) < 2:
            raise ValueError(
                "one indexed document must yield at least two non-overlapping chunks; "
                "add another document or a longer document"
            )
        validation_count = max(1, min(len(chunks) - 1, round(len(chunks) * validation_fraction)))
        split_at = len(chunks) - validation_count
        split_audit["strategy"] = "single_document_disjoint_chunk_holdout"
        split_audit["training_document_ids"] = [document["document_id"]]
        split_audit["validation_document_ids"] = [document["document_id"]]
        for index, chunk in enumerate(chunks):
            row = {
                "id": hashlib.sha256(
                    f'{document["document_id"]}:{index}:{sha256_bytes(chunk.encode("utf-8"))}'.encode("utf-8")
                ).hexdigest()[:32],
                "prompt": "नीचे दिए गए स्रोत-अंश को ध्यान से पढ़कर उसके तथ्यों को सही रूप में प्रस्तुत करें। अंश से बाहर की जानकारी न जोड़ें।",
                "response": chunk,
                "text": chunk,
                "document_id": document["document_id"],
                "source_sha256": document["source_sha256"],
                "extracted_text_sha256": document["text_sha256"],
                "source_label": document["source_label"],
                "chunk_index": index,
            }
            (train_rows if index < split_at else validation_rows).append(row)

    if not train_rows or not validation_rows:
        raise ValueError("document split must have non-empty train and held-out validation sets")
    train_hashes = {row["id"] for row in train_rows}
    validation_hashes = {row["id"] for row in validation_rows}
    if train_hashes & validation_hashes:
        raise RuntimeError("train/validation row leakage detected")
    return train_rows, validation_rows, split_audit


def build_document_training_corpus(
    documents_dir: str | Path,
    output_dir: str | Path,
    *,
    training_consent: bool,
    rights_confirmed: bool,
    personal_data_reviewed: bool,
    local_only: bool = True,
    validation_fraction: float = 0.2,
    chunk_chars: int = 1800,
    max_optimizer_steps: int = 8,
) -> dict[str, Any]:
    """Build a local-only, user-attested corpus; no optimizer or network call occurs."""
    if training_consent is not True:
        raise PermissionError("explicit user training consent is required")
    if rights_confirmed is not True:
        raise PermissionError("user must confirm the right to use every document for model training")
    if personal_data_reviewed is not True:
        raise PermissionError("documents must be reviewed for personal/sensitive data before training")
    if local_only is not True:
        raise PermissionError("this document-learning path is local-only; cloud upload is disabled")
    if isinstance(max_optimizer_steps, bool) or not isinstance(max_optimizer_steps, int) or not 1 <= max_optimizer_steps <= 64:
        raise ValueError("max_optimizer_steps must be an integer in [1, 64]")
    if not 512 <= chunk_chars <= 12000:
        raise ValueError("chunk_chars must be in [512, 12000]")

    documents = _load_indexed_documents(Path(documents_dir))
    ineligible = [
        row["document_id"] for row in documents
        if not row["training_rights_confirmed"]
        or not row["personal_data_reviewed"]
        or row["license_id"] in {"", "unreviewed", "unknown"}
    ]
    if ineligible:
        raise PermissionError(
            "documents lack per-source license/rights/privacy approval: "
            + ", ".join(ineligible[:10])
        )
    train_rows, validation_rows, split_audit = _split_documents(
        documents, validation_fraction=validation_fraction, chunk_chars=chunk_chars
    )
    target = Path(output_dir).expanduser().resolve()
    target.mkdir(parents=True, exist_ok=True)
    train_sha = _write_jsonl(target / "train.jsonl", train_rows)
    validation_sha = _write_jsonl(target / "validation.jsonl", validation_rows)
    source_ledger = [
        {
            "document_id": row["document_id"],
            "source_sha256": row["source_sha256"],
            "extracted_text_sha256": row["text_sha256"],
            "source_label": row["source_label"],
            "source_url": row["source_url"],
            "license_id": row["license_id"],
            "license_terms_url": row["license_terms_url"],
            "training_rights_confirmed": row["training_rights_confirmed"],
            "personal_data_reviewed": row["personal_data_reviewed"],
        }
        for row in sorted(documents, key=lambda item: item["document_id"])
    ]
    corpus_identity = {
        "schema_version": DATASET_SCHEMA_VERSION,
        "base_model_id": BASE_MODEL_ID,
        "base_model_revision": BASE_MODEL_REVISION,
        "architecture_version": ARCHITECTURE_VERSION,
        "source_documents": source_ledger,
        "train_sha256": train_sha,
        "validation_sha256": validation_sha,
        "split_audit": split_audit,
        "objective": "causal_language_model_next_token_prediction",
        "overlap_chars": 0,
    }
    dataset_id = "neurocore_local_docs_" + sha256_bytes(_canonical_json(corpus_identity))[:20]
    manifest = {
        **corpus_identity,
        "dataset_id": dataset_id,
        "status": "LOCAL_DOCUMENT_CORPUS_READY_FOR_REVIEWED_TRAINING",
        "source_document_count": len(documents),
        "train_examples": len(train_rows),
        "validation_examples": len(validation_rows),
        "train_sha256": train_sha,
        "validation_sha256": validation_sha,
        "raw_documents_uploaded": False,
        "network_requests_made": 0,
        "model_weights_updated": False,
        "training_performed": False,
    }
    manifest_path = target / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    approval = {
        "schema_version": 1,
        "dataset_id": dataset_id,
        "approval_id": "user-local-docs-" + sha256_bytes(_canonical_json(corpus_identity))[:16],
        "approval_scope": "user_owned_local_documents_full_dense_internal",
        "approved": True,
        "internal_training_allowed": True,
        "commercial_training_allowed": False,
        "public_redistribution_allowed": False,
        "training_consent": True,
        "rights_confirmed": True,
        "personal_data_reviewed": True,
        "local_only": True,
        "source_document_count": len(documents),
        "maximum_optimizer_steps": max_optimizer_steps,
        "validation_held_out": True,
        "content_hashes": {
            "train_sha256": train_sha,
            "validation_sha256": validation_sha,
            "dataset_manifest_sha256": sha256_file(manifest_path),
            "tokenizer_vocab_sha256": "verified_at_training_time",
        },
        "base_model_id": BASE_MODEL_ID,
        "base_model_revision": BASE_MODEL_REVISION,
        "architecture_version": ARCHITECTURE_VERSION,
        "source_ledger": source_ledger,
        "restrictions": [
            "Local-only corpus creation; no source document is uploaded by this module.",
            "Internal training only; commercial training and public checkpoint redistribution are not authorized.",
            "Held-out validation rows must never be used for optimizer updates.",
            "Only the native dense backbone may be trained; Experts, LoRA, adapters and routers are forbidden.",
            "The immutable source checkpoint must remain unchanged; write a separate candidate checkpoint.",
            "Promote the candidate only after held-out evaluation and regression benchmarks pass.",
        ],
    }
    approval_path = target / "training_approval.json"
    approval_path.write_text(json.dumps(approval, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {
        **manifest,
        "dataset_manifest_path": str(manifest_path),
        "training_approval_path": str(approval_path),
        "status": "LOCAL_DOCUMENT_CORPUS_READY_FOR_TRAINING_REVIEW",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare local indexed documents for NeuroCore dense training.")
    parser.add_argument("--documents-dir", required=True, help="LocalDocumentIndex/documents directory")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--confirm-training-consent", action="store_true")
    parser.add_argument("--confirm-rights", action="store_true")
    parser.add_argument("--confirm-personal-data-reviewed", action="store_true")
    parser.add_argument("--confirm-local-only", action="store_true")
    parser.add_argument("--max-optimizer-steps", type=int, default=8)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--chunk-chars", type=int, default=1800)
    args = parser.parse_args()
    result = build_document_training_corpus(
        args.documents_dir, args.output_dir,
        training_consent=args.confirm_training_consent,
        rights_confirmed=args.confirm_rights,
        personal_data_reviewed=args.confirm_personal_data_reviewed,
        local_only=args.confirm_local_only,
        max_optimizer_steps=args.max_optimizer_steps,
        validation_fraction=args.validation_fraction,
        chunk_chars=args.chunk_chars,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
