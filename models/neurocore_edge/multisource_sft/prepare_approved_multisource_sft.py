"""Fetch pinned, license-approved sources and prepare a small, reproducible NeuroCore SFT pilot."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import urllib.request
from collections import Counter
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import HfApi

SEED = 20261219
MAX_TRAIN_PER_SOURCE = 1000
VAL_PER_SOURCE = 8
SOURCES = [
    {
        "id": "openai/grade-school-math",
        "revision": "3101c7d5072418e28b9008a6636bde82a006892c",
        "split": "train",
        "license": "MIT",
        "language": "en",
        "kind": "gsm8k",
    },
    {
        "id": "tau/commonsense_qa",
        "revision": None,
        "split": "train",
        "license": "MIT",
        "language": "en",
        "kind": "commonsenseqa",
    },
    {
        "id": "allenai/ai2_arc",
        "revision": None,
        "config": "ARC-Challenge",
        "row_source": "allenai/ai2_arc:ARC-Challenge",
        "split": "train",
        "license": "CC-BY-SA-4.0",
        "language": "en",
        "kind": "arc",
    },
    {
        "id": "allenai/ai2_arc",
        "revision": None,
        "config": "ARC-Easy",
        "row_source": "allenai/ai2_arc:ARC-Easy",
        "split": "train",
        "license": "CC-BY-SA-4.0",
        "language": "en",
        "kind": "arc",
    },
    {
        "id": "aaditya/databricks-dolly-15k-Hindi",
        "revision": None,
        "split": "train",
        "license": "CC-BY-SA-3.0",
        "language": "hi",
        "kind": "dolly",
    },
]


def sha(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def normrow(index, lang, task, prompt, response, source, license_name):
    if not all(isinstance(value, str) and value.strip() for value in (prompt, response)):
        raise ValueError(f"empty prompt/response in {source} row {index}")
    return {
        "id": f"{source.replace('/', '_')}-{index}",
        "language": lang,
        "task": str(task or "instruction_following"),
        "prompt": prompt.strip(),
        "response": response.strip(),
        "source_dataset": source,
        "source_license": license_name,
    }


def convert(source, row, index):
    kind = source["kind"]
    source_key = source.get("row_source", source["id"])
    license_name = source["license"]
    language = source["language"]

    if kind == "gsm8k":
        return normrow(
            index, language, "math_reasoning",
            "Solve this math word problem. Show concise calculation steps and the final answer.\n\n"
            + row["question"],
            row["answer"], source_key, license_name,
        )

    if kind == "commonsenseqa":
        question = row["question"]
        stem = question.get("stem", "") if isinstance(question, dict) else str(question)
        choices = row["choices"]
        if isinstance(choices, dict):
            pairs = list(zip(choices.get("label", []), choices.get("text", [])))
        else:
            pairs = [(choice.get("label"), choice.get("text")) for choice in choices]
        answer_key = row["answerKey"]
        answer_text = next((text for label, text in pairs if label == answer_key), None)
        if not stem.strip() or not pairs or answer_text is None:
            raise ValueError("CommonsenseQA malformed question/choices/answerKey")
        options = "\n".join(f"{label}. {text}" for label, text in pairs)
        prompt = "Choose the best commonsense answer and explain briefly.\n\n" + stem + "\n" + options
        return normrow(
            index, language, "commonsense_reasoning",
            prompt, f"{answer_key}. {answer_text}", source_key, license_name,
        )

    if kind == "arc":
        question = row["question"]
        choices = row["choices"]
        labels = choices["label"]
        texts = choices["text"]
        answer_key = row["answerKey"]
        if len(labels) != len(texts) or answer_key not in labels:
            raise ValueError("ARC malformed choice/answerKey schema")
        options = "\n".join(f"{label}. {text}" for label, text in zip(labels, texts))
        answer_text = texts[labels.index(answer_key)]
        prompt = (
            "Answer this science question, choose an option, and explain the scientific basis.\n\n"
            + question + "\n" + options
        )
        return normrow(
            index, language, "science_reasoning",
            prompt, f"{answer_key}. {answer_text}", source_key, license_name,
        )

    if kind == "dolly":
        # The published Hindi mirror has separate English and Hindi columns.
        instruction = row.get("hindi_instruction") or ""
        context = row.get("hindi_input") or ""
        response = row.get("hindi_output") or ""
        category = row.get("hindi_category") or "instruction_following"
        prompt = instruction + ("\n\nसंदर्भ:\n" + context if context else "")
        return normrow(
            index, language, category,
            prompt, response, source_key, license_name,
        )

    raise ValueError(f"unknown source kind: {kind}")


def load_source_rows(source, revision):
    if source["kind"] == "gsm8k":
        # Fetch the exact pinned upstream JSONL blob; do not pass a SHA to git --branch.
        url = (
            "https://raw.githubusercontent.com/openai/grade-school-math/"
            + revision + "/grade_school_math/data/train.jsonl"
        )
        with urllib.request.urlopen(url, timeout=90) as response:
            payload = response.read().decode("utf-8")
        return [json.loads(line) for line in payload.splitlines() if line.strip()]

    kwargs = {
        "path": source["id"],
        "split": source["split"],
        "revision": revision,
        "trust_remote_code": False,
    }
    if source.get("config"):
        kwargs["name"] = source["config"]
    return load_dataset(**kwargs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--locked-manifest", type=Path, default=None,
                        help="Reuse immutable source revisions and verify exact global dataset hashes")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    locked_revisions = {}
    locked_manifest = None
    if args.locked_manifest is not None:
        locked_manifest = json.loads(args.locked_manifest.read_text(encoding="utf-8"))
        for item in locked_manifest.get("sources", []):
            key = (item["dataset_id"], item.get("config"))
            revision = item.get("revision")
            if not revision or len(revision) != 40:
                raise ValueError(f"locked source revision is not immutable: {key}")
            if key in locked_revisions:
                raise ValueError(f"duplicate locked source entry: {key}")
            locked_revisions[key] = revision

    train_rows = []
    validation_rows = []
    provenance = []

    for source in SOURCES:
        source_key = (source["id"], source.get("config"))
        locked_revision = locked_revisions.get(source_key)
        if locked_manifest is not None and locked_revision is None:
            raise ValueError(f"source is missing from locked manifest: {source_key}")
        if source["revision"] and locked_revision and source["revision"] != locked_revision:
            raise ValueError(f"locked revision conflicts with pinned source: {source_key}")
        revision = source["revision"] or locked_revision or HfApi().dataset_info(
            source["id"], revision="main"
        ).sha
        if not revision or len(revision) != 40:
            raise RuntimeError("unable to pin immutable dataset revision: " + source["id"])

        dataset_rows = load_source_rows(source, revision)
        normalized = []
        skipped_empty_hindi = 0
        for index, record in enumerate(dataset_rows):
            if source["kind"] == "dolly":
                if not (record.get("hindi_instruction") and record.get("hindi_output")):
                    skipped_empty_hindi += 1
                    continue
            try:
                normalized.append(convert(source, record, index))
            except Exception as error:
                raise RuntimeError(
                    f"schema conversion failed source={source['id']} "
                    f"revision={revision} config={source.get('config')} "
                    f"row={index} keys={list(record.keys())}: {error}"
                ) from error

        if len(normalized) <= VAL_PER_SOURCE:
            raise RuntimeError("source too small for deterministic holdout: " + source["id"])

        rng = random.Random(SEED + len(source.get("row_source", source["id"])))
        rng.shuffle(normalized)
        validation = normalized[:VAL_PER_SOURCE]
        training = normalized[VAL_PER_SOURCE:VAL_PER_SOURCE + MAX_TRAIN_PER_SOURCE]
        if not training or not validation:
            raise RuntimeError("empty train/validation partition: " + source["id"])

        train_rows.extend(training)
        validation_rows.extend(validation)
        source_url = (
            "https://github.com/openai/grade-school-math"
            if source["kind"] == "gsm8k"
            else "https://huggingface.co/datasets/" + source["id"]
        )
        provenance.append({
            "dataset_id": source["id"],
            "source_key": source.get("row_source", source["id"]),
            "revision": revision,
            "config": source.get("config"),
            "upstream_split": source["split"],
            "license": source["license"],
            "language": source["language"],
            "source_rows": len(dataset_rows),
            "skipped_empty_hindi_rows": skipped_empty_hindi,
            "normalized_train_rows": len(training),
            "normalized_validation_rows": len(validation),
            "source_url": source_url,
            "train_sha256": sha(json.dumps(training, ensure_ascii=False, sort_keys=True).encode()),
            "validation_sha256": sha(json.dumps(validation, ensure_ascii=False, sort_keys=True).encode()),
            "attribution_required": True,
        })

    def write_jsonl(filename, rows):
        payload = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode()
        (args.output / filename).write_bytes(payload)
        return sha(payload)

    train_hash = write_jsonl("train.jsonl", train_rows)
    validation_hash = write_jsonl("validation.jsonl", validation_rows)
    languages = dict(Counter(row["language"] for row in train_rows + validation_rows))
    partitions = {
        "train": dict(Counter(row["language"] for row in train_rows)),
        "validation": dict(Counter(row["language"] for row in validation_rows)),
    }
    manifest = {
        "schema_version": 1,
        "dataset_id": "neurocore_multisource_sft_v1",
        "created_utc": "2026-12-19",
        "seed": SEED,
        "source_registry": "approved_source_registry.json",
        "sources": provenance,
        "train_rows": len(train_rows),
        "validation_rows": len(validation_rows),
        "languages": languages,
        "partition_language_counts": partitions,
        "train_sha256": train_hash,
        "validation_sha256": validation_hash,
        "train_source_license_terms": ["MIT", "CC-BY-SA-4.0", "CC-BY-SA-3.0"],
        "raw_data_redistribution_allowed": False,
        "training_authorization": "bounded internal research pilot only; up to 20 LoRA optimizer steps",
        "base_weights_trainable": False,
        "base_weights_merge_or_overwrite": False,
        "official_test_splits_used": False,
        "validation_used_for_optimizer_updates": False,
        "permissions": {
            "cpu_mechanics_pilot_only": True,
            "internal_training_allowed": True,
            "scale_training_approved": False,
        },
        "requires_independent_review_before_optimizer_steps": False,
        "internal_training_approval": {
            "approved": False,
            "approval_id": None,
            "reviewer": None,
            "reviewed_at": None,
        },
    }
    (args.output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    if locked_manifest is not None:
        if train_hash != locked_manifest.get("train_sha256"):
            raise RuntimeError("reconstructed train data does not match locked SHA-256")
        if validation_hash != locked_manifest.get("validation_sha256"):
            raise RuntimeError("reconstructed validation data does not match locked SHA-256")
        expected_sources = sorted(
            (item["dataset_id"], item.get("config"), item["revision"])
            for item in locked_manifest.get("sources", [])
        )
        actual_sources = sorted(
            (item["dataset_id"], item.get("config"), item["revision"])
            for item in provenance
        )
        if actual_sources != expected_sources:
            raise RuntimeError("reconstructed source revisions differ from the lock manifest")

    print(json.dumps({
        "status": "DATA_READY_AND_HASHED",
        "train_rows": len(train_rows),
        "validation_rows": len(validation_rows),
        "source_count": len(provenance),
        "languages": languages,
        "train_sha256": train_hash,
        "validation_sha256": validation_hash,
        "optimizer_steps_performed": 0,
        "model_weights_modified": False,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
