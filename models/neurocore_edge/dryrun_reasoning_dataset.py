"""Tokenize and audit candidate SFT rows with pinned Dhīr; never load model weights."""
from __future__ import annotations
import argparse, hashlib, json, statistics
from pathlib import Path
from transformers import PreTrainedTokenizerFast
from neurocore_tokenizer import NeuroCoreTokenizer, tokenizer_files_sha256
from dhir2b_neurocore import DEFAULT_MODEL_ID
from cpu_lora_pilot import MODEL_REVISION, encode_sft_row, load_jsonl
from validate_reasoning_dataset import validate_dataset

EXPECTED_VOCAB_SIZE = 131072
EXPECTED_VOCAB_SHA256 = "cff9e969e05108763f796df6dafd614ee8159ebbf3cc165594265fa0ea02ee9c"
EXPECTED_CHAT_TEMPLATE_SHA256 = "4bc9a0aac3faabc9a7399b1df253929f73d0448329f55d6700a73a0fff7c2305"
EXPECTED_TRAIN_SHA256 = "324bbf7182d587ad7c47a7d09c47da80fe0faea62e004db597b13eb481b4ae45"
EXPECTED_VALIDATION_SHA256 = "2ddaa6d9186ea1208f0da36b7cede65477c4cfe179e097d5b086b6e7463ff61f"

def sha256_file(path: Path) -> str:
    digest=hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b""):
            digest.update(chunk)
    return digest.hexdigest()

def audit_split(tokenizer, rows, split):
    lengths=[]
    target_counts=[]
    ids=[]
    for row in rows:
        encoded=encode_sft_row(tokenizer,row)
        input_ids=encoded["input_ids"]
        labels=encoded["labels"]
        sequence_length=int(input_ids.shape[-1])
        target_count=int(labels.ne(-100).sum().item())
        if sequence_length < 2 or target_count < 1:
            raise RuntimeError(f"invalid or empty completion mask: {row['id']}")
        if not bool(labels[:, :].eq(-100).sum().item() >= 1):
            raise RuntimeError(f"prompt labels were not masked: {row['id']}")
        lengths.append(sequence_length)
        target_counts.append(target_count)
        ids.append(row["id"])
    return {
        "split":split,"rows":len(rows),"row_ids":ids,
        "min_sequence_tokens":min(lengths),
        "max_sequence_tokens":max(lengths),
        "mean_sequence_tokens":round(statistics.mean(lengths),3),
        "total_supervised_completion_tokens":sum(target_counts),
        "min_supervised_completion_tokens":min(target_counts),
        "max_supervised_completion_tokens":max(target_counts),
    }

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir",type=Path,default=Path(__file__).parent/"reasoning_sft_candidate_v2")
    parser.add_argument("--output-dir",type=Path,required=True)
    args=parser.parse_args()
    static_report=validate_dataset(args.data_dir)
    train_path=args.data_dir/"train.jsonl"
    validation_path=args.data_dir/"validation.jsonl"
    train_rows=load_jsonl(train_path)
    validation_rows=load_jsonl(validation_path)
    train_sha=sha256_file(train_path)
    validation_sha=sha256_file(validation_path)
    if train_sha != EXPECTED_TRAIN_SHA256 or validation_sha != EXPECTED_VALIDATION_SHA256:
        raise RuntimeError("candidate dataset hashes changed; review and fingerprint pins must be refreshed")

    raw=PreTrainedTokenizerFast.from_pretrained(
        DEFAULT_MODEL_ID,revision=MODEL_REVISION,trust_remote_code=False
    )
    tokenizer=NeuroCoreTokenizer.from_tokenizer(
        raw,base_model_id=DEFAULT_MODEL_ID,base_revision=MODEL_REVISION,
        expected_vocab_size=EXPECTED_VOCAB_SIZE
    )
    manifest=tokenizer.neurocore_manifest
    if manifest["tokenizer_vocab_sha256"] != EXPECTED_VOCAB_SHA256:
        raise RuntimeError("Dhīr tokenizer vocabulary SHA-256 mismatch")
    if manifest["chat_template_sha256"] != EXPECTED_CHAT_TEMPLATE_SHA256:
        raise RuntimeError("Dhīr chat-template SHA-256 mismatch")

    args.output_dir.mkdir(parents=True,exist_ok=True)
    tokenizer_dir=args.output_dir/"tokenizer"
    tokenizer.save_pretrained(str(tokenizer_dir))
    files_sha=tokenizer_files_sha256(tokenizer_dir)
    train_audit=audit_split(tokenizer,train_rows,"train")
    validation_audit=audit_split(tokenizer,validation_rows,"validation")
    if train_audit["rows"]!=40 or validation_audit["rows"]!=20:
        raise RuntimeError("unexpected candidate dataset inventory")
    report={
      "status":"CANDIDATE_TOKENIZER_DRYRUN_PASSED_NO_MODEL_WEIGHTS_NO_TRAINING",
      "dataset_id":"neurocore_reasoning_sft_candidate_v2",
      "base_model_id":DEFAULT_MODEL_ID,
      "base_model_revision":MODEL_REVISION,
      "tokenizer_vocab_size":len(tokenizer),
      "tokenizer_vocab_sha256":manifest["tokenizer_vocab_sha256"],
      "chat_template_sha256":manifest["chat_template_sha256"],
      "tokenizer_files_sha256":files_sha,
      "train_sha256":train_sha,"validation_sha256":validation_sha,
      "static_quality_report":static_report,
      "train":train_audit,"validation":validation_audit,
      "validation_rows_used_for_optimizer":0,
      "truncation_applied":False,
      "native_chat_template_prefix_check":True,
      "completion_only_label_masking":True,
      "model_weights_loaded":False,"model_forward_pass_performed":False,
      "optimizer_created":False,"optimizer_steps":0,
      "training_authorized":False,"human_semantic_review_completed":False,
      "interpretation":"Tokenizer and data pipeline validation only; this does not assess model outputs or approve training."
    }
    (args.output_dir/"candidate_tokenizer_dryrun_report.json").write_text(
      json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8"
    )
    print(json.dumps(report,ensure_ascii=False,indent=2))

if __name__=="__main__": main()
