"""Fingerprint pinned Dhīr tokenizer only; no model weights are loaded."""
from __future__ import annotations
import argparse, json
from pathlib import Path
from transformers import PreTrainedTokenizerFast
from neurocore_tokenizer import NeuroCoreTokenizer
from dhir2b_neurocore import DEFAULT_MODEL_ID

PINNED_REVISION = "7cbe444cd1e45e25197cfa0f683b2cb575858169"
EXPECTED_VOCAB_SIZE = 131072

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,required=True)
    args=parser.parse_args()
    raw=PreTrainedTokenizerFast.from_pretrained(
        DEFAULT_MODEL_ID,revision=PINNED_REVISION,trust_remote_code=False
    )
    tokenizer=NeuroCoreTokenizer.from_tokenizer(
        raw,base_model_id=DEFAULT_MODEL_ID,base_revision=PINNED_REVISION,
        expected_vocab_size=EXPECTED_VOCAB_SIZE
    )
    output=args.output_dir
    output.mkdir(parents=True,exist_ok=True)
    tokenizer.save_pretrained(str(output/"tokenizer"))
    metadata=tokenizer.neurocore_manifest
    report={
        "status":"TOKENIZER_FINGERPRINT_ONLY_NO_MODEL_WEIGHTS_NO_TRAINING",
        "base_model_id":DEFAULT_MODEL_ID,
        "base_model_revision":PINNED_REVISION,
        "vocab_size":len(tokenizer),
        "tokenizer_vocab_sha256":metadata["tokenizer_vocab_sha256"],
        "chat_template_sha256":metadata["chat_template_sha256"],
        "tokenizer_files_sha256":metadata.get("tokenizer_files_sha256"),
        "model_weights_loaded":False,"forward_pass_performed":False,
        "optimizer_steps":0,"human_approval_granted":False
    }
    (output/"tokenizer_fingerprint_report.json").write_text(
        json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8"
    )
    print(json.dumps(report,ensure_ascii=False,indent=2))

if __name__=="__main__": main()
