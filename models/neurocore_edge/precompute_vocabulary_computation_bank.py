#!/usr/bin/env python3
"""Build the pinned Dhīr-2B vocabulary computation bank on CPU; no training."""
import argparse, json, sys
from pathlib import Path
import torch
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path: sys.path.insert(0, str(HERE))
from dhir2b_neurocore import DEFAULT_MODEL_ID, Dhir2BNeuroCore
from vocabulary_computation_bank import VocabularyComputationBank
REVISION = "7cbe444cd1e45e25197cfa0f683b2cb575858169"
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--bucket-bits", type=int, default=8)
    p.add_argument("--chunk-size", type=int, default=1024)
    a = p.parse_args()
    if not 1 <= a.threads <= 4: raise ValueError("CPU runner thread count must be 1..4")
    torch.set_num_threads(a.threads)
    model, tokenizer, _ = Dhir2BNeuroCore.import_pretrained(
        model_id=DEFAULT_MODEL_ID, revision=REVISION, dtype=torch.bfloat16)
    report = VocabularyComputationBank.build(
        model.backbone.get_input_embeddings(), tokenizer, a.output_dir,
        model_id=DEFAULT_MODEL_ID, model_revision=REVISION,
        bucket_bits=a.bucket_bits, chunk_size=a.chunk_size, threads=a.threads)
    report.update({"model_weights_modified": False, "optimizer_steps": 0,
                   "training_performed": False, "device": "cpu"})
    print(json.dumps(report, ensure_ascii=False, indent=2))
if __name__ == "__main__": main()
