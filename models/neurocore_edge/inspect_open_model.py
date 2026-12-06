#!/usr/bin/env python3
"""Inspect a local open-weight model and produce a safe NeuroCore transfer plan.

No model code is executed and no weights are loaded by this command. It emits
metadata for a human-reviewed, immutable source manifest.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from neurocore_model_assimilator import inspect_local_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", required=True, type=Path)
    parser.add_argument("--hash-weight-shards", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    report = inspect_local_checkpoint(
        args.source_dir, hash_weight_shards=args.hash_weight_shards
    )
    # Avoid writing the entire vocabulary to the summary artifact.
    safe_report = dict(report)
    vocab = safe_report.pop("tokenizer_vocab", None)
    safe_report["tokenizer_vocab_entries"] = len(vocab) if vocab else 0
    rendered = json.dumps(safe_report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
