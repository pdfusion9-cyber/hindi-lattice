# NeuroCore: learn from indexed documents by updating dense backbone weights

## Important distinction

The existing document ingestion code extracts TXT/MD/CSV/JSON/HTML/YAML plus text-based PDF and DOCX, stores extracted text locally, chunks it, indexes it for retrieval and sends it to the local knowledge graph. That gives the model fresh reference material during inference, but it does **not** change model weights.

This branch adds a separate opt-in pipeline for actual causal language-model training on the indexed documents. It uses the native Dhīr-2B/NeuroCore dense backbone and writes a new full-dense candidate checkpoint. It does not train Experts, LoRA, adapters or routers, and it never overwrites the pinned source checkpoint.

## Pipeline

1. Ingest a document through \`LocalDocumentIndex\`. OCR/scanned PDF is still not supported by this extractor; it needs a separate OCR stage.
2. Confirm the source document is user-owned/authorized for training, check for personal/sensitive information, and give explicit training consent.
3. Build a local corpus:
   \`\`\`bash
   cd models/neurocore_edge
   python document_learning.py \
     --documents-dir ./user_index/documents \
     --output-dir ./user_document_corpus \
     --confirm-training-consent \
     --confirm-rights \
     --confirm-personal-data-reviewed \
     --confirm-local-only \
     --max-optimizer-steps 8
   \`\`\`
4. Inspect \`dataset_manifest.json\`, \`training_approval.json\`, train/validation split, and the SHA-256 source ledger. For multiple documents, split by document so text from the same document cannot appear in both train and validation. For a single long document, use disjoint, non-overlapping chunks.
5. Train a new dense candidate, with frequent resumable checkpoints:
   \`\`\`bash
   python train_document_dense.py \
     --dataset-dir ./user_document_corpus \
     --approval ./user_document_corpus/training_approval.json \
     --output-dir ./document_learning_run \
     --steps 8 \
     --max-sequence-length 1024 \
     --checkpoint-every-steps 1 \
     --max-walltime-minutes 240 \
     --threads 4
   \`\`\`
6. Continue from the candidate checkpoint with \`--resume-from ./document_learning_run/full_weight_checkpoint\`. Do not increase the step count beyond the approval ceiling without a new corpus review/approval.
7. Inspect \`document_full_weight_training_report.json\` and held-out loss/benchmarks. Candidate promotion is deliberately not automatic. Keep the original model and roll back if answer accuracy, reasoning, multilingual ability or instruction-following regresses.

## Privacy, rights and limits

- Source text and corpus remain on the local machine; this code makes no document upload/network request.
- Training approval is generated only after three explicit confirmations: training consent, rights to use each document, and personal-data review.
- Local document training is internal research only; commercial training and public checkpoint redistribution are disabled in the generated approval.
- The data manifest and approval bind the exact document, train, validation and tokenizer hashes.
- The training step is full dense causal LM, not merely document retrieval or memorization into a separate adapter.
- CI uses synthetic documents to test corpus generation, provenance, consent and split leakage. CI does not receive the user's documents and does not run a real 2B training step.
- A document corpus ready message is **not** a claim that weights were trained. Only the training report with optimizer steps and a new checkpoint confirms actual weight updates.
- A small number of CPU optimizer steps is a mechanics/learning pilot, not proof of broad mastery. Long-term learning needs diverse approved corpora, more compute, quality evaluation, and regression testing.
