# Kimi K3.1 Pro shard ingestion and tensor Atlas

- Source: `moonshotai/Kimi-K3.1-Pro`
- Pinned revision: `c51ef0766d2cef8b78c972f97710245f9866c939`
- Published scale: 2.8T total parameters, 104B active, 93 layers, 896 experts, 16 selected experts/token, 160K vocabulary.
- Published checkpoint: 96 Safetensors shards, approximately 1.56 TB.
- Upstream describes MXFP4 weights/MXFP8 activations. This reader retains source Safetensors dtype and treats U8 payloads as opaque; U8 alone is not assumed to be an MXFP4 decoder.

## What this commit adds

`kimi_shard_atlas_ingest.py` reads the Safetensors index and one shard at a time, validates tensor names, shapes, dtype and offsets, then hashes payloads in bounded chunks (default 16 MiB). Each completed chunk is committed to SQLite. Atlas JSONL records source revision, tensor name/shape/dtype/offset, layer/expert hints, stable atom ID, group and per-chunk hash. It categorizes shared, layer, attention, expert, router, embedding, vision, normalization, feed-forward and other tensors.

The same SQLite DB resumes an interrupted run and skips already committed chunks. It refuses to resume if model revision, index, chunk size, worker count, tensor metadata or shard file identity changed. Use one DB per worker and unique worker indices.

## Run locally

```bash
python models/neurocore_edge/kimi_shard_atlas_ingest.py \
  --model-dir /path/to/Kimi-K3.1-Pro \
  --state-db /persistent/kimi/worker-00.sqlite3 \
  --output-dir /persistent/kimi/atlas-00 \
  --model-id moonshotai/Kimi-K3.1-Pro \
  --revision c51ef0766d2cef8b78c972f97710245f9866c939 \
  --worker-count 20 --worker-index 0 --chunk-mib 16
```

Resume validation: run once with `--max-new-chunks 1`, then rerun without the cap using the same DB.

## Current boundary

This is real local checkpoint shard ingestion and Atlas indexing, not a NeuroCore weight transplant or training run. Kimi's 93-layer MoE/KDA/DSA network is not interchangeable with NeuroCore/Dhīr tensor coordinates. This code does not copy weights into NeuroCore, decode packed quantization, ternary-convert weights, or start training. A subsequent conversion/distillation needs explicit mapping, license review and validated evaluation. The upstream model has a custom `kimi-k3.1-pro` license; inspect its LICENSE before redistribution, derivative work or training.

Full ingestion requires the upstream approximately 1.56 TB checkpoint plus additional cache, SQLite and Atlas storage. This workflow does not automatically download the full checkpoint to GitHub-hosted runners.
