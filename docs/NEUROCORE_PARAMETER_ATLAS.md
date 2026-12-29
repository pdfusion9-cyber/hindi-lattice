# NeuroCore Full Internal Parameter Atlas

This is a metadata-only, operation-aware map for the immutable Kimi K3.1 checkpoint. It is rebuilt from the already validated 20-worker shard inventory in run [#51983397290](https://github.com/pdfusion9-cyber/hindi-lattice/actions/runs/51983397290).

## Reconciled source inventory

- Model: \`moonshotai/Kimi-K3.1-Pro\`
- Revision: \`c51ef0766d2cef8b78c972f97710245f9866c939\`
- Source index SHA-256: \`6500b553254ae3955e19bbf93d8cf3eee17101df4430493b33ce44d8ea1e2925\`
- Tensor records: **497,340**
- Source shards: **96**
- Decoder chromosomes: **93**, plus one shared chromosome
- MXFP4 packed / E8M0 scale pairs: **247,296 / 247,296**
- Indexed source payload: **1,561,217,377,280 bytes**
- Shape-derived logical parameter estimate: **2,780,110,363,392 elements**

## Build

The GitHub Actions workflow partitions metadata work over 20 workers. Every worker and the merge job have a 10-minute timeout. It reads only the verified source tensor metadata and shard headers; it does not download weight payloads.

The final Actions artifact contains:
- a sorted gzip JSONL file with one record per tensor;
- a reconciled summary with role, storage, byte and hash totals;
- a 93-layer execution graph with KDA/DSA, AttnRes and MoE topology.

## Interpretation

This is a complete tensor locator and operation map, **not** a compressed checkpoint. \`NCGF1-GENE\` and \`NCGF1-ATOM\` are deterministic per-tensor identifiers; they are not learned value atoms or codebook assignments. Canonical dictionary learning and full weight reconstruction remain separate stages. No model weights are modified and no training is performed by this workflow.
