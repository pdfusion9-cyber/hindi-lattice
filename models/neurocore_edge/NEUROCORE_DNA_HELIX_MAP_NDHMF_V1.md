
## Repository inventory builder (NDHMF v1.1 build step)

The tracked-source builder is \`build_neurocore_dna_helix_bundle.py\`. It constructs the map from the exact checked-out Git revision and records SHA-256 plus byte length for every tracked file under \`models/neurocore_edge/\`, \`docs/neurocore_edge/\`, and the NeuroCore GitHub Actions workflow files. Directory nodes form a deterministic root-to-module-to-artifact pyramid. The builder imports registry snapshots for model and dataset references and creates typed, globally unique external IDs and validated cross-links.

Run it from the repository root:

\`\`\`bash
PYTHONPATH=models/neurocore_edge python models/neurocore_edge/build_neurocore_dna_helix_bundle.py \\
  --repo-root . \\
  --archive-path artifacts/neurocore_model_map.ndhm \\
  --report-path artifacts/neurocore_model_map_report.json \\
  --restored-json-path artifacts/neurocore_model_map_restored.json
\`\`\`

The report records source revision, inventory counts, external-reference counts, archive bytes, SHA-256, 156 MB limit check and exact source-bundle/decoded-bundle hashes. CI uploads the archive, report and reconstructed canonical JSON as one artifact.

Important boundary: this bundle maps repository-tracked architecture and metadata. It does not synthesize trained weights, infer missing external shard files, or claim a self-contained inference checkpoint. The builder reads the live model config and records its current training and approval gates verbatim. A trained-weight genome requires a separate complete tensor/shard inventory and independently verified payload reconstruction.
