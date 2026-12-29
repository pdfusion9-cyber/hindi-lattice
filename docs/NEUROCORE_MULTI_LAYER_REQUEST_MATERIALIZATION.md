# NeuroCore Multi-layer Request-driven Materialization

This stage extends exact parameter-map lookup across explicitly selected transformer layers. It does **not** compress the checkpoint or keep reconstructed weights as a compressed archive.

## Request format

The CLI accepts one `--layer-experts LAYER:ID[,ID...]` argument per requested layer:

```bash
python models/neurocore_edge/neurocore_multi_layer_request_runtime.py \
  --atlas-dir atlas \
  --output-dir selected-weights \
  --report neurocore-multi-layer-request-report.json \
  --layer-experts 1:1,17 \
  --layer-experts 2:1,17
```

Each layer is planned independently by the verified parameter atlas. Only W1/W2/W3 packed matrices and their reciprocal E8M0 scales for the requested experts are read and materialized. Common layer tensors may appear in the metadata plan but are not fetched by this W1/W2/W3 materialization step.

## Safety and verification

- Layer IDs are restricted to the atlas range 0..92; expert IDs to 0..895, with 1..16 unique experts per layer.
- Duplicate layer requests and duplicate experts are rejected.
- Every selected packed matrix must have exactly one reciprocal E8M0 scale record for the same expert.
- Source Safetensors headers and exact byte ranges are checked by the existing materializer against the pinned atlas.
- At most one projection output is materialized at a time; output files are deleted after SHA-256 verification.
- The uploaded artifact contains metadata and digests only, not reconstructed weight payloads.
- A successful run verifies selective real tensor materialization only. It does not demonstrate a full model forward pass, inference, routing, or training.

## Workflow

GitHub Actions runs the existing single-layer selection tests plus multi-layer isolation and validation tests, then uses the verified full parameter atlas artifact to test a real request across layers 1 and 2 for experts 1 and 17.
