import json
import tempfile
import unittest
from pathlib import Path

import neurocore_kimi_parameter_atlas as atlas


class ParameterAtlasTests(unittest.TestCase):
    def test_shared_expert_is_not_routed_expert(self):
        out = atlas.classify("language_model.model.layers.1.block_sparse_moe.shared_experts.gate_proj.weight")
        self.assertEqual(out["role"], "shared_expert")
        self.assertIsNone(out["expert"])

    def test_routed_expert_and_router(self):
        expert = atlas.classify("language_model.model.layers.1.block_sparse_moe.experts.895.w3.weight_packed")
        router = atlas.classify("language_model.model.layers.92.block_sparse_moe.gate.e_score_correction_bias")
        self.assertEqual((expert["role"], expert["layer"], expert["expert"]), ("routed_expert", 1, 895))
        self.assertEqual((router["role"], router["layer"]), ("router", 92))

    def test_vision_block_index_is_not_decoder_layer(self):
        name = "vision_tower.encoder.blocks.0.mlp.fc0.weight"
        row = {"tensor_key": name, "source_model": atlas.MODEL_ID,
               "source_revision": atlas.REVISION, "index_sha256": atlas.INDEX_SHA256,
               "source_shard": "model-00001-of-000096.safetensors", "shape": [2, 2],
               "stored_dtype": "BF16", "data_offsets": [0, 8], "stored_bytes": 8,
               "layer_index": 0, "expert_index": None}
        shard = {"source_shard": row["source_shard"], "header_bytes": 8,
                 "shard_size_bytes": 16, "header_sha256": "a" * 64}
        out = atlas.tensor_record(row, shard)
        self.assertEqual(out["role"], "vision")
        self.assertIsNone(out["layer_index"])
        self.assertEqual(out["source_atlas_layer_index"], 0)
        self.assertEqual(out["chromosome_name"], "shared")

    def test_worker_emits_operation_aware_shard(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); src = root / "src"; out = root / "out"; src.mkdir()
            shard_name = "model-00001-of-000096.safetensors"
            shard = {"source_shard": shard_name, "header_bytes": 8,
                     "shard_size_bytes": 16, "tensor_count": 1,
                     "tensor_payload_bytes": 8, "header_sha256": "b" * 64}
            (src / "worker-00.shards.json").write_text(json.dumps([shard]))
            summary = {"status": "SHARD_HEADERS_VALIDATED_NO_WEIGHT_PAYLOAD_FETCHED",
                       "worker_index": 0, "worker_count": 20,
                       "source_model": atlas.MODEL_ID, "source_revision": atlas.REVISION,
                       "index_sha256": atlas.INDEX_SHA256,
                       "assigned_shards": [shard_name], "tensors_validated": 1}
            (src / "worker-00.summary.json").write_text(json.dumps(summary))
            row = {"source_model": atlas.MODEL_ID, "source_revision": atlas.REVISION,
                   "index_sha256": atlas.INDEX_SHA256, "source_shard": shard_name,
                   "tensor_key": "language_model.model.layers.1.block_sparse_moe.shared_experts.gate_proj.weight",
                   "shape": [2, 2], "stored_dtype": "BF16", "data_offsets": [0, 8],
                   "stored_bytes": 8, "layer_index": 1, "expert_index": None}
            (src / "worker-00.tensors.jsonl").write_text(json.dumps(row) + "\n")
            report = atlas.run_worker(src, out, 0)
            self.assertEqual(report["status"], "PASS_PARAMETER_ATLAS_WORKER")
            self.assertEqual(report["role_counts"], {"shared_expert": 1})
            records = list(atlas.iter_records(out / "worker-00.parameter-map.jsonl.gz"))
            self.assertEqual(records[0]["operation_family"], "moe.shared_expert")
            self.assertEqual(records[0]["operation_node"], "shared_gate_proj")

    def test_kda_dsa_partition(self):
        self.assertEqual(len(atlas.DSA), 24)
        self.assertEqual(len(atlas.KDA), 69)
        self.assertEqual(set(atlas.DSA) | set(atlas.KDA), set(range(93)))
        self.assertFalse(set(atlas.DSA) & set(atlas.KDA))


if __name__ == "__main__":
    unittest.main(verbosity=2)
