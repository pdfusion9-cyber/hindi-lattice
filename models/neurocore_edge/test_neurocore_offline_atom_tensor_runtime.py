#!/usr/bin/env python3
"""Offline-only atom-map to CPU MoE integration tests."""
from __future__ import annotations

import ast
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from canonical_basis_factorization import encode_model
from canonical_atom_lazy_runtime import LazyModelAtomArchive, write_lazy_archive
from neurocore_internal_weight_generator import (
    InternalWeightGenerator,
    build_manifest,
)
from neurocore_offline_atom_tensor_runtime import OfflineAtomTensorRuntime
from neurocore_kimi_cpu_moe import (
    ExpertTensorKeys,
    KimiCpuMoERuntime,
    KimiLocalLayerKeys,
    KimiLocalMoEBlock,
)


class OfflineAtomCpuIntegrationTests(unittest.TestCase):
    def build_exact_atom_map(self, directory):
        # Every nonzero 2-value row is a scalar multiple of one canonical atom.
        # The archive therefore reconstructs this tiny fixture exactly.
        tensors = {
            "router": ([0.0, 1.0, 1.0, 0.0], (2, 2)),
            "router_bias": ([0.0, 0.0], (2,)),
            "latent_down": ([1.0, 0.0, 0.0, 1.0], (2, 2)),
            "latent_up": ([1.0, 0.0, 0.0, 1.0], (2, 2)),
            "routed_norm": ([1.0, 1.0], (2,)),
            "expert.0.w1": ([1.0, 0.0, 0.0, 1.0], (2, 2)),
            "expert.0.w3": ([1.0, 0.0, 0.0, 1.0], (2, 2)),
            "expert.0.w2": ([1.0, 0.0, 0.0, 1.0], (2, 2)),
            "expert.1.w1": ([1.0, 0.0, 0.0, 1.0], (2, 2)),
            "expert.1.w3": ([1.0, 0.0, 0.0, 1.0], (2, 2)),
            "expert.1.w2": ([1.0, 0.0, 0.0, 1.0], (2, 2)),
        }
        atoms = [(1.0, 0.0), (0.0, 1.0)]
        model = encode_model(tensors, atoms, terms=2, residual_keep=0)

        # Lossless label is allowed only because every decoded value is checked.
        for name, (original, shape) in tensors.items():
            self.assertEqual(tuple(model.decode(name)), tuple(original), name)
            self.assertEqual(tuple(model.tensors[name].shape), tuple(shape))

        archive_path = Path(directory) / "offline-model.ncaf3"
        write_lazy_archive(model, archive_path)
        reader = LazyModelAtomArchive.open(archive_path)
        decoded_hashes = {
            name: hashlib.sha256(reader.decode_f32_bytes(name)).hexdigest()
            for name in tensors
        }
        manifest = build_manifest(
            archive_path,
            reader,
            decoded_hashes,
            source_model="NeuroCore offline integration fixture",
            source_revision="synthetic-exact-atom-test",
            source_checkpoint_sha256=None,
            fidelity="lossless",
            exact=True,
        )
        manifest_path = Path(directory) / "offline-model.manifest.json"
        manifest_path.write_text(json.dumps(manifest, sort_keys=True), encoding="utf-8")
        return archive_path, manifest_path, set(tensors)

    def test_offline_map_reconstructs_router_and_selected_expert_for_cpu_forward(self):
        with tempfile.TemporaryDirectory() as directory:
            archive, manifest, all_tensor_names = self.build_exact_atom_map(directory)
            generator = InternalWeightGenerator(
                archive, manifest, cache_bytes=4096
            )
            runtime = OfflineAtomTensorRuntime(generator)

            experts = KimiCpuMoERuntime(
                runtime,
                {
                    0: ExpertTensorKeys("expert.0.w1", "expert.0.w3", "expert.0.w2"),
                    1: ExpertTensorKeys("expert.1.w1", "expert.1.w3", "expert.1.w2"),
                },
                top_k=1,
            )
            block = KimiLocalMoEBlock(
                runtime,
                experts,
                KimiLocalLayerKeys(
                    "router", "router_bias", "latent_down", "latent_up", "routed_norm"
                ),
                layer_index=1,
                num_experts=2,
                top_k=1,
                hidden_size=2,
                routed_hidden_size=2,
                moe_intermediate_size=2,
                latent_moe_use_norm=True,
            )

            # Router weights in the map produce [0, 1], so expert 1 is chosen.
            result = block.forward([1.0, 0.0])
            self.assertEqual(result["status"], "PASS_KIMI_LOCAL_ROUTER_LATENT_MOE_CPU")
            self.assertEqual(result["routing"]["expert_ids"], [1])
            self.assertEqual(len(result["output"]), 2)
            self.assertTrue(all(value == value for value in result["output"]))
            self.assertTrue(result["safety"]["router_logits_computed_from_local_mapped_weights"])
            self.assertEqual(result["safety"]["network_calls"], 0)
            self.assertFalse(result["safety"]["decoded_weights_written_to_disk"])

            stats = runtime.stats()
            self.assertFalse(stats["network_fetch_during_generation"])
            self.assertFalse(stats["original_checkpoint_required_at_runtime"])
            self.assertFalse(stats["decoded_weights_written_to_disk"])
            self.assertIn("expert.1.w1", stats["generated_tensor_names"])
            self.assertIn("expert.1.w3", stats["generated_tensor_names"])
            self.assertIn("expert.1.w2", stats["generated_tensor_names"])
            self.assertNotIn("expert.0.w1", stats["generated_tensor_names"])
            self.assertNotIn("expert.0.w3", stats["generated_tensor_names"])
            self.assertNotIn("expert.0.w2", stats["generated_tensor_names"])
            self.assertTrue(set(stats["generated_tensor_names"]).issubset(all_tensor_names))
            self.assertGreater(stats["generator"]["archive_io"]["tensor_chunks_read"], 0)

            # Only the self-contained atom archive and its manifest are runtime inputs.
            self.assertFalse(any(Path(directory).glob("*.safetensors")))
            self.assertEqual(stats["generator"]["weight_source"], "self_contained_compressed_archive")

    def test_repeated_generation_uses_bounded_ram_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            archive, manifest, _ = self.build_exact_atom_map(directory)
            generator = InternalWeightGenerator(archive, manifest, cache_bytes=128)
            runtime = OfflineAtomTensorRuntime(generator)
            first = runtime.native_matvec("router", [1.0, 0.0])
            chunks_read = generator.archive.io_stats()["tensor_chunks_read"]
            second = runtime.native_matvec("router", [1.0, 0.0])
            self.assertEqual(first, second)
            self.assertEqual(generator.archive.io_stats()["tensor_chunks_read"], chunks_read)
            self.assertGreaterEqual(generator.cache.stats()["hits"], 1)

    def test_offline_runtime_modules_have_no_network_imports(self):
        root = Path(__file__).parent
        for filename in (
            "neurocore_internal_weight_generator.py",
            "neurocore_offline_atom_tensor_runtime.py",
        ):
            tree = ast.parse((root / filename).read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    names = [alias.name.split(".")[0] for alias in node.names]
                elif isinstance(node, ast.ImportFrom):
                    names = [(node.module or "").split(".")[0]]
                else:
                    continue
                self.assertFalse(
                    set(names) & {"requests", "urllib", "http", "socket", "huggingface_hub"},
                    f"{filename}: network import found: {names}",
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)
