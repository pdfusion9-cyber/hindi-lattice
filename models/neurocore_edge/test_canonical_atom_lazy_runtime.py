import tempfile
import unittest
from pathlib import Path

from canonical_basis_factorization import ModelAtomPack, TensorCodes, encode_model
from canonical_atom_lazy_runtime import (
    BoundedTensorBuffer,
    LazyAtomArchiveError,
    LazyModelAtomArchive,
    write_lazy_archive,
)


class TestLazyGlobalAtomRuntime(unittest.TestCase):
    def sample(self):
        atoms = [
            (1., 0., 0., 0.), (0., 1., 0., 0.),
            (0., 0., 1., 0.), (0., 0., 0., 1.),
        ]
        tensors = {
            "layers.0.experts.7.w1": ([1., 0., 2., 0., 0., 3., 0., 0.], (2, 4)),
            "layers.0.experts.8.w1": ([0., 4., 0., 0., 5., 0., 0., 0.], (2, 4)),
            "layers.1.attn.q": ([6., 0., 0., 0.], (1, 4)),
            "embedding": ([0., 1., 0., 1.], (1, 4)),
        }
        return atoms, tensors

    def archive(self, directory):
        atoms, tensors = self.sample()
        model = encode_model(tensors, atoms, terms=1, residual_keep=4)
        path = Path(directory) / "sample.ncaf3"
        summary = write_lazy_archive(model, path)
        self.assertEqual(summary["global_unique_atoms"], 4)
        self.assertEqual(summary["tensor_count"], len(tensors))
        return model, tensors, path

    def test_roundtrip_and_single_shared_dictionary(self):
        with tempfile.TemporaryDirectory() as directory:
            model, tensors, path = self.archive(directory)
            reader = LazyModelAtomArchive.open(path)
            self.assertEqual(reader.atoms, model.atoms)
            for name, (values, _) in tensors.items():
                decoded = reader.decode(name)
                self.assertEqual(decoded, model.decode(name))
                self.assertEqual(len(decoded), len(values))
            self.assertEqual(reader.io_stats()["tensor_chunks_read"], 4)

    def test_only_selected_expert_chunks_are_read(self):
        with tempfile.TemporaryDirectory() as directory:
            _, _, path = self.archive(directory)
            reader = LazyModelAtomArchive.open(path)
            plan = {
                "routing_source": "actual_model_router_outputs",
                "global_tensor_keys": ["embedding"],
                "layers": {"0": ["layers.0.experts.7.w1"], "1": ["layers.1.attn.q"]},
            }
            loaded = reader.load_plan(plan)
            self.assertEqual(set(loaded), {
                "embedding", "layers.0.experts.7.w1", "layers.1.attn.q"
            })
            self.assertEqual(reader.io_stats()["tensor_chunks_read"], 3)
            self.assertNotIn("layers.0.experts.8.w1", loaded)

    def test_lru_reuses_reconstructed_tensor_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            model, tensors, path = self.archive(directory)
            reader = LazyModelAtomArchive.open(path)
            size = len(reader.decode_f32_bytes("embedding"))
            cache = BoundedTensorBuffer(size * 2)
            first = reader.load_tensor("embedding", cache)
            reads = reader.io_stats()["tensor_chunks_read"]
            second = reader.load_tensor("embedding", cache)
            self.assertEqual(first, second)
            self.assertEqual(reader.io_stats()["tensor_chunks_read"], reads)
            self.assertEqual(cache.stats()["hits"], 1)

    def test_buffer_capacity_and_lru_eviction(self):
        cache = BoundedTensorBuffer(5)
        cache.get("a", lambda: b"123")
        cache.get("b", lambda: b"45")
        cache.get("a", lambda: b"bad")
        cache.get("c", lambda: b"789")
        self.assertLessEqual(cache.current_bytes, 5)
        self.assertEqual(cache.stats()["hits"], 1)
        self.assertGreaterEqual(cache.stats()["evictions"], 1)

    def test_corrupt_chunk_digest_fails_on_read(self):
        with tempfile.TemporaryDirectory() as directory:
            _, _, path = self.archive(directory)
            reader = LazyModelAtomArchive.open(path)
            record = reader.records["embedding"]
            with path.open("r+b") as handle:
                handle.seek(record["chunk_offset"])
                byte = handle.read(1)
                handle.seek(record["chunk_offset"])
                handle.write(bytes([byte[0] ^ 0x20]))
            with self.assertRaises(LazyAtomArchiveError):
                reader.decode("embedding")

    def test_unknown_tensor_and_fake_routing_plan_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            _, _, path = self.archive(directory)
            reader = LazyModelAtomArchive.open(path)
            with self.assertRaises(LazyAtomArchiveError):
                reader.decode("no.such.tensor")
            with self.assertRaises(LazyAtomArchiveError):
                reader.load_plan({"routing_source": "prompt_guess", "layers": {}})


    def test_hierarchical_atom_id_archive_roundtrip(self):
        from canonical_basis_factorization import ModelAtomPack, TensorCodes
        atoms = (
            (1.0, 0.0, 0.0, 0.0),
            (0.0, 1.0, 0.0, 0.0),
            (0.0, 0.0, 1.0, 0.0),
            (0.0, 0.0, 0.0, 1.0),
        )
        ids = tuple([0, 1, 2, 3] * 64)
        codes = TensorCodes(
            shape=(256,), terms=4, atom_ids=ids,
            coefficients=tuple(1.0 for _ in ids),
            residual_scales=tuple(0.0 for _ in range(64)),
            residual_counts=tuple(0 for _ in range(64)),
            residual_positions=(), residual_values=b"",
            residual_mode="dense_int4", dense_residual_values=bytes(128),
        )
        model = ModelAtomPack(atom_dim=4, atoms=atoms, tensors={"patterned": codes})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "patterns.ncaf3"
            summary = write_lazy_archive(model, path)
            reader = LazyModelAtomArchive.open(path)
            decoded = reader.decode("patterned")
            self.assertEqual(len(decoded), 256)
            self.assertEqual(decoded, model.decode("patterned"))
            self.assertEqual(summary["format"], "NCBAF3")
            self.assertIn("reference_pattern_statistics", summary)
            self.assertEqual(summary["original_atom_references"], 256)
            self.assertLess(summary["encoded_block_references"], 256)
            self.assertGreater(summary["reference_pattern_statistics"]["marginal_total_saving_bytes"], 0)

    def test_quantized_dictionary_and_coefficients_archive_roundtrip(self):
        import numpy as np
        atoms = (
            (1.0, 0.0, 0.0, 0.0),
            (0.99, 0.0, 0.0, 0.0),
            (0.0, 1.0, 0.0, 0.0),
            (0.0, 0.0, 1.0, 0.0),
        )
        codes = TensorCodes(
            shape=(2, 4), terms=2,
            atom_ids=(0, 1, 2, 3),
            coefficients=(0.75, -0.125, 0.5, 0.25),
            residual_scales=(0.01, 0.02),
            residual_counts=(0, 0),
            residual_positions=(), residual_values=b"",
            residual_mode="dense_int4",
            dense_residual_values=bytes(4),
        )
        model = ModelAtomPack(atom_dim=4, atoms=atoms, tensors={"qtest": codes})
        for dictionary_precision in ("fp16", "int8", "int6", "int4"):
            for coefficient_precision in ("fp16", "int8", "int6", "int4"):
                with tempfile.TemporaryDirectory() as directory:
                    path = Path(directory) / "quantized.ncaf3"
                    summary = write_lazy_archive(
                        model, path, dictionary_precision=dictionary_precision,
                        coefficient_precision=coefficient_precision,
                    )
                    reader = LazyModelAtomArchive.open(path)
                    self.assertEqual(reader.header["dictionary_precision"], dictionary_precision)
                    self.assertEqual(reader.header["coefficient_precision"], coefficient_precision)
                    self.assertLessEqual(len(reader.atoms), len(atoms))
                    decoded = reader.decode("qtest")
                    self.assertEqual(len(decoded), 8)
                    self.assertEqual(summary["archive_bytes"], path.stat().st_size)
                    self.assertEqual(summary["dictionary_precision"], dictionary_precision)
                    self.assertEqual(summary["coefficient_precision"], coefficient_precision)

    def test_dense_int4_residual_roundtrip_and_size(self):
        from canonical_basis_factorization import TensorCodes
        from canonical_atom_lazy_runtime import write_lazy_archive

        atoms = ((1., 0., 0., 0.), (0., -1., 1., 0.))
        originals = [
            [1.10, -0.20, 0.30, -0.40],
            [0.50, -1.20, 1.70, -0.80],
        ]
        base = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, -1.0, 1.0, 0.0],
        ]
        residual = [
            [originals[row][i] - base[row][i] for i in range(4)]
            for row in range(2)
        ]
        scales = [max(abs(value) for value in row) / 7.0 for row in residual]
        quantized = [
            [max(-7, min(7, int(round(value / scales[row]))))
             for value in residual[row]]
            for row in range(2)
        ]
        packed = bytearray()
        for row in quantized:
            for i in range(0, 4, 2):
                lo = row[i] & 0xF
                hi = row[i + 1] & 0xF
                packed.append(lo | (hi << 4))
        codes = TensorCodes(
            shape=(2, 4), terms=1, atom_ids=(0, 1), coefficients=(1., 1.),
            residual_scales=tuple(scales),
            residual_counts=(0, 0), residual_positions=(), residual_values=b"",
            residual_mode="dense_int4", dense_residual_values=bytes(packed),
        )
        model = ModelAtomPack(atom_dim=4, atoms=atoms, tensors={"tiny": codes})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dense.ncaf3"
            write_lazy_archive(model, path)
            reader = LazyModelAtomArchive.open(path)
            decoded = reader.decode("tiny")
            squared_error = sum(
                (decoded[row * 4 + i] - originals[row][i]) ** 2
                for row in range(2) for i in range(4)
            )
            rmse = (squared_error / 8.0) ** 0.5
            self.assertLess(rmse, 0.08)
            self.assertEqual(reader.records["tiny"]["residual_mode"], "dense_int4")
            self.assertEqual(len(decoded), 8)
            in_memory = model.decode("tiny")
            self.assertEqual(len(decoded), len(in_memory))
            self.assertTrue(all(
                abs(left - right) <= 1.0e-3
                for left, right in zip(decoded, in_memory)
            ))

    def test_dense_int4_numpy_encoder_roundtrip(self):
        import numpy as np
        from benchmark_kimi_lazy_atom_archive import _encode_numpy

        atoms = np.eye(4, dtype=np.float32)
        originals = np.asarray([
            [1.10, -0.20, 0.30, -0.40],
            [0.50, -1.20, 1.70, -0.80],
        ], dtype=np.float32)
        codes = _encode_numpy(
            originals, atoms, terms=1, residual_keep=None,
            residual_mode="dense_int4",
        )
        self.assertEqual(codes.residual_mode, "dense_int4")
        self.assertEqual(len(codes.dense_residual_values), 4)
        self.assertEqual(codes.residual_positions, ())
        self.assertEqual(codes.residual_values, b"")
        model = ModelAtomPack(atom_dim=4, atoms=tuple(map(tuple, atoms.tolist())),
                              tensors={"dense-test": codes})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dense-encoder.ncaf3"
            write_lazy_archive(model, path)
            reader = LazyModelAtomArchive.open(path)
            decoded = reader.decode("dense-test")
            self.assertEqual(reader.records["dense-test"]["residual_mode"], "dense_int4")
            errors = [
                decoded[index] - float(originals.reshape(-1)[index])
                for index in range(originals.size)
            ]
            rmse = (sum(error * error for error in errors) / len(errors)) ** 0.5
            self.assertLess(rmse, 0.10)

    def test_adaptive_int4_mixed_sparse_dense_packed_roundtrip(self):
        import numpy as np
        from benchmark_kimi_lazy_atom_archive import _encode_adaptive_int4

        atoms = np.eye(4, dtype=np.float32)
        values = np.asarray([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.25, -0.30, 0.40, -0.20],
            [0.11, 0.23, -0.17, 0.31],
        ], dtype=np.float32)
        codes = _encode_adaptive_int4(values, atoms, terms=1, target_rmse=0.06)
        self.assertEqual(codes.residual_mode, "adaptive_int4")
        self.assertEqual(len(codes.residual_scales), 4)
        self.assertEqual(len(codes.residual_values), (sum(
            count for count in codes.residual_counts if count != 255
        ) + 1) // 2)
        dense_tiles = sum(count == 255 for count in codes.residual_counts)
        self.assertEqual(len(codes.dense_residual_values), dense_tiles * 2)
        self.assertIn(255, codes.residual_counts)
        self.assertTrue(any(count != 255 for count in codes.residual_counts))

        model = ModelAtomPack(
            atom_dim=4, atoms=tuple(map(tuple, atoms.tolist())),
            tensors={"adaptive-mixed": codes},
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "adaptive-mixed.ncaf3"
            write_lazy_archive(model, path)
            reader = LazyModelAtomArchive.open(path)
            decoded = np.asarray(reader.decode("adaptive-mixed"), dtype=np.float32)
            self.assertEqual(reader.records["adaptive-mixed"]["residual_mode"], "adaptive_int4")
            rmse = float(np.sqrt(np.mean((decoded - values.reshape(-1)) ** 2)))
            self.assertLess(rmse, 0.10)
            self.assertEqual(reader.decode("adaptive-mixed"), model.decode("adaptive-mixed"))

    def test_dense_int4_rejects_reserved_negative_eight(self):
        from canonical_basis_factorization import TensorCodes, AtomFactorizationError
        codes = TensorCodes(
            shape=(2,), terms=1, atom_ids=(0,), coefficients=(1.,),
            residual_scales=(1.,), residual_counts=(0,), residual_positions=(),
            residual_values=b"", residual_mode="dense_int4",
            dense_residual_values=bytes([0x08]),
        )
        with self.assertRaises(AtomFactorizationError):
            codes.decode(((1., 0.),), atom_dim=2)


if __name__ == "__main__":
    unittest.main()
