#!/usr/bin/env python3
"""Internal on-demand generator tests: no remote fetch and bounded cache."""
from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from canonical_basis_factorization import encode_model
from canonical_atom_lazy_runtime import LazyModelAtomArchive, write_lazy_archive
from neurocore_internal_weight_generator import (
    InternalWeightGenerator,
    InternalWeightGeneratorError,
    build_manifest,
)


class InternalWeightGeneratorTests(unittest.TestCase):
    def build(self, directory):
        atoms=[(1.,0.,0.,0.),(0.,1.,0.,0.),(0.,0.,1.,0.),(0.,0.,0.,1.)]
        tensors={
          "embed":([1.,0.,2.,0.,0.,3.,0.,0.],(2,4)),
          "layer.0.expert.7.w1":([0.,4.,0.,0.,5.,0.,0.,0.],(2,4)),
          "layer.0.router":([6.,0.,0.,0.],(1,4)),
        }
        model=encode_model(tensors,atoms,terms=1,residual_keep=4)
        archive_path=Path(directory)/"internal.ncaf3"
        write_lazy_archive(model,archive_path)
        reader=LazyModelAtomArchive.open(archive_path)
        hashes={}
        for name,(values,shape) in tensors.items():
            import array,sys
            arr=array.array("f",reader.decode(name))
            if sys.byteorder!="little": arr.byteswap()
            hashes[name]=hashlib.sha256(arr.tobytes()).hexdigest()
        manifest=build_manifest(archive_path,reader,hashes,source_model="Kimi sample",source_revision="pinned-test",source_checkpoint_sha256=None,fidelity="approximate",exact=False)
        manifest_path=Path(directory)/"manifest.json"
        manifest_path.write_text(json.dumps(manifest))
        return archive_path,manifest_path,tensors

    def test_generate_tensor_without_remote_fetch(self):
        with tempfile.TemporaryDirectory() as d:
            a,m,tensors=self.build(d)
            g=InternalWeightGenerator(a,m,cache_bytes=128)
            data=g.generate_tensor_f32("embed")
            self.assertEqual(len(data),len(tensors["embed"][0])*4)
            self.assertEqual(g.stats()["network_fetch_during_generation"],False)

    def test_router_selected_only(self):
        with tempfile.TemporaryDirectory() as d:
            a,m,tensors=self.build(d)
            g=InternalWeightGenerator(a,m,cache_bytes=128)
            plan={"routing_source":"actual_model_router_outputs","global_tensor_keys":["embed"],"layers":{"0":["layer.0.expert.7.w1"]}}
            result=g.generate_router_plan(plan)
            self.assertEqual(set(result),{"embed","layer.0.expert.7.w1"})

    def test_fake_router_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            a,m,_=self.build(d)
            g=InternalWeightGenerator(a,m)
            with self.assertRaises(InternalWeightGeneratorError):
                g.generate_router_plan({"routing_source":"prompt_guess","layers":{}})

    def test_archive_digest_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            a,m,_=self.build(d)
            with a.open("ab") as f: f.write(b"x")
            with self.assertRaises(InternalWeightGeneratorError):
                InternalWeightGenerator(a,m)

    def test_cache_release_and_regenerate(self):
        with tempfile.TemporaryDirectory() as d:
            a,m,_=self.build(d)
            g=InternalWeightGenerator(a,m,cache_bytes=128)
            first=g.generate_tensor_f32("embed")
            g.release_tensor("embed")
            second=g.generate_tensor_f32("embed")
            self.assertEqual(first,second)
            g.release_all()
            self.assertEqual(g.stats()["cache"]["current_bytes"],0)


if __name__=="__main__":
    unittest.main()
