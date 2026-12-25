import unittest
from canonical_basis_factorization import *

class Tests(unittest.TestCase):
    def sample(self):
        atoms=[(1.,0.,0.,0.),(0.,1.,0.,0.),(0.,0.,1.,0.),(0.,0.,0.,1.)]
        data={'layer.0':([1.,0.,2.,0.,0.,3.,0.,0.],(2,4)),
              'layer.1':([1.,0.,2.,0.,5.,0.,0.,0.],(2,4)),
              'expert.0':([6.,0.,0.,0.],(1,4))}
        return atoms,data

    def test_global_dictionary_archive_roundtrip(self):
        atoms,data=self.sample(); model=encode_model(data,atoms,terms=2,residual_keep=4)
        loaded=ModelAtomPack.from_bytes(model.to_bytes())
        self.assertEqual(loaded.atoms,model.atoms)
        for name in data: self.assertEqual(loaded.decode(name),model.decode(name))

    def test_cross_layer_shared_atom_ids(self):
        atoms,data=self.sample(); model=encode_model(data,atoms,terms=1,residual_keep=0)
        self.assertEqual(model.tensors['layer.0'].atom_ids[0],model.tensors['layer.1'].atom_ids[0])
        loaded=ModelAtomPack.from_bytes(model.to_bytes())
        self.assertEqual(loaded.tensors['layer.0'].atom_ids[0],loaded.tensors['layer.1'].atom_ids[0])
        self.assertEqual(len(loaded.atoms),4)

    def test_sparse_residual_can_be_disabled(self):
        atoms,data=self.sample(); model=encode_model(data,atoms,terms=1,residual_keep=0)
        self.assertEqual(sum(sum(t.residual_counts) for t in model.tensors.values()),0)

    def test_sparse_residual_topk_limit(self):
        atoms,data=self.sample(); model=encode_model(data,atoms,terms=1,residual_keep=2)
        for tensor in model.tensors.values():
            self.assertTrue(all(c<=2 for c in tensor.residual_counts))

    def test_shape_guard(self):
        atoms,data=self.sample(); model=encode_model(data,atoms,residual_keep=0)
        with self.assertRaises(AtomFactorizationError): model.validate_shapes({'layer.0':(8,1)})

    def test_duplicate_atom_canonicalization(self):
        bank,ids=canonicalize_atoms([(1.,0.),(1.,0.),(0.,1.)])
        self.assertEqual(len(bank),2); self.assertEqual(ids[0],ids[1])

    def test_joint_fit_across_model_tensors(self):
        data={'layer.0':([1.,0.,0.,1.],(2,2)),'layer.1':([0.,1.,1.,0.],(2,2))}
        bank=fit_model_atoms(data,atom_dim=2,atom_count=2,max_samples=8,iterations=4)
        self.assertEqual(len(bank),2); self.assertEqual(encode_model(data,bank,terms=1,residual_keep=0).atoms,bank)

    def test_archive_corruption_rejected(self):
        atoms,data=self.sample(); raw=bytearray(encode_model(data,atoms,residual_keep=0).to_bytes()); raw[-1]^=1
        with self.assertRaises(Exception): ModelAtomPack.from_bytes(bytes(raw))

    def test_compression_metrics_reported(self):
        atoms,data=self.sample(); model=encode_model(data,atoms,terms=1,residual_keep=1)
        metrics=model.metrics({name:values for name,(values,shape) in data.items()})
        self.assertGreater(metrics['archive_bytes'],0); self.assertGreater(metrics['bits_per_weight'],0)

if __name__=='__main__': unittest.main()
