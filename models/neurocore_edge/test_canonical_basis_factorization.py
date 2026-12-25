import unittest
from canonical_basis_factorization import *
class Tests(unittest.TestCase):
 def test_global_dictionary_roundtrip(self):
  atoms=[(1.,0.,0.,0.),(0.,1.,0.,0.),(0.,0.,1.,0.),(0.,0.,0.,1.)]
  data={'l0':([1.,0.,2.,0.,0.,3.,0.,0.],(2,4)),'l1':([0.,4.,0.,0.,5.,0.,0.,0.],(2,4)),'expert':([6.,0.,0.,0.],(1,4))}
  m=encode_model(data,atoms,terms=2); self.assertEqual(len(m.atoms),4)
  loaded=ModelAtomPack.decode_archive(m.encode_archive())
  self.assertEqual(loaded.atoms,m.atoms)
  for k in data: self.assertEqual(loaded.decode(k),m.decode(k))
 def test_shape_guard(self):
  m=encode_model({'w':([1.,0.],(1,2))},[(1.,0.)],terms=1)
  with self.assertRaises(AtomFactorizationError): m.validate_shapes({'w':(2,1)})
 def test_duplicate_atoms_canonicalized(self):
  bank,ids=canonicalize_atoms([(1.,0.),(1.,0.),(0.,1.)]); self.assertEqual(len(bank),2); self.assertEqual(ids[0],ids[1])
 def test_corruption_rejected(self):
  m=encode_model({'w':([1.,0.],(1,2))},[(1.,0.)],terms=1); b=bytearray(m.encode_archive()); b[-1]^=1
  with self.assertRaises(Exception): ModelAtomPack.decode_archive(bytes(b))
 def test_fit(self):
  bank=fit_atoms([(1.,0.),(1.1,0.),(0.,1.),(0.,1.1)],2,4); self.assertEqual(len(bank),2)

 def test_same_canonical_ids_are_shared_across_layers(self):
  atoms=[(1.,0.,0.,0.),(0.,1.,0.,0.)]
  data={'layer.0':([1.,0.,0.,0.],(1,4)),'layer.1':([1.,0.,0.,0.],(1,4)),'expert.0':([0.,1.,0.,0.],(1,4))}
  m=encode_model(data,atoms,terms=1)
  self.assertEqual(m.tensors['layer.0'].ids,m.tensors['layer.1'].ids)
  self.assertEqual(m.tensors['layer.0'].ids[0],m.tensors['layer.1'].ids[0])
  archive=m.encode_archive()
  loaded=ModelAtomPack.decode_archive(archive)
  self.assertEqual(loaded.tensors['layer.0'].ids[0],loaded.tensors['layer.1'].ids[0])
  self.assertEqual(len(loaded.atoms),2)  # one model-wide dictionary, not one per tensor
 def test_dictionary_is_fitted_jointly_from_all_tensors(self):
  tensors={'layer.0':([1.,0.,0.,1.],(2,2)),'layer.1':([0.,1.,1.,0.],(2,2))}
  bank=fit_model_atoms(tensors,atom_dim=2,atom_count=2,max_samples=8,iterations=4)
  self.assertEqual(len(bank),2)
  packed=encode_model(tensors,bank,terms=1)
  self.assertEqual(packed.atoms,bank)
if __name__=='__main__': unittest.main()