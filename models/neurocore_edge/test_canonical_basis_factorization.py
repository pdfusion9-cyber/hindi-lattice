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
if __name__=='__main__': unittest.main()