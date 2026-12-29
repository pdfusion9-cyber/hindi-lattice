import unittest
import numpy as np
import neurocore_kimi_family_sample_aggregate as aggregate
import neurocore_kimi_family_sample_worker as worker

class FamilySamplingTests(unittest.TestCase):
    def test_native_bf16_decode(self):
        raw=np.asarray([0x3f80,0xc000,0],dtype="<u2").tobytes()
        values=np.frombuffer(worker.decode_native(raw,"BF16"),dtype="<f4")
        np.testing.assert_array_equal(values,np.asarray([1.0,-2.0,0.0],dtype=np.float32))
    def test_native_f32_decode(self):
        raw=np.asarray([1.25,-0.5],dtype="<f4").tobytes()
        np.testing.assert_array_equal(np.frombuffer(worker.decode_native(raw,"F32"),dtype="<f4"),[1.25,-0.5])
    def test_mxfp4_zero_rows(self):
        raw=worker.decode_mxfp4_rows(bytes(32),bytes([127,127]),16,1,2)
        values=np.frombuffer(raw,dtype="<f4")
        self.assertEqual(len(values),64);self.assertTrue(np.all(values==0))
    def test_balanced_atoms_and_int4_dictionary(self):
        rng=np.random.default_rng(4);train=rng.normal(size=(512,32)).astype(np.float32)
        atoms=aggregate.fit_spherical_kmeans(train,atom_count=32,iterations=2,seed=4)
        raw,decoded=aggregate.encode_int4_dictionary(atoms)
        self.assertEqual(decoded.shape,(32,32));self.assertGreater(len(raw),0);self.assertTrue(np.isfinite(decoded).all())
    def test_codec_output_accounting(self):
        rng=np.random.default_rng(8);train=rng.normal(size=(512,32)).astype(np.float32);test=rng.normal(size=(128,32)).astype(np.float32)
        atoms=aggregate.fit_spherical_kmeans(train,atom_count=32,iterations=2,seed=8);raw,decoded=aggregate.encode_int4_dictionary(atoms)
        result=aggregate.encode_candidate(test,decoded,raw,terms=2,residual_keep=8)
        self.assertEqual(result["test_values"],4096);self.assertGreater(result["zlib_archive_bytes"],0)
        self.assertTrue(np.isfinite(result["relative_rmse"]))

if __name__=="__main__":unittest.main(verbosity=2)
