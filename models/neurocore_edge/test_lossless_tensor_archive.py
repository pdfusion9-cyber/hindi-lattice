import json, tempfile, unittest
from pathlib import Path
from lossless_tensor_archive import compress_shard, restore_shard, pack_safetensors, read_safetensors

class LosslessArchiveTests(unittest.TestCase):
    def make_shard(self,path):
        tensors={
          "a":{"dtype":"U8","shape":[8],"data_offsets":[0,8]},
          "b":{"dtype":"F16","shape":[2],"data_offsets":[8,12]},
          "__metadata__":{"format":"pt"}
        }
        raw=bytes(range(8))+bytes.fromhex("003c00c0")
        header=json.dumps(tensors,separators=(",",":")).encode()
        header+=b" "*((-len(header))%8)
        path.write_bytes(len(header).to_bytes(8,"little")+header+raw)
    def test_each_tensor_restores_byte_exact(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); src=root/"sample.safetensors"; self.make_shard(src)
            compress_shard(src,root/"archive")
            report=restore_shard(root/"archive",root/"restored.safetensors")
            self.assertTrue(report["byte_identical_shard"])
            self.assertEqual(src.read_bytes(),(root/"restored.safetensors").read_bytes())
    def test_manifest_tamper_is_detected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); src=root/"sample.safetensors"; self.make_shard(src)
            compress_shard(src,root/"archive")
            row=json.loads((root/"archive"/"manifest.json").read_text())["tensors"][0]
            (root/"archive"/row["archive_file"]).write_bytes(b"broken")
            with self.assertRaises(Exception): restore_shard(root/"archive",root/"restored.safetensors")
if __name__=="__main__": unittest.main()
