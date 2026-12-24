from __future__ import annotations
import json, tempfile, unittest
from pathlib import Path
from lossless_tensor_archive import compress_shard, restore_shard

class LosslessArchiveTests(unittest.TestCase):
    def make_shard(self, path: Path):
        # Deliberately includes a non-zero gap/padding byte between tensors;
        # exact restoration must preserve it, not merely recreate tensor values.
        payload = bytes(range(8)) + b"PAD!" + bytes.fromhex("003c00c0")
        header = {
          "u8":{"dtype":"U8","shape":[8],"data_offsets":[0,8]},
          "f16":{"dtype":"F16","shape":[2],"data_offsets":[12,16]},
          "__metadata__":{"format":"pt"}
        }
        encoded=json.dumps(header,separators=(",",":")).encode()
        encoded+=b" "*((-len(encoded))%8)
        path.write_bytes(len(encoded).to_bytes(8,"little")+encoded+payload)
    def test_each_tensor_and_gaps_restore_byte_exact(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); source=root/"test.safetensors"; self.make_shard(source)
            compress_shard(source,root/"archive",chunk_bytes=65536)
            report=restore_shard(root/"archive",root/"restored.safetensors",chunk_bytes=65536)
            self.assertTrue(report["byte_identical_shard"])
            self.assertEqual(source.read_bytes(),(root/"restored.safetensors").read_bytes())
    def test_corruption_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); source=root/"test.safetensors"; self.make_shard(source)
            compress_shard(source,root/"archive",chunk_bytes=65536)
            manifest=json.loads((root/"archive"/"manifest.json").read_text())
            packed=root/"archive"/manifest["segments"][0]["archive_file"]
            packed.write_bytes(b"broken zlib")
            with self.assertRaises(Exception):
                restore_shard(root/"archive",root/"restored.safetensors",chunk_bytes=65536)
if __name__=="__main__": unittest.main()
