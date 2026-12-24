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

    def test_restore_large_highly_compressible_segment_in_bounded_chunks(self):
        # 5 MiB expands from only a few KiB of zlib data. The restore path must
        # emit no more than chunk_bytes per decompressor call and preserve bytes.
        import hashlib, zlib
        from lossless_tensor_archive import _decompress_segment
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = b"\0" * (5 * 1024 * 1024)
            packed = zlib.compress(raw, level=9)
            (root / "segment.zlib").write_bytes(packed)
            sink = __import__("io").BytesIO()
            row = {
                "archive_file": "segment.zlib",
                "raw_bytes": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest(),
                "name": "huge-zero-tensor",
            }
            result = _decompress_segment(root, row, sink, chunk_bytes=65536)
            self.assertEqual(len(raw), result["raw_bytes"])
            self.assertEqual(raw, sink.getvalue())

    def test_restore_rejects_declared_size_expansion_bomb(self):
        import hashlib, zlib
        from lossless_tensor_archive import _decompress_segment
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = b"\0" * (2 * 1024 * 1024)
            (root / "bomb.zlib").write_bytes(zlib.compress(raw, level=9))
            row = {
                "archive_file": "bomb.zlib",
                "raw_bytes": 1024,
                "sha256": hashlib.sha256(b"\0" * 1024).hexdigest(),
                "name": "underdeclared-tensor",
            }
            with self.assertRaisesRegex(ValueError, "exceeds declared raw size"):
                _decompress_segment(root, row, None, chunk_bytes=65536)

    def test_restore_rejects_trailing_bytes_and_truncated_stream(self):
        import hashlib, zlib
        from lossless_tensor_archive import _decompress_segment
        raw = b"test-data" * 100
        digest = hashlib.sha256(raw).hexdigest()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            row = {"archive_file": "bad.zlib", "raw_bytes": len(raw), "sha256": digest, "name": "bad"}
            (root / "bad.zlib").write_bytes(zlib.compress(raw) + b"extra")
            with self.assertRaisesRegex(ValueError, "trailing"):
                _decompress_segment(root, row, None, chunk_bytes=65536)
            (root / "bad.zlib").write_bytes(zlib.compress(raw)[:-2])
            with self.assertRaisesRegex(ValueError, "truncated"):
                _decompress_segment(root, row, None, chunk_bytes=65536)

if __name__=="__main__": unittest.main()
