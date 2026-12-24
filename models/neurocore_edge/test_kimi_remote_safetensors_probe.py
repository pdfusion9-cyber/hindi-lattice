import json, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
from kimi_remote_safetensors_probe import probe_safetensors_header

class Response:
    def __init__(self,data,content_range=None,status=206):
        self.data=data
        self.status=status
        self.headers={"Content-Range": content_range} if content_range else {}
    def __enter__(self): return self
    def __exit__(self,*args): pass
    def getcode(self): return self.status
    def read(self,n=-1): return self.data[:n]

class RemoteProbeTests(unittest.TestCase):
    def test_header_only_range_probe(self):
        header=json.dumps({"x.weight":{"dtype":"U8","shape":[2,16],"data_offsets":[0,32]}}).encode()
        header+=b" " *((8-len(header)%8)%8)
        payload=len(header).to_bytes(8,"little")+header
        calls=[]
        def fake(req,timeout=60):
            calls.append(req.headers["Range"])
            a,b=map(int,req.headers["Range"].removeprefix("bytes=").split("-"))
            return Response(payload[a:b+1],f"bytes {a}-{b}/{len(payload)}")
        with patch("urllib.request.urlopen",side_effect=fake):
            report=probe_safetensors_header("https://example.test/model.safetensors")
        self.assertEqual(report["tensor_count"],1)
        self.assertEqual(calls,["bytes=0-7",f"bytes=8-{7+len(header)}"])
        self.assertFalse(report["payload_downloaded"])

    def test_rejects_huge_header(self):
        with patch("kimi_remote_safetensors_probe.fetch_range",return_value=(64*1024*1024+1).to_bytes(8,"little")):
            with self.assertRaisesRegex(ValueError,"header length"):
                probe_safetensors_header("https://example.test/a.safetensors")

if __name__=="__main__": unittest.main()
