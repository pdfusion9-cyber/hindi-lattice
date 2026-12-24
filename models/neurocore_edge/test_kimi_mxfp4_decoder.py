"""Golden and file-level tests for Kimi MXFP4 packed expert decoding."""
from __future__ import annotations
import json, math, struct, tempfile, unittest
from pathlib import Path
from kimi_mxfp4_decoder import (
    decode_e2m1_nibble, decode_e8m0_scale, decode_mxfp4_group,
    decode_safetensors_module,
)

def make_safetensors(path, tensors):
    header, payload, cursor = {}, bytearray(), 0
    for name, (dtype, shape, raw) in tensors.items():
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [cursor, cursor+len(raw)]}
        payload.extend(raw); cursor += len(raw)
    encoded = json.dumps(header, separators=(",", ":")).encode()
    encoded += b" " * ((8-len(encoded)%8)%8)
    path.write_bytes(struct.pack("<Q",len(encoded))+encoded+payload)

def make_config(path):
    path.write_text(json.dumps({"model_type":"kimi_k31","text_config":{
        "model_type":"kimi_linear","quantization_config":{
        "quant_method":"compressed-tensors","format":"mxfp4-pack-quantized",
        "config_groups":{"group_0":{"format":"mxfp4-pack-quantized","weights":{
            "num_bits":4,"group_size":32,"scale_dtype":"torch.uint8"}}}
    }}}),encoding="utf-8")

class KimiMxfp4DecoderTests(unittest.TestCase):
    def test_all_e2m1_codes_match_golden_values(self):
        expected=[0,.5,1,1.5,2,3,4,6,0,-.5,-1,-1.5,-2,-3,-4,-6]
        for code,value in enumerate(expected):
            self.assertAlmostEqual(decode_e2m1_nibble(code),value)
        self.assertLess(math.copysign(1.0,decode_e2m1_nibble(8)),0.0)

    def test_e8m0_scale_bias_and_nan_reservation(self):
        self.assertEqual(decode_e8m0_scale(127),1.0)
        self.assertEqual(decode_e8m0_scale(128),2.0)
        self.assertEqual(decode_e8m0_scale(126),0.5)
        with self.assertRaisesRegex(ValueError,"reserved for NaN"):
            decode_e8m0_scale(255)

    def test_decodes_low_nibble_then_high_nibble_and_applies_scale(self):
        decoded=decode_mxfp4_group(bytes([0x10]*16),128)
        self.assertEqual(len(decoded),32)
        self.assertEqual(decoded[:4],(0.0,1.0,0.0,1.0))

    def test_decodes_real_safetensors_pair_streaming_to_f32(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); packed_path=root/"expert.safetensors"; config=root/"config.json"; out=root/"decoded.f32"
            codes=list(range(16))*2
            packed=bytes(codes[i] | (codes[i+1]<<4) for i in range(0,32,2))
            make_safetensors(packed_path,{
                "model.layers.1.mlp.experts.7.gate_proj.weight_packed":("U8",[1,16],packed),
                "model.layers.1.mlp.experts.7.gate_proj.weight_scale":("U8",[1,1],bytes([127])),
            })
            make_config(config)
            report=decode_safetensors_module(
                packed_path,packed_path,
                packed_key="model.layers.1.mlp.experts.7.gate_proj.weight_packed",
                scale_key="model.layers.1.mlp.experts.7.gate_proj.weight_scale",
                config_path=config,output_path=out,
            )
            values=struct.unpack("<32f",out.read_bytes())
            self.assertEqual(report["status"],"MXFP4_TENSOR_DECODED")
            self.assertEqual(report["decoded_shape"],[1,32])
            expected=[decode_e2m1_nibble(code) for code in codes]
            self.assertEqual(list(values),expected)
            self.assertFalse(report["safety"]["neurocore_parameters_modified"])

    def test_rejects_non_routed_or_shared_expert(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); path=root/"x.safetensors"; config=root/"config.json"
            make_safetensors(path,{"model.shared_experts.0.weight_packed":("U8",[1,16],bytes(16)),
                                   "model.shared_experts.0.weight_scale":("U8",[1,1],bytes([127]))})
            make_config(config)
            with self.assertRaisesRegex(ValueError,"routed-expert"):
                decode_safetensors_module(path,path,
                    packed_key="model.shared_experts.0.weight_packed",
                    scale_key="model.shared_experts.0.weight_scale",
                    config_path=config,output_path=root/"out.f32")

    def test_output_cap_is_checked_before_creating_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); path=root/"x.safetensors"; config=root/"config.json"; out=root/"out.f32"
            make_safetensors(path,{"model.experts.0.weight_packed":("U8",[1,16],bytes(16)),
                                   "model.experts.0.weight_scale":("U8",[1,1],bytes([127]))})
            make_config(config)
            with self.assertRaisesRegex(ValueError,"above limit"):
                decode_safetensors_module(path,path,
                    packed_key="model.experts.0.weight_packed",
                    scale_key="model.experts.0.weight_scale",
                    config_path=config,output_path=out,max_output_bytes=16)
            self.assertFalse(out.exists())

if __name__=="__main__":
    unittest.main()
