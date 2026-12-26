from __future__ import annotations

import hashlib
import json
import unittest

from neurocore_kimi_ondemand_loader import KimiOnDemandTensorLoader
from neurocore_kimi_runtime_bridge import (
    KimiRuntimeBridgeError,
    NeuroCoreKimiWeightProvider,
    RouterDecision,
)


class FakeResponse:
    def __init__(self, source, start, end):
        self.status_code = 206
        self.headers = {"Content-Range": f"bytes {start}-{end}/{len(source)}"}
        self.data = source[start:end + 1]
        self.closed = False

    def iter_content(self, chunk_size):
        for start in range(0, len(self.data), 11):
            yield self.data[start:start + 11]

    def close(self):
        self.closed = True


class FakeSession:
    def __init__(self, source):
        self.source = source
        self.calls = []

    def get(self, url, *, headers, timeout, stream):
        start, end = map(int, headers["Range"].removeprefix("bytes=").split("-"))
        self.calls.append((start, end))
        return FakeResponse(self.source, start, end)


def fixture():
    names = [
        ("model.embed_tokens.weight", None, None, "embedding"),
        ("model.layers.0.self_attn.A_log", 0, None, "attention"),
        ("model.layers.0.experts.7.gate_proj.weight_packed", 0, 7, "routed_expert"),
        ("model.layers.0.experts.8.gate_proj.weight_packed", 0, 8, "routed_expert"),
    ]
    payloads = [b"\x01\x02", b"\x03\x04", b"\x05\x06", b"\x07\x08"]
    header_obj = {}
    offsets = {}
    cursor = 0
    for (name, _layer, _expert, _role), payload in zip(names, payloads):
        header_obj[name] = {"dtype": "U8", "shape": [2], "data_offsets": [cursor, cursor + len(payload)]}
        offsets[name] = (cursor, cursor + len(payload), payload)
        cursor += len(payload)
    raw = json.dumps(header_obj, separators=(",", ":")).encode()
    raw += b" " * ((8 - len(raw) % 8) % 8)
    prefix = len(raw).to_bytes(8, "little")
    shard_bytes = prefix + raw + b"".join(payloads)
    data_start = len(prefix) + len(raw)
    shard_name = "model-00001-of-000096.safetensors"
    tensors = {}
    for name, layer, expert, role in names:
        start, end, _payload = offsets[name]
        tensors[name] = {
            "name": name, "shard": shard_name, "data_offsets": [start, end],
            "payload_start": data_start + start, "payload_end": data_start + end,
            "payload_bytes": end - start, "dtype": "U8", "shape": [2],
            "role": role,
            "storage_kind": "mxfp4_packed" if "weight_packed" in name else "native",
            "layer": layer, "expert": expert, "shared_expert": None,
        }
    catalog = {
        "schema": "neurocore.kimi.global_atom_fabric.tensor_map.v1",
        "model_id": "moonshotai/Kimi-K3.1-Pro",
        "revision": "c51ef0766d2cef8b78c972f97710245f9866c939",
        "index_sha256": "6500b553254ae3955e19bbf93d8cf3eee17101df4430493b33ce44d8ea1e2925",
        "config_sha256": "a" * 64, "headers_validated": True,
        "tensor_count": len(tensors), "shard_count": 1,
        "architecture": {
            "num_hidden_layers": 93, "num_experts": 896, "num_experts_per_tok": 16,
        },
        "shards": {shard_name: {
            "data_start": data_start, "shard_size": len(shard_bytes),
            "tensor_count": len(tensors), "payload_bytes": len(b"".join(payloads)),
            "header_sha256": hashlib.sha256(prefix + raw).hexdigest(),
        }},
        "tensors": tensors,
    }
    return catalog, shard_bytes, payloads


class NeuroCoreKimiBridgeTests(unittest.TestCase):
    def provider(self):
        catalog, shard_bytes, payloads = fixture()
        session = FakeSession(shard_bytes)
        loader = KimiOnDemandTensorLoader(
            catalog, session=session,
            url_resolver=lambda model, shard, revision: "https://fixture.invalid/" + shard,
            cache_bytes=1024,
        )
        return NeuroCoreKimiWeightProvider(loader), session, payloads

    def test_global_weights_are_map_selected_and_loaded_lazily(self):
        provider, session, payloads = self.provider()
        self.assertEqual(provider.global_tensor_names(), ["model.embed_tokens.weight"])
        item = next(provider.iter_global_payloads())
        self.assertEqual(item.payload, payloads[0])
        self.assertEqual(item.role, "embedding")
        self.assertEqual(item.payload_sha256, hashlib.sha256(payloads[0]).hexdigest())

    def test_layer_loads_attention_and_only_actual_router_selected_expert(self):
        provider, _, payloads = self.provider()
        decision = RouterDecision.from_model_router(
            layer_index=0, expert_ids=[7, *range(9, 24)], router_output_sha256="a" * 64
        )
        loaded = list(provider.iter_layer_payloads(decision))
        names = [item.tensor_name for item in loaded]
        self.assertIn("model.layers.0.self_attn.A_log", names)
        self.assertIn("model.layers.0.experts.7.gate_proj.weight_packed", names)
        self.assertNotIn("model.layers.0.experts.8.gate_proj.weight_packed", names)
        self.assertEqual(next(x.payload for x in loaded if x.expert_index == 7), payloads[2])

    def test_rejects_unvalidated_or_prompt_derived_router_input(self):
        provider, _, _ = self.provider()
        with self.assertRaises(KimiRuntimeBridgeError):
            provider.layer_tensor_names({"layer_index": 0, "expert_ids": list(range(16))})
        with self.assertRaises(KimiRuntimeBridgeError):
            RouterDecision.from_model_router(
                layer_index=0, expert_ids=[7], router_output_sha256="a" * 64
            )

    def test_rejects_incompatible_architecture(self):
        catalog, shard_bytes, _ = fixture()
        catalog["architecture"]["num_experts"] = 64
        loader = KimiOnDemandTensorLoader(
            catalog, session=FakeSession(shard_bytes),
            url_resolver=lambda model, shard, revision: "https://fixture.invalid/x",
        )
        with self.assertRaisesRegex(KimiRuntimeBridgeError, "incompatible"):
            NeuroCoreKimiWeightProvider(loader)

    def test_attach_requires_explicit_runtime_hook(self):
        provider, _, _ = self.provider()
        class Runtime:
            def __init__(self):
                self.provider = None
            def register_external_weight_provider(self, value):
                self.provider = value
        runtime = Runtime()
        provider.attach(runtime)
        self.assertIs(runtime.provider, provider)
        with self.assertRaises(KimiRuntimeBridgeError):
            provider.attach(object())

    def test_provenance_makes_unimplemented_stages_explicit(self):
        provider, _, _ = self.provider()
        report = provider.provenance()
        self.assertEqual(report["payload_mode"], "on_demand_exact_http_byte_ranges")
        self.assertFalse(report["mxfp4_dequantization_performed"])
        self.assertFalse(report["complete_forward_runtime_provided"])


if __name__ == "__main__":
    unittest.main()
