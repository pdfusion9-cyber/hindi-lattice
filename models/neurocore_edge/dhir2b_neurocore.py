"""NeuroCore native runtime: direct Dhīr-compatible pretrained transformer, no Experts.

The imported pretrained transformer is the inference model itself. This wrapper
adds provenance, tokenizer validation and checkpoint management only; it adds
no residual adapters, experts, routers or trainable model layers.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
from pathlib import Path
from typing import Any

import torch
from torch import nn

ARCHITECTURE_VERSION = "0.5.0-dhir-native-noexperts"
DEFAULT_MODEL_ID = "zenteiq-ai/Dhir-2B"
COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
REVIEWED_UPSTREAM_SHA256 = {
    "configuration_dhir.py": "9ddceca88e4d7780ccab5d194d93bb1bf557238e4f71b5b7abe4d2b540ba5cee",
    "modeling_dhir.py": "9836ca6d3996428bbcd7dc768e885268707dbb7d3dc04ca21df494db893bfc45",
}


def verify_upstream_code(model_id: str, revision: str, destination: str | Path | None = None) -> dict[str, str]:
    """Download and hash-check the exact upstream Python sources before model load."""
    from huggingface_hub import hf_hub_download

    observed: dict[str, str] = {}
    for filename, expected in REVIEWED_UPSTREAM_SHA256.items():
        source = Path(hf_hub_download(model_id, filename=filename, revision=revision))
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        if digest != expected:
            raise RuntimeError(f"upstream Dhīr source hash is not the reviewed version: {filename}")
        observed[filename] = digest
        if destination is not None:
            target = Path(destination)
            target.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target / filename)
    return observed


def cfg_value(config: Any, key: str, default=None):
    return config.get(key, default) if isinstance(config, dict) else getattr(config, key, default)


def config_facts(config: Any) -> dict[str, Any]:
    keys = (
        "model_type", "architectures", "vocab_size", "hidden_size",
        "intermediate_size", "num_hidden_layers", "num_attention_heads",
        "num_key_value_heads", "head_dim", "max_position_embeddings",
        "rope_theta", "rms_norm_eps", "hidden_act", "tie_word_embeddings",
    )
    return {key: cfg_value(config, key) for key in keys if cfg_value(config, key) is not None}


def validate_dhir_config(config: Any, tokenizer: Any) -> dict[str, Any]:
    facts = config_facts(config)
    required = (
        "vocab_size", "hidden_size", "intermediate_size", "num_hidden_layers",
        "num_attention_heads", "num_key_value_heads", "max_position_embeddings",
    )
    missing = [key for key in required if key not in facts]
    if missing:
        raise ValueError(f"Dhīr config missing fields: {missing}")
    expected = {
        "hidden_size": 2048, "num_hidden_layers": 28,
        "num_attention_heads": 16, "num_key_value_heads": 8,
    }
    for key, value in expected.items():
        if int(facts[key]) != value:
            raise ValueError(f"incompatible Dhīr config: {key}={facts[key]}, expected {value}")
    if int(facts["max_position_embeddings"]) < 16384:
        raise ValueError("checkpoint context is shorter than 16384")
    if "rope_theta" in facts and abs(float(facts["rope_theta"]) - 1_000_000.0) > 1e-3:
        raise ValueError("checkpoint RoPE theta mismatch")
    if facts.get("tie_word_embeddings") is not True:
        raise ValueError("checkpoint must use tied embeddings")
    if facts.get("hidden_act") not in (None, "silu"):
        raise ValueError("checkpoint activation is not SiLU/SwiGLU-compatible")
    size = len(tokenizer)
    if size != int(facts["vocab_size"]):
        raise ValueError(f"tokenizer/config vocabulary mismatch: {size} vs {facts['vocab_size']}")
    vocab = tokenizer.get_vocab()
    token_ids = [int(token_id) for token_id in vocab.values()]
    if not token_ids or len(token_ids) != size or set(token_ids) != set(range(size)):
        raise ValueError("tokenizer IDs must cover the full contiguous model vocabulary")
    facts["tokenizer_length"] = size
    return facts


def find_decoder_layers(backbone: nn.Module):
    for path in ("model.layers", "transformer.h", "gpt_neox.layers", "decoder.layers", "layers"):
        obj = backbone
        try:
            for part in path.split("."):
                obj = getattr(obj, part)
        except AttributeError:
            continue
        if isinstance(obj, (nn.ModuleList, list, tuple)) and len(obj) and all(
            isinstance(item, nn.Module) for item in obj
        ):
            return obj
    raise ValueError("decoder block list not found in supported Transformers layouts")


class Dhir2BNeuroCore(nn.Module):
    """A direct pretrained NeuroCore runtime with no Expert or router subsystem."""

    def __init__(self, backbone: nn.Module, model_id: str, revision: str,
                 source_facts: dict[str, Any] | None = None):
        super().__init__()
        if not COMMIT_RE.fullmatch(revision):
            raise ValueError("revision must be an immutable 40-character commit SHA")
        self.backbone = backbone
        self.base_model_id = model_id
        self.base_revision = revision
        self.facts = source_facts or config_facts(backbone.config)
        self.hidden_size = int(self.facts["hidden_size"])
        self.vocab_size = int(self.facts["vocab_size"])
        layers = find_decoder_layers(backbone)
        if len(layers) != int(self.facts["num_hidden_layers"]):
            raise ValueError("decoder-layer count differs from the reviewed config")
        self.num_decoder_layers = len(layers)
        # Optional external memory coordinator; not a trainable module and not part
        # of the pretrained checkpoint state_dict.
        self._memory_system = None
        from primitive_arithmetic import get_default_primitive_arithmetic_table
        self._primitive_arithmetic_table = get_default_primitive_arithmetic_table()
        # This is a ready-to-infer imported model; no adapter/Expert training is required.
        for parameter in self.backbone.parameters():
            parameter.requires_grad_(False)
        self.backbone.eval()

    def forward(self, *args, **kwargs):
        return self.backbone(*args, **kwargs)

    def generate(self, *args, **kwargs):
        return self.backbone.generate(*args, **kwargs)

    # Compatibility aliases used by the BF16-vs-packed validation harness.
    def forward_base(self, *args, **kwargs):
        return self.backbone(*args, **kwargs)

    def generate_base(self, *args, **kwargs):
        return self.backbone.generate(*args, **kwargs)

    def generate_adaptive(self, tokenizer, prompt: str, **kwargs):
        """Run this NeuroCore checkpoint with its adaptive token-budget controller.

        This runtime entry point works for both BF16 and packed-W158 backbones.
        It changes generation limits only and never modifies checkpoint weights.
        """
        from adaptive_generation import generate_adaptive
        return generate_adaptive(self, tokenizer, prompt, **kwargs)

    def attach_memory_system(self, memory_system):
        """Attach a tenant-bound NeuroCoreMemorySystem for optional retrieval.

        The memory coordinator remains external to the pretrained model and
        never adds trainable parameters or changes the checkpoint state_dict.
        """
        required = ("recall", "observe")
        if any(not callable(getattr(memory_system, name, None)) for name in required):
            raise TypeError("memory_system must expose callable recall() and observe()")
        tenant_id = getattr(memory_system, "tenant_id", None)
        if not isinstance(tenant_id, str) or not tenant_id.strip():
            raise ValueError("memory_system must be bound to one non-empty tenant_id")
        self._memory_system = memory_system
        return {
            "status": "MEMORY_SYSTEM_ATTACHED",
            "tenant_id": tenant_id,
            "checkpoint_weights_modified": False,
            "trainable_parameters_added": 0,
        }

    def attach_primitive_arithmetic_table(self, table):
        """Attach exact deterministic arithmetic lookup; never a semantic token bank."""
        required = ("calculate", "digit_pair", "stats")
        if any(not callable(getattr(table, name, None)) for name in required):
            raise TypeError("primitive arithmetic table missing required exact lookup methods")
        self._primitive_arithmetic_table = table
        return {
            "status": "EXACT_PRIMITIVE_ARITHMETIC_ATTACHED",
            "digit_pair_cells": 100,
            "weights_modified": False,
            "training_performed": False,
        }

    def detach_primitive_arithmetic_table(self):
        was_attached = getattr(self, "_primitive_arithmetic_table", None) is not None
        self._primitive_arithmetic_table = None
        return {"status": "DETACHED" if was_attached else "NOT_CONFIGURED",
                "weights_modified": False, "training_performed": False}

    def detach_memory_system(self):
        """Detach external memory without touching model weights."""
        was_attached = self._memory_system is not None
        self._memory_system = None
        return {
            "status": "MEMORY_SYSTEM_DETACHED" if was_attached else "NO_MEMORY_SYSTEM_ATTACHED",
            "checkpoint_weights_modified": False,
        }

    def generate_response(self, tokenizer, prompt: str, **kwargs):
        """Generate through native Dhīr inference, optionally using NeuroCore memory.

        Without an attached or explicitly supplied memory_system this preserves
        the existing adaptive native inference path. When memory is supplied,
        prompt-aware retrieval augments context while the direct base backbone
        remains the only generation path.
        """
        memory_system = kwargs.pop("memory_system", self._memory_system)
        legacy_vocabulary_bank = kwargs.pop("vocabulary_bank", None)
        if legacy_vocabulary_bank is not None:
            raise ValueError("approximate vocabulary-neighbour bank is retired; NeuroCore uses exact primitive tables")
        primitive_arithmetic_table = kwargs.pop("primitive_arithmetic_table", self._primitive_arithmetic_table)
        if kwargs.get("activation_controller") is not None:
            raise ValueError(
                "native Dhīr NeuroCore forbids LoRA/adapter activation; use the direct base backbone"
            )
        knowledge_awareness = kwargs.get("knowledge_awareness")
        learning_loop = kwargs.get("learning_loop")
        if memory_system is None and knowledge_awareness is None and learning_loop is None and primitive_arithmetic_table is None:
            from adaptive_generation import generate_adaptive
            return generate_adaptive(self, tokenizer, prompt, **kwargs)
        from prompt_aware_inference import generate_prompt_aware
        return generate_prompt_aware(
            self, tokenizer, prompt,
            memory_system=memory_system,
            primitive_arithmetic_table=primitive_arithmetic_table,
            **kwargs,
        )

    def train(self, mode: bool = True):
        if mode:
            raise RuntimeError(
                "No-Experts NeuroCore is an imported inference model; no Expert training path exists"
            )
        super().train(False)
        self.backbone.eval()
        return self

    @classmethod
    def import_pretrained(cls, model_id: str = DEFAULT_MODEL_ID, revision: str | None = None,
                          dtype: torch.dtype = torch.bfloat16):
        if not revision or not COMMIT_RE.fullmatch(revision):
            raise ValueError("pin model revision to a 40-character commit SHA")
        try:
            from neurocore_tokenizer import NeuroCoreTokenizer
            from dhir_vendor.configuration_dhir import DhirConfig
            from dhir_vendor.modeling_dhir import DhirForCausalLM
        except ImportError as exc:
            raise RuntimeError(
                "install requirements-dhir2b.txt and ensure models/neurocore_edge is on PYTHONPATH"
            ) from exc

        code_hashes = verify_upstream_code(model_id, revision)
        config = DhirConfig.from_pretrained(model_id, revision=revision, trust_remote_code=False)
        raw_tokenizer = __import__("transformers").PreTrainedTokenizerFast.from_pretrained(
            model_id, revision=revision, trust_remote_code=False
        )
        facts = validate_dhir_config(config, raw_tokenizer)
        tokenizer = NeuroCoreTokenizer.from_tokenizer(
            raw_tokenizer,
            base_model_id=model_id,
            base_revision=revision,
            expected_vocab_size=int(facts["vocab_size"]),
        )
        loaded = DhirForCausalLM.from_pretrained(
            model_id, revision=revision, config=config,
            torch_dtype=dtype, low_cpu_mem_usage=True, output_loading_info=True,
        )
        backbone, loading_info = loaded
        problems = {
            key: loading_info.get(key, [])
            for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
            if loading_info.get(key)
        }
        if problems:
            raise RuntimeError("Dhīr checkpoint tensor loading audit failed: " + json.dumps(problems))
        model = cls(backbone, model_id, revision, source_facts=facts)
        return model, tokenizer, {**loading_info, "reviewed_source_sha256": code_hashes}

    def save_checkpoint(self, directory: str | Path, tokenizer):
        root = Path(directory)
        root.mkdir(parents=True, exist_ok=True)
        backbone_dir = root / "backbone"
        self.backbone.save_pretrained(
            str(backbone_dir), safe_serialization=True, max_shard_size="2GB"
        )
        upstream_hashes = verify_upstream_code(
            self.base_model_id, self.base_revision, backbone_dir
        )
        from neurocore_tokenizer import NeuroCoreTokenizer
        if not isinstance(tokenizer, NeuroCoreTokenizer):
            tokenizer = NeuroCoreTokenizer.from_tokenizer(
                tokenizer, base_model_id=self.base_model_id,
                base_revision=self.base_revision, expected_vocab_size=self.vocab_size,
            )
        tokenizer.save_pretrained(str(root / "tokenizer"))
        manifest = {
            "schema_version": 2,
            "architecture_version": ARCHITECTURE_VERSION,
            "runtime": "direct_pretrained_transformer",
            "status": "IMPORTED_READY_FOR_INFERENCE_NO_TRAINING",
            "base_model_id": self.base_model_id,
            "base_revision": self.base_revision,
            "config": self.facts,
            "vocab_size": self.vocab_size,
            "num_decoder_layers": self.num_decoder_layers,
            "backbone_dtype": str(next(self.backbone.parameters()).dtype),
            "upstream_code_sha256": upstream_hashes,
            "experts": False,
            "router": False,
            "additional_training_required_for_inference": False,
        }
        (root / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        return manifest
