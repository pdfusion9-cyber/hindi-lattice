"""Prompt-conditioned dynamic activation for optional NeuroCore LoRA weights.

The pinned Dhīr backbone remains dense and always active. This module only
selects verified, separately stored LoRA adapters; it never skips base layers
or claims nonexistent experts are active. Preview calls are cheap and suitable
for debounced prompt-typing UI events.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import re
import threading
from pathlib import Path
from typing import Any, Iterable, Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F


COMPLEXITY_RANK = {"simple": 0, "standard": 1, "deep": 2}

DOMAIN_KEYWORDS = {
    "math": (
        "गणित", "गणना", "जोड़", "घटाव", "गुणा", "भाग", "समीकरण", "बीजगणित",
        "प्रतिशत", "अवकलज", "समाकल", "संख्या", "गणितीय", "math", "calculate",
        "calculation", "equation", "algebra", "derivative", "integral", "solve",
        "percentage", "probability", "matrix",
    ),
    "science": (
        "विज्ञान", "रसायन", "भौतिक", "जीवविज्ञान", "अभिक्रिया", "परमाणु",
        "अणु", "इलेक्ट्रॉन", "प्रकाश संश्लेषण", "chemistry", "physics", "biology",
        "reaction", "molecule", "electron", "atom", "photosynthesis", "chemical",
        "thermodynamics", "kinetics",
    ),
    "logic": (
        "तर्क", "निष्कर्ष", "प्रमाण", "सिद्ध कीजिए", "तार्किक", "विरोधाभास",
        "reasoning", "logical", "logic", "prove", "proof", "deduce", "inference",
        "contradiction",
    ),
    "coding": (
        "कोड", "प्रोग्राम", "डिबग", "ऐप", "एप्लिकेशन", "कोडिंग", "python",
        "kotlin", "java", "android", "debug", "function", "program", "code",
        "api", "compiler", "exception", "stack trace",
    ),
    "writing": (
        "लिखो", "लिखिए", "आवेदन", "पत्र", "भाषण", "निबंध", "कविता",
        "draft", "write", "essay", "speech", "letter", "application", "rewrite",
    ),
    "documents": (
        "पीडीएफ", "दस्तावेज", "फाइल", "सारांश", "तालिका", "pdf", "document",
        "file", "summarize", "summary", "extract", "table",
    ),
    "translation": (
        "अनुवाद", "ترجم", "translate", "translation", "convert into hindi",
        "convert to english",
    ),
    "planning": (
        "योजना", "योजनाबद्ध", "चरणबद्ध", "कार्ययोजना", "रणनीति",
        "plan", "planning", "roadmap", "steps", "sequence", "strategy",
    ),
}

TASK_DOMAIN_PREFIXES = {
    "math": ("math", "arithmetic", "algebra"),
    "science": ("science", "chemistry", "physics", "biology"),
    "logic": ("logic", "reasoning", "proof"),
    "coding": ("coding", "programming", "debug"),
    "writing": ("writing", "doc_creation", "doc_editing"),
    "documents": ("document", "summarization", "reading_qa", "ocr"),
    "translation": ("translation", "translate"),
    "planning": ("planning", "coconut"),
}

DEEP_MARKERS = (
    "चरणबद्ध", "विस्तार से", "गहराई से", "आलोचनात्मक", "तुलना करके",
    "सिद्ध कीजिए", "व्युत्पन्न", "बहु-चरण", "step by step", "in depth",
    "critically", "derive", "prove", "compare", "multi-step", "analyze",
    "analyse", "reason carefully",
)


def _fold(text: str) -> str:
    return " ".join(str(text).casefold().split())


def _domain_scores(prompt: str, task: str) -> dict[str, int]:
    folded = _fold(prompt)
    scores: dict[str, int] = {}
    for domain, phrases in DOMAIN_KEYWORDS.items():
        hits = sum(1 for phrase in phrases if phrase in folded)
        if hits:
            scores[domain] = min(hits, 4)
    task_folded = _fold(task)
    for domain, prefixes in TASK_DOMAIN_PREFIXES.items():
        if any(task_folded.startswith(prefix) for prefix in prefixes):
            scores[domain] = scores.get(domain, 0) + 2
    return scores


def _complexity(prompt: str, scores: Mapping[str, int]) -> str:
    folded = _fold(prompt)
    words = folded.split()
    deep_marker = any(marker in folded for marker in DEEP_MARKERS)
    numerals = len(re.findall(r"\d+(?:\.\d+)?", folded))
    multi_domain = len(scores) >= 2
    if deep_marker or len(words) >= 55 or (multi_domain and len(words) >= 24):
        return "deep"
    if len(words) >= 12 or numerals >= 2 or multi_domain or scores:
        return "standard"
    return "simple"


def preview_prompt_activation(
    prompt: str,
    *,
    task: str = "general",
    language_tag: str | None = None,
    available_adapters: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build a cheap, deterministic prefix plan; safe to call while the user types."""
    if not isinstance(prompt, str):
        raise TypeError("prompt must be a string")
    if not isinstance(task, str) or not task.strip():
        raise ValueError("task must be a non-empty string")
    scores = _domain_scores(prompt, task)
    if scores:
        ordered = sorted(scores, key=lambda name: (-scores[name], name))
        strongest = scores[ordered[0]]
        domains = [name for name in ordered if scores[name] >= max(1, strongest - 1)][:3]
    else:
        domains = ["general"]
    complexity = _complexity(prompt, scores)
    catalog = available_adapters or {}
    selected: list[str] = []
    for adapter_id, metadata in sorted(catalog.items()):
        adapter_domains = set(metadata.get("domains", ["general"]))
        min_complexity = metadata.get("min_complexity", "standard")
        if min_complexity not in COMPLEXITY_RANK:
            continue
        domain_match = "general" in adapter_domains or bool(adapter_domains.intersection(domains))
        if domain_match and COMPLEXITY_RANK[complexity] >= COMPLEXITY_RANK[min_complexity]:
            selected.append(adapter_id)
    if len(selected) > 1:
        activation_level = "multi_adapter"
    elif selected:
        activation_level = "base_plus_adapter"
    else:
        activation_level = "base_only"
    if not prompt.strip():
        phase = "empty_prefix"
    elif len(prompt.strip()) < 12:
        phase = "early_prefix"
    elif prompt.rstrip().endswith(("?", "।", ".", "!", ":", ";")):
        phase = "complete_or_paused_prompt"
    else:
        phase = "typing_prefix"
    return {
        "schema_version": 1,
        "phase": phase,
        "task_hint": task,
        "language_hint": language_tag,
        "domains": domains,
        "domain_scores": scores,
        "complexity": complexity,
        "candidate_weight_groups": domains,
        "selected_adapter_ids": selected,
        "activation_level": activation_level,
        "base_dense_backbone_always_active": True,
        "preview_only": True,
        "no_weights_loaded_or_modified": True,
    }


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _find_layers(backbone: nn.Module):
    for dotted in ("model.layers", "transformer.h", "gpt_neox.layers", "decoder.layers", "layers"):
        obj: Any = backbone
        try:
            for part in dotted.split("."):
                obj = getattr(obj, part)
        except AttributeError:
            continue
        if isinstance(obj, (nn.ModuleList, list, tuple)) and len(obj):
            return obj
    raise ValueError("supported decoder layer list not found")


class DynamicWeightActivationController:
    """Loads hash-pinned LoRA files and toggles their hooks without altering base tensors."""

    def __init__(self, backbone: nn.Module, *, base_model_id: str, base_revision: str):
        self.backbone = backbone
        self.base_model_id = str(base_model_id)
        self.base_revision = str(base_revision)
        self._adapters: dict[str, dict[str, Any]] = {}
        self._targets: dict[str, nn.Linear] = {}
        self._hook_handles: dict[str, Any] = {}
        self._active: set[str] = set()
        self._lock = threading.RLock()

    def _target_modules(self, target_layers: int) -> dict[str, nn.Linear]:
        layers = _find_layers(self.backbone)
        if not 1 <= int(target_layers) <= min(4, len(layers)):
            raise ValueError("target_layers must be between 1 and min(4, decoder layer count)")
        names = {id(module): name for name, module in self.backbone.named_modules()}
        result: dict[str, nn.Linear] = {}
        for layer_index in range(len(layers) - int(target_layers), len(layers)):
            attention = getattr(layers[layer_index], "self_attn", None)
            if attention is None:
                raise ValueError(f"decoder layer {layer_index} has no self_attn module")
            for projection in ("q_proj", "v_proj"):
                wrapped = getattr(attention, projection, None)
                # CPU pilot LoRA wraps the original projection as .base. For
                # runtime hooks, target the original Linear and normalize its
                # checkpoint key back to the training-time projection path.
                module = getattr(wrapped, "base", wrapped)
                if not isinstance(module, nn.Linear):
                    raise TypeError(f"decoder layer {layer_index} {projection} has no compatible nn.Linear base")
                qualified = names.get(id(module))
                if not qualified:
                    raise ValueError("could not resolve a stable module name for LoRA target")
                if qualified.endswith(".base"):
                    qualified = qualified[:-5]
                result[qualified] = module
        return result

    def register_adapter(
        self,
        adapter_id: str,
        adapter_path: str | Path,
        expected_sha256: str,
        *,
        base_revision: str,
        target_layers: int = 2,
        alpha_multiplier: float = 2.0,
        domains: Iterable[str] = ("math", "science", "logic", "planning"),
        min_complexity: str = "standard",
        approval_scope: str = "internal_research_only",
        allow_research_activation: bool = False,
        approval_record: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not re.fullmatch(r"[a-zA-Z0-9_.-]{1,64}", adapter_id):
            raise ValueError("adapter_id contains unsupported characters")
        if adapter_id in self._adapters:
            raise ValueError(f"adapter already registered: {adapter_id}")
        if base_revision != self.base_revision:
            raise ValueError("adapter base revision does not match the loaded Dhīr checkpoint")
        if not re.fullmatch(r"[0-9a-f]{64}", expected_sha256):
            raise ValueError("expected_sha256 must be a 64-character lowercase SHA-256")
        if min_complexity not in COMPLEXITY_RANK:
            raise ValueError("min_complexity must be simple, standard or deep")
        if not 0.0 < float(alpha_multiplier) <= 16.0:
            raise ValueError("alpha_multiplier outside allowed range")
        if approval_scope == "internal_research_only":
            if not allow_research_activation:
                raise PermissionError("research-only adapters require allow_research_activation=True")
        elif approval_scope == "validated_for_inference":
            record = approval_record or {}
            required = ("approval_id", "reviewer", "reviewed_at", "validation_report_sha256")
            if any(not record.get(key) for key in required):
                raise PermissionError("validated adapter requires a complete recorded approval")
            if not re.fullmatch(r"[0-9a-f]{64}", str(record["validation_report_sha256"])):
                raise PermissionError("validation report SHA-256 is invalid")
        else:
            raise PermissionError("adapter approval_scope is not recognized")

        path = Path(adapter_path)
        if not path.is_file():
            raise FileNotFoundError(f"adapter file not found: {path}")
        observed_sha = _sha256_file(path)
        if observed_sha != expected_sha256:
            raise ValueError("adapter SHA-256 does not match the pinned manifest")

        try:
            from safetensors.torch import load_file
        except ImportError as exc:
            raise RuntimeError("safetensors is required to load a NeuroCore adapter") from exc
        state = load_file(str(path), device="cpu")
        targets = self._target_modules(target_layers)
        expected_keys = {
            f"{name}.{parameter}"
            for name in targets
            for parameter in ("lora_A", "lora_B")
        }
        if set(state) != expected_keys:
            missing = sorted(expected_keys - set(state))
            extra = sorted(set(state) - expected_keys)
            raise ValueError(f"adapter tensor names mismatch; missing={missing}, extra={extra}")

        weights: dict[str, dict[str, torch.Tensor]] = {}
        ranks = set()
        for name, module in targets.items():
            a = state[f"{name}.lora_A"].detach().contiguous()
            b = state[f"{name}.lora_B"].detach().contiguous()
            if a.ndim != 2 or b.ndim != 2:
                raise ValueError(f"LoRA tensors for {name} must be rank-2")
            if a.shape[1] != module.in_features or b.shape[0] != module.out_features:
                raise ValueError(f"LoRA tensor dimensions do not match target {name}")
            if a.shape[0] != b.shape[1] or a.shape[0] < 1:
                raise ValueError(f"LoRA rank dimensions do not match target {name}")
            if not torch.isfinite(a).all() or not torch.isfinite(b).all():
                raise ValueError(f"LoRA tensors for {name} contain non-finite values")
            ranks.add(int(a.shape[0]))
            weights[name] = {"lora_A": a.float(), "lora_B": b.float()}
        if len(ranks) != 1:
            raise ValueError("all LoRA targets must use the same rank")
        domain_list = sorted(set(domains))
        allowed_domains = set(DOMAIN_KEYWORDS) | {"general"}
        if not domain_list or not set(domain_list).issubset(allowed_domains):
            raise ValueError("adapter domains contain unsupported values")

        # Install forward hooks on the original Linear modules. The base module
        # objects and their state_dict keys remain unchanged.
        for name, module in targets.items():
            if name not in self._hook_handles:
                self._hook_handles[name] = module.register_forward_hook(self._make_hook(name))
            self._targets[name] = module
        self._adapters[adapter_id] = {
            "weights": weights,
            "domains": domain_list,
            "min_complexity": min_complexity,
            "alpha_multiplier": float(alpha_multiplier),
            "rank": next(iter(ranks)),
            "target_modules": sorted(targets),
            "sha256": observed_sha,
            "approval_scope": approval_scope,
            "approval_record": dict(approval_record or {}),
        }
        return {
            "adapter_id": adapter_id,
            "status": "REGISTERED_NOT_ACTIVE",
            "sha256": observed_sha,
            "rank": next(iter(ranks)),
            "target_modules": sorted(targets),
            "approval_scope": approval_scope,
            "base_weights_modified": False,
        }

    def catalog(self) -> dict[str, dict[str, Any]]:
        return {
            key: {
                "domains": list(value["domains"]),
                "min_complexity": value["min_complexity"],
                "approval_scope": value["approval_scope"],
                "sha256": value["sha256"],
            }
            for key, value in self._adapters.items()
        }

    def active_adapter_ids(self) -> list[str]:
        with self._lock:
            return sorted(self._active)

    def set_active_adapters(self, adapter_ids: Iterable[str]) -> list[str]:
        selected = set(adapter_ids)
        unknown = selected - set(self._adapters)
        if unknown:
            raise ValueError(f"requested adapters are not registered: {sorted(unknown)}")
        with self._lock:
            self._active = selected
            return sorted(self._active)

    def _make_hook(self, module_name: str):
        def apply_adapter(module: nn.Module, inputs: tuple[Any, ...], output: torch.Tensor):
            if not self._active:
                return output
            if not inputs or not isinstance(inputs[0], torch.Tensor):
                raise TypeError("LoRA target received an unsupported input")
            x = inputs[0]
            result = output
            for adapter_id in sorted(self._active):
                adapter = self._adapters[adapter_id]
                pair = adapter["weights"].get(module_name)
                if pair is None:
                    continue
                a = pair["lora_A"].to(device=x.device, dtype=torch.float32)
                b = pair["lora_B"].to(device=x.device, dtype=torch.float32)
                update = F.linear(F.linear(x.float(), a), b)
                result = result + (update * adapter["alpha_multiplier"]).to(output.dtype)
            return result
        return apply_adapter

    @contextmanager
    def activation_scope(self, adapter_ids: Iterable[str]):
        with self._lock:
            previous = set(self._active)
            self.set_active_adapters(adapter_ids)
            try:
                yield sorted(self._active)
            finally:
                self._active = previous
