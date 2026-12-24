#!/usr/bin/env python3
"""Local-only frozen Kimi teacher adapter for full NeuroCore base distillation.

This runtime never downloads a checkpoint implicitly. It requires the caller to
affirm the upstream model license and deliberate execution of repository code.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable
import json
import re

import torch


_COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
DEFAULT_KIMI_REPO = "moonshotai/Kimi-K3.1-Pro"
DEFAULT_KIMI_REVISION = "c51ef0766d2cef8b78c972f97710245f9866c939"


@dataclass(frozen=True)
class KimiBaseTeacherSpec:
    repo_id: str = DEFAULT_KIMI_REPO
    revision: str = DEFAULT_KIMI_REVISION

    def __post_init__(self) -> None:
        if not self.repo_id or "/" not in self.repo_id:
            raise ValueError("repo_id must be an owner/model identifier")
        if not _COMMIT_RE.fullmatch(self.revision):
            raise ValueError("teacher revision must be a pinned 40-character commit SHA")


class KimiFrozenBaseTeacher:
    """Teacher interface consumed by TeacherToStudentBaseDistiller."""

    def __init__(self, spec: KimiBaseTeacherSpec, model: Any, tokenizer: Any) -> None:
        self.spec = spec
        self.model = model
        self.tokenizer = tokenizer
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

    @classmethod
    def from_local_checkpoint(
        cls,
        model_dir: str | Path,
        *,
        spec: KimiBaseTeacherSpec = KimiBaseTeacherSpec(),
        accept_upstream_license: bool = False,
        allow_remote_code: bool = False,
        device_map: str = "auto",
        torch_dtype: str = "auto",
        token: str | None = None,
    ) -> "KimiFrozenBaseTeacher":
        """Load only from a pre-downloaded local snapshot; never contacts the Hub."""
        if accept_upstream_license is not True:
            raise PermissionError(
                "review the upstream kimi-k3.1-pro license and pass "
                "accept_upstream_license=True only after accepting its terms"
            )
        if allow_remote_code is not True:
            raise PermissionError(
                "Kimi requires repository model code; pass allow_remote_code=True "
                "only after reviewing the pinned source code"
            )
        source = Path(model_dir).expanduser().resolve()
        config_path = source / "config.json"
        if not config_path.is_file():
            raise FileNotFoundError(f"local Kimi config.json missing: {config_path}")
        config = json.loads(config_path.read_text(encoding="utf-8"))
        text_config = config.get("text_config") or {}
        if not isinstance(text_config, dict):
            raise ValueError("local Kimi config text_config must be an object")
        qconfig = config.get("quantization_config") or text_config.get("quantization_config") or {}
        if qconfig.get("format") != "mxfp4-pack-quantized":
            raise ValueError("local checkpoint config does not describe the expected Kimi MXFP4 format")
        if int(text_config.get("num_hidden_layers", config.get("num_hidden_layers", 0))) != 93:
            raise ValueError("local checkpoint architecture does not match pinned Kimi K3.1 Pro metadata")
        if int(text_config.get("num_experts", config.get("num_experts", 0))) != 896:
            raise ValueError("local checkpoint expert count does not match pinned Kimi K3.1 Pro metadata")
        if config.get("model_type") != "kimi_k31" or text_config.get("model_type") != "kimi_linear":
            raise ValueError("local checkpoint model_type does not match Kimi K3.1 Pro")

        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            str(source), local_files_only=True, trust_remote_code=True, token=token
        )
        model = AutoModelForSeq2SeqLM.from_pretrained(
            str(source), local_files_only=True, trust_remote_code=True,
            device_map=device_map, torch_dtype=torch_dtype, low_cpu_mem_usage=True,
            token=token,
        )
        return cls(spec, model, tokenizer)

    def _input_device(self) -> torch.device:
        try:
            embedding = self.model.get_input_embeddings()
            if embedding is not None and embedding.weight.device.type != "meta":
                return embedding.weight.device
        except (AttributeError, RuntimeError):
            pass
        for parameter in self.model.parameters():
            if parameter.device.type != "meta":
                return parameter.device
        raise RuntimeError("could not determine the Kimi teacher input device")

    def generate(self, prompt: str, *, max_new_tokens: int = 128) -> str:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be non-empty text")
        if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or max_new_tokens < 1:
            raise ValueError("max_new_tokens must be a positive integer")

        rendered = prompt
        if hasattr(self.tokenizer, "apply_chat_template"):
            try:
                rendered = self.tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            except (TypeError, ValueError):
                rendered = prompt

        encoded = self.tokenizer(rendered, return_tensors="pt")
        device = self._input_device()
        encoded = {key: value.to(device) for key, value in encoded.items()}
        self.model.eval()
        with torch.inference_mode():
            generated = self.model.generate(
                **encoded, max_new_tokens=max_new_tokens, do_sample=False,
                use_cache=True,
            )
        # Seq2Seq generate() returns decoder tokens only; causal generation returns
        # prompt + continuation. Slice only the causal path.
        if bool(getattr(getattr(self.model, "config", None), "is_encoder_decoder", False)):
            generated_ids = generated[0]
        else:
            generated_ids = generated[0, encoded["input_ids"].shape[1]:]
        return self.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()


def build_kimi_neurocore_base_distiller(
    *,
    teacher: KimiFrozenBaseTeacher,
    student_model: Any,
    student_tokenizer: Any,
    learning_rate: float = 1e-4,
    router_aux_weight: float = 0.01,
    weight_decay: float = 0.01,
    optimizer_name: str = "adafactor",
):
    """Connect the frozen Kimi teacher to the existing whole-base NeuroCore trainer."""
    from teacher_base_distillation import TeacherToStudentBaseDistiller

    return TeacherToStudentBaseDistiller(
        teacher=teacher,
        student_model=student_model,
        student_tokenizer=student_tokenizer,
        learning_rate=learning_rate,
        router_aux_weight=router_aux_weight,
        weight_decay=weight_decay,
        optimizer_name=optimizer_name,
    )


def run_kimi_neurocore_base_distillation(
    *,
    teacher: KimiFrozenBaseTeacher,
    student_model: Any,
    student_tokenizer: Any,
    prompts: Iterable[str],
    steps: int,
    checkpoint_path: str | Path,
    tokenizer_fingerprint: str,
    prompt_fingerprint: str,
    optimizer_name: str = "adafactor",
    learning_rate: float = 1e-4,
    max_new_tokens: int = 128,
) -> dict[str, Any]:
    """Train all native NeuroCore student parameters, then save a provisional checkpoint."""
    prompt_list = list(prompts)
    if not prompt_list:
        raise ValueError("at least one approved training prompt is required")
    if steps < 1:
        raise ValueError("steps must be positive")
    distiller = build_kimi_neurocore_base_distiller(
        teacher=teacher, student_model=student_model,
        student_tokenizer=student_tokenizer, optimizer_name=optimizer_name,
        learning_rate=learning_rate,
    )
    training = distiller.train(prompt_list, steps=steps, max_new_tokens=max_new_tokens)
    saved = distiller.save_checkpoint(
        str(checkpoint_path),
        tokenizer_fingerprint=tokenizer_fingerprint,
        prompt_fingerprint=prompt_fingerprint,
        teacher_revision=teacher.spec.revision,
    )
    return {
        "status": "KIMI_TO_NEUROCORE_BASE_DISTILLATION_CHECKPOINTED",
        "teacher_repo_id": teacher.spec.repo_id,
        "teacher_revision": teacher.spec.revision,
        "training": training,
        "checkpoint": saved,
        "promotion_policy": {
            "provisional_until_independent_validation": True,
            "expert_workers_may_consume": False,
            "direct_teacher_tensor_copy": False,
        },
    }
