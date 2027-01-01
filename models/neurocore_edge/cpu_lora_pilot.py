"""Small, isolated CPU LoRA feasibility pilot for the pinned Dhīr-2B backbone.

Only rank-2 LoRA matrices on q_proj/v_proj in the final two decoder layers are
trainable. Base weights remain frozen; the adapter is saved separately and is
never merged into or substituted for the canonical NeuroCore checkpoint.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
import resource
import time
import random
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file

from dhir2b_neurocore import DEFAULT_MODEL_ID, Dhir2BNeuroCore, find_decoder_layers
from dhir_vendor.modeling_dhir import _causal_mask

MODEL_REVISION = "7cbe444cd1e45e25197cfa0f683b2cb575858169"
DEFAULT_DATA_DIR = Path(__file__).parent / "reasoning_sft_cpu_pilot"

class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int = 2, alpha: float = 4.0):
        super().__init__()
        if not isinstance(base, nn.Linear):
            raise TypeError("LoRA target must wrap nn.Linear")
        if rank < 1 or rank > min(base.in_features, base.out_features):
            raise ValueError("invalid LoRA rank")
        self.base = base
        self.rank = int(rank)
        self.alpha = float(alpha)
        for parameter in self.base.parameters():
            parameter.requires_grad_(False)
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.scaling = self.alpha / self.rank

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_output = self.base(x)
        adapter_input = x.to(dtype=self.lora_A.dtype)
        low_rank = F.linear(F.linear(adapter_input, self.lora_A), self.lora_B)
        return base_output + (low_rank * self.scaling).to(dtype=base_output.dtype)

def attach_lora(backbone: nn.Module, *, rank: int = 2, last_layers: int = 2) -> list[str]:
    if last_layers < 1 or last_layers > 4:
        raise ValueError("last_layers must be between 1 and 4")
    for parameter in backbone.parameters():
        parameter.requires_grad_(False)
    layers = find_decoder_layers(backbone)
    if len(layers) < last_layers:
        raise ValueError("model has fewer decoder layers than requested LoRA placement")
    targets = []
    for layer_index in range(len(layers) - last_layers, len(layers)):
        attention = layers[layer_index].self_attn
        for projection_name in ("q_proj", "v_proj"):
            base = getattr(attention, projection_name)
            setattr(attention, projection_name, LoRALinear(base, rank=rank, alpha=2.0 * rank))
            targets.append(f"model.layers.{layer_index}.self_attn.{projection_name}")
    return targets

def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    # Split only on the JSONL record delimiter. splitlines() also treats U+2028/U+2029
    # inside Unicode prompt/answer text as record boundaries and corrupts valid JSON.
    for line_number, line in enumerate(path.read_text(encoding="utf-8").split("\n"), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not all(isinstance(row.get(k), str) and row[k].strip()
                   for k in ("id", "language", "prompt", "response", "task")):
            raise ValueError(f"invalid training row at {path}:{line_number}")
        rows.append(row)
    if not rows:
        raise ValueError(f"dataset is empty: {path}")
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError(f"duplicate IDs in dataset: {path}")
    return rows

def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def encode_sft_row(tokenizer: Any, row: dict[str, Any]) -> dict[str, torch.Tensor]:
    """Return full prompt+answer ids with prompt labels masked to -100."""
    apply_chat = getattr(tokenizer, "apply_chat_template", None)
    chat_template = getattr(tokenizer, "chat_template", None)
    if chat_template and callable(apply_chat):
        prompt_result = apply_chat(
            [{"role": "user", "content": row["prompt"]}],
            tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt",
        )
        full_result = apply_chat(
            [{"role": "user", "content": row["prompt"]},
             {"role": "assistant", "content": row["response"]}],
            tokenize=True, add_generation_prompt=False,
            return_dict=True, return_tensors="pt",
        )
        prompt_ids = prompt_result["input_ids"]
        input_ids = full_result["input_ids"]
        if input_ids.shape[-1] <= prompt_ids.shape[-1]:
            raise ValueError(f"no supervised answer tokens in {row['id']}")
        if not torch.equal(input_ids[:, :prompt_ids.shape[-1]], prompt_ids):
            raise ValueError(f"chat template prompt is not a prefix in {row['id']}")
        attention_mask = full_result.get(
            "attention_mask", torch.ones_like(input_ids)
        )
        labels = input_ids.clone()
        labels[:, :prompt_ids.shape[-1]] = -100
    else:
        prompt_text = row["prompt"] + "\n"
        full_text = prompt_text + row["response"]
        eos = getattr(tokenizer, "eos_token", None)
        if eos:
            full_text += eos
        prompt_enc = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=True)
        full_enc = tokenizer(full_text, return_tensors="pt", add_special_tokens=True)
        prompt_ids, input_ids = prompt_enc["input_ids"], full_enc["input_ids"]
        if input_ids.shape[-1] <= prompt_ids.shape[-1] or not torch.equal(
            input_ids[:, :prompt_ids.shape[-1]], prompt_ids
        ):
            raise ValueError(f"tokenizer prefix mismatch in {row['id']}")
        attention_mask = full_enc.get("attention_mask", torch.ones_like(input_ids))
        labels = input_ids.clone()
        labels[:, :prompt_ids.shape[-1]] = -100
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }

def evaluate(backbone: nn.Module, tokenizer: Any, rows: list[dict[str, Any]]) -> float:
    backbone.eval()
    losses = []
    with torch.no_grad():
        for row in rows:
            batch = encode_sft_row(tokenizer, row)
            output = backbone(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                labels=batch["labels"],
                use_cache=False,
            )
            loss = float(output.loss.detach().float().item())
            if not math.isfinite(loss):
                raise RuntimeError("non-finite validation loss")
            losses.append(loss)
    return sum(losses) / len(losses)


def prepare_prefix_cache(backbone: nn.Module, batch: dict[str, torch.Tensor],
                         *, prefix_layers: int) -> dict[str, torch.Tensor]:
    """Compute frozen lower decoder layers once; cache their exact hidden states."""
    body = getattr(backbone, "model", None)
    if body is None or not hasattr(body, "layers") or not hasattr(body, "embed_tokens"):
        raise TypeError("cached-prefix path requires the native Dhīr decoder layout")
    if not 0 <= prefix_layers < len(body.layers):
        raise ValueError("prefix_layers must leave at least one trainable decoder layer")
    input_ids = batch["input_ids"]
    attention_mask = batch["attention_mask"]
    inputs_embeds = body.embed_tokens(input_ids)
    position_ids = torch.arange(
        inputs_embeds.shape[1], device=inputs_embeds.device
    ).unsqueeze(0)
    position_embeddings = body.rotary_emb(inputs_embeds, position_ids)
    causal_mask = _causal_mask(
        attention_mask, inputs_embeds, 0, body.config._attn_implementation
    )
    hidden_states = inputs_embeds
    with torch.no_grad():
        for layer in body.layers[:prefix_layers]:
            hidden_states = layer(
                hidden_states,
                attention_mask=causal_mask,
                position_ids=position_ids,
                position_embeddings=position_embeddings,
            )
    return {
        "prefix_hidden": hidden_states.detach(),
        "causal_mask": causal_mask,
        "position_ids": position_ids,
        "position_cos": position_embeddings[0],
        "position_sin": position_embeddings[1],
        "labels": batch["labels"],
    }


def cached_completion_loss(backbone: nn.Module, cached: dict[str, torch.Tensor],
                           *, prefix_layers: int,
                           max_supervised_tokens: int | None = None) -> torch.Tensor:
    """Run the trainable tail and project only positions with supervised next-token labels."""
    body = backbone.model
    hidden_states = cached["prefix_hidden"]
    position_embeddings = (cached["position_cos"], cached["position_sin"])
    for layer in body.layers[prefix_layers:]:
        hidden_states = layer(
            hidden_states,
            attention_mask=cached["causal_mask"],
            position_ids=cached["position_ids"],
            position_embeddings=position_embeddings,
        )
    hidden_states = body.norm(hidden_states)
    shifted_labels = cached["labels"][:, 1:].contiguous()
    supervised = shifted_labels.ne(-100)
    if not bool(supervised.any()):
        raise ValueError("cached example has no supervised completion tokens")
    # Exact full-token loss remains the default for validation. CPU training may
    # project a deterministic, evenly spaced subset of completion positions to
    # reduce the 131k-vocabulary lm_head cost. The sample spans the full answer.
    supervised_positions = torch.nonzero(supervised[0], as_tuple=False).flatten()
    if max_supervised_tokens is not None:
        if max_supervised_tokens < 1:
            raise ValueError("max_supervised_tokens must be positive")
        if supervised_positions.numel() > max_supervised_tokens:
            sample_indices = torch.linspace(
                0, supervised_positions.numel() - 1,
                steps=max_supervised_tokens,
                device=supervised_positions.device,
            ).round().long()
            supervised_positions = supervised_positions.index_select(0, sample_indices)
    prediction_states = hidden_states[:, :-1, :].index_select(
        1, supervised_positions
    ).reshape(-1, hidden_states.shape[-1])
    targets = shifted_labels.index_select(1, supervised_positions).reshape(-1)
    logits = backbone.lm_head(prediction_states)
    return F.cross_entropy(logits.float(), targets)


def prepare_cached_examples(backbone: nn.Module, tokenizer: Any,
                            rows: list[dict[str, Any]], *,
                            prefix_layers: int) -> list[dict[str, torch.Tensor]]:
    """Tokenize rows and cache the frozen prefix once for repeated tail-only epochs."""
    prepared = []
    for row in rows:
        cached = prepare_prefix_cache(
            backbone, encode_sft_row(tokenizer, row), prefix_layers=prefix_layers
        )
        cached["row_id"] = row["id"]
        prepared.append(cached)
    return prepared


def evaluate_cached(backbone: nn.Module, prepared_rows: list[dict[str, torch.Tensor]],
                    *, prefix_layers: int) -> float:
    backbone.eval()
    losses = []
    with torch.no_grad():
        for cached in prepared_rows:
            loss = float(cached_completion_loss(
                backbone, cached, prefix_layers=prefix_layers
            ).detach().float().item())
            if not math.isfinite(loss):
                raise RuntimeError("non-finite cached validation loss")
            losses.append(loss)
    return sum(losses) / len(losses)


def validate_manifest_counts(manifest: dict[str, Any], train_rows: list[dict[str, Any]],
                            validation_rows: list[dict[str, Any]]) -> None:
    if len(train_rows) != manifest.get("train_rows") or len(validation_rows) != manifest.get("validation_rows"):
        raise ValueError("dataset row counts do not match manifest")
    observed_total = dict(Counter(row["language"] for row in train_rows + validation_rows))
    if observed_total != manifest.get("languages"):
        raise ValueError("dataset language counts do not match manifest")
    observed_partitions = {
        "train": dict(Counter(row["language"] for row in train_rows)),
        "validation": dict(Counter(row["language"] for row in validation_rows)),
    }
    if observed_partitions != manifest.get("partition_language_counts"):
        raise ValueError("dataset partition language counts do not match manifest")

def select_training_rows(train_rows: list[dict[str, Any]], max_steps: int, seed: int = 42) -> list[dict[str, Any]]:
    """Select unique scenarios by task, keeping bilingual pairs balanced where possible."""
    if max_steps < 1 or max_steps > len(train_rows):
        raise ValueError("max_steps must fit the available training rows")
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in train_rows:
        scenario = str(row.get("scenario_id") or row["id"])
        groups.setdefault(scenario, []).append(row)
    by_task: dict[str, list[list[dict[str, Any]]]] = {}
    for scenario_rows in groups.values():
        task = str(scenario_rows[0].get("task", "unspecified"))
        if any(str(row.get("task", "unspecified")) != task for row in scenario_rows):
            raise ValueError("paired scenario rows disagree on task")
        by_task.setdefault(task, []).append(scenario_rows)
    rng = random.Random(seed)
    for task_rows in by_task.values():
        rng.shuffle(task_rows)
    tasks = sorted(by_task)
    selected: list[dict[str, Any]] = []
    task_cursor = 0
    while len(selected) < max_steps:
        found = False
        for offset in range(len(tasks)):
            task = tasks[(task_cursor + offset) % len(tasks)]
            candidates = by_task[task]
            if not candidates:
                continue
            scenario_rows = candidates.pop()
            scenario_rows = sorted(scenario_rows, key=lambda row: (row.get("language") != "hi", row["id"]))
            for row in scenario_rows:
                if len(selected) < max_steps:
                    selected.append(row)
            task_cursor = (tasks.index(task) + 1) % len(tasks)
            found = True
            break
        if not found:
            break
    if len(selected) != max_steps:
        raise ValueError("could not select the requested number of training rows")
    return selected

def run_pilot(*, data_dir: Path, output_dir: Path, threads: int = 4,
              max_steps: int = 4, learning_rate: float = 1e-3, seed: int = 42,
              max_loss_tokens: int | None = None,
              federated_runner_id: int | None = None, federated_num_runners: int = 20,
              federated_shared_a: bool = False) -> dict[str, Any]:
    if not 1 <= threads <= 8:
        raise ValueError("threads must be between 1 and 8")
    if not 1 <= max_steps <= 20:
        raise ValueError("max_steps must be between 1 and 20")
    if not 1e-5 <= learning_rate <= 1e-2:
        raise ValueError("learning_rate outside safe pilot range")
    if max_loss_tokens is not None and not 16 <= max_loss_tokens <= 512:
        raise ValueError("max_loss_tokens must be None or between 16 and 512")
    manifest_path = data_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("permissions", {}).get("cpu_mechanics_pilot_only") is not True:
        raise PermissionError("dataset manifest does not permit this isolated pilot")
    if manifest.get("permissions", {}).get("scale_training_approved") is not False:
        raise PermissionError("pilot dataset must remain explicitly unapproved for scale training")
    federated_manifest = manifest.get("federated", {})
    if federated_runner_id is not None:
        if not federated_manifest:
            raise ValueError("federated runner requires a sharded dataset manifest")
        if int(federated_manifest.get("runner_id", -1)) != federated_runner_id:
            raise ValueError("runner ID does not match assigned data shard")
        if int(federated_manifest.get("num_runners", -1)) != federated_num_runners:
            raise ValueError("runner count does not match federated data manifest")
        if max_steps != 1:
            raise ValueError("federated round 001 is limited to exactly one optimizer step per runner")
        if not federated_shared_a:
            raise ValueError("federated round 001 requires deterministic shared LoRA-A initialization")
    elif federated_shared_a:
        raise ValueError("shared LoRA-A mode requires a federated runner ID")

    train_path = data_dir / "train.jsonl"
    validation_path = data_dir / "validation.jsonl"
    train_rows = load_jsonl(train_path)
    validation_rows = load_jsonl(validation_path)
    validate_manifest_counts(manifest, train_rows, validation_rows)
    if manifest.get("requires_independent_review_before_optimizer_steps") is True:
        approval = manifest.get("internal_training_approval", {})
        if manifest.get("permissions", {}).get("internal_training_allowed") is not True:
            raise PermissionError("independent human review has not authorized internal training")
        if approval.get("approved") is not True or not approval.get("approval_id") or not approval.get("reviewer") or not approval.get("reviewed_at"):
            raise PermissionError("a complete, recorded human approval is required before optimizer steps")
        if approval.get("train_sha256") != _hash_file(train_path):
            raise PermissionError("approved training-file SHA-256 does not match current file")
        if approval.get("validation_sha256") != _hash_file(validation_path):
            raise PermissionError("approved validation-file SHA-256 does not match current file")
        if not approval.get("tokenizer_vocab_sha256"):
            raise PermissionError("approved Dhīr tokenizer vocabulary SHA-256 is required")
    if max_steps > 4 and manifest.get("permissions", {}).get("internal_training_allowed") is not True:
        raise PermissionError("more than four optimizer steps require explicit internal-training approval")
    selected_train_rows = select_training_rows(train_rows, max_steps=max_steps, seed=seed)
    torch.set_num_threads(threads)
    model, tokenizer, loading = Dhir2BNeuroCore.import_pretrained(
        model_id=DEFAULT_MODEL_ID, revision=MODEL_REVISION, dtype=torch.bfloat16
    )
    if any(loading.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise RuntimeError("pinned Dhīr backbone load audit failed")
    if manifest.get("requires_independent_review_before_optimizer_steps") is True:
        approval = manifest.get("internal_training_approval", {})
        tokenizer_manifest = getattr(tokenizer, "neurocore_manifest", {})
        actual_tokenizer_vocab_sha = tokenizer_manifest.get("tokenizer_vocab_sha256")
        if actual_tokenizer_vocab_sha != approval.get("tokenizer_vocab_sha256"):
            raise PermissionError("loaded Dhīr tokenizer vocabulary SHA-256 does not match the approved manifest")
    backbone = model.backbone
    backbone.config.use_cache = False
    # Reinitialize LoRA from the same seed on every federated worker. With A frozen
    # and identical, averaging B yields the weighted average of the effective deltas.
    torch.manual_seed(seed)
    targets = attach_lora(backbone, rank=2, last_layers=2)
    if federated_shared_a:
        for module in backbone.modules():
            if isinstance(module, LoRALinear):
                module.lora_A.requires_grad_(False)
    trainable = [p for p in backbone.parameters() if p.requires_grad]
    trainable_count = sum(p.numel() for p in trainable)
    if not trainable or not all(p.dtype == torch.float32 for p in trainable):
        raise RuntimeError("LoRA trainable parameter audit failed")
    decoder_layers = find_decoder_layers(backbone)
    prefix_layers = len(decoder_layers) - 2
    backbone.eval()
    cache_started = time.perf_counter()
    train_cache = prepare_cached_examples(
        backbone, tokenizer, selected_train_rows, prefix_layers=prefix_layers
    )
    validation_cache = prepare_cached_examples(
        backbone, tokenizer, validation_rows, prefix_layers=prefix_layers
    )
    prefix_cache_build_seconds = time.perf_counter() - cache_started
    initial_validation_started = time.perf_counter()
    initial_validation_loss = evaluate_cached(
        backbone, validation_cache, prefix_layers=prefix_layers
    )
    initial_validation_seconds = time.perf_counter() - initial_validation_started
    optimizer = torch.optim.AdamW(trainable, lr=learning_rate, weight_decay=0.0)
    step_seconds = []
    losses = []
    train_supervised_tokens = sum(
        int(cached["labels"][:, 1:].ne(-100).sum().item())
        for cached in train_cache
    )
    training_started = time.perf_counter()
    for step, cached in enumerate(train_cache):
        optimizer.zero_grad(set_to_none=True)
        started = time.perf_counter()
        loss = cached_completion_loss(
            backbone, cached, prefix_layers=prefix_layers,
            max_supervised_tokens=max_loss_tokens,
        )
        if not torch.isfinite(loss):
            raise RuntimeError("non-finite training loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
        optimizer.step()
        step_seconds.append(time.perf_counter() - started)
        losses.append(float(loss.detach().float().item()))
    training_loop_seconds = time.perf_counter() - training_started
    final_validation_started = time.perf_counter()
    final_validation_loss = evaluate_cached(
        backbone, validation_cache, prefix_layers=prefix_layers
    )
    final_validation_seconds = time.perf_counter() - final_validation_started
    end_to_end_training_seconds = (
        prefix_cache_build_seconds + initial_validation_seconds
        + training_loop_seconds + final_validation_seconds
    )
    adapter_state = {
        name: parameter.detach().cpu().contiguous()
        for name, parameter in backbone.named_parameters()
        if parameter.requires_grad or (
            federated_shared_a and (name.endswith(".lora_A") or name.endswith(".lora_B"))
        )
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    adapter_path = output_dir / "reasoning_lora_adapter.safetensors"
    save_file(adapter_state, str(adapter_path))
    report = {
        "status": "COMPLETED_ISOLATED_CPU_LORA_FEASIBILITY_PILOT",
        "base_model_id": DEFAULT_MODEL_ID,
        "base_model_revision": MODEL_REVISION,
        "architecture_version": "0.5.0-dhir-native-noexperts",
        "device": "cpu",
        "dtype": "BF16 frozen base + FP32 LoRA",
        "threads": threads,
        "cached_frozen_prefix_layers": prefix_layers,
        "prefix_cache_build_seconds": round(prefix_cache_build_seconds, 3),
        "cached_tail_training_loop_seconds": round(training_loop_seconds, 3),
        "initial_validation_seconds": round(initial_validation_seconds, 3),
        "final_validation_seconds": round(final_validation_seconds, 3),
        "end_to_end_training_seconds": round(end_to_end_training_seconds, 3),
        "end_to_end_seconds_per_optimizer_step": round(
            end_to_end_training_seconds / max_steps, 3
        ),
        "training_supervised_completion_tokens": train_supervised_tokens,
        "training_loss_token_budget_per_example": max_loss_tokens,
        "training_loss_objective": (
            "deterministic_evenly_spaced_completion_token_sample"
            if max_loss_tokens is not None else "all_completion_tokens"
        ),
        "end_to_end_supervised_tokens_per_second": round(
            train_supervised_tokens / max(end_to_end_training_seconds, 1e-9), 3
        ),
        "loss_projection": "supervised_completion_tokens_only",
        "train_rows": len(train_rows),
        "validation_rows": len(validation_rows),
        "training_steps": max_steps,
        "training_seed": seed,
        "training_examples_used": len(selected_train_rows),
        "federated_round_id": federated_manifest.get("round_id") if federated_runner_id is not None else None,
        "federated_runner_id": federated_runner_id,
        "federated_num_runners": federated_num_runners if federated_runner_id is not None else None,
        "federated_shared_a": federated_shared_a,
        "adapter_init_seed": seed if federated_shared_a else None,
        "data_shard_sha256": federated_manifest.get("shard_train_sha256") if federated_runner_id is not None else None,
        "global_train_sha256": federated_manifest.get("global_train_sha256") if federated_runner_id is not None else None,
        "validation_sha256": manifest.get("validation_sha256") if federated_runner_id is not None else None,
        "training_rows_used": [row["id"] for row in selected_train_rows],
        "training_scenario_ids_used": [row.get("scenario_id", row["id"]) for row in selected_train_rows],
        "training_languages_used": dict(Counter(row.get("language", "unknown") for row in selected_train_rows)),
        "learning_rate": learning_rate,
        "lora_rank": 2,
        "target_layers": targets,
        "trainable_parameters": trainable_count,
        "initial_validation_loss": round(initial_validation_loss, 6),
        "final_validation_loss": round(final_validation_loss, 6),
        "validation_loss_delta": round(final_validation_loss - initial_validation_loss, 6),
        "mean_training_step_seconds": round(statistics_mean(step_seconds), 3),
        "training_steps_per_second": round(max_steps / sum(step_seconds), 6),
        "training_loss_by_step": [round(x, 6) for x in losses],
        "peak_rss_kib": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        "adapter_file": adapter_path.name,
        "adapter_sha256": _hash_file(adapter_path),
        "base_weights_trainable": False,
        "base_weights_merged_or_overwritten": False,
        "adapter_merged": False,
        "canonical_checkpoint_modified": False,
        "tokenizer_vocab_modified": False,
        "human_values_dataset_used": False,
        "scale_training_approved": False,
        "interpretation": (
            "A mechanics and resource pilot only. Validation-loss movement on this tiny "
            "synthetic set is not proof of general reasoning improvement. Do not merge "
            "the adapter or scale training until independent data review and held-out "
            "human evaluation are complete."
        ),
        "reviewed_source_sha256": loading.get("reviewed_source_sha256", {}),
    }
    (output_dir / "cpu_lora_pilot_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report

def statistics_mean(values: list[float]) -> float:
    return sum(values) / max(len(values), 1)

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--max-steps", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-loss-tokens", type=int, default=None,
                        help="Optional deterministic completion-token projection budget; validation remains full-token.")
    parser.add_argument("--federated-runner-id", type=int, default=None)
    parser.add_argument("--federated-num-runners", type=int, default=20)
    parser.add_argument("--federated-shared-a", action="store_true")
    args = parser.parse_args()
    report = run_pilot(
        data_dir=args.data_dir, output_dir=args.output_dir,
        threads=args.threads, max_steps=args.max_steps,
        learning_rate=args.learning_rate, seed=args.seed,
        max_loss_tokens=args.max_loss_tokens,
        federated_runner_id=args.federated_runner_id,
        federated_num_runners=args.federated_num_runners,
        federated_shared_a=args.federated_shared_a,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
