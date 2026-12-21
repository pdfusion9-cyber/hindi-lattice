#!/usr/bin/env python3
"""Read-only tensor-by-tensor dense weight drift audit for Dhīr Base vs NeuroCore."""
from __future__ import annotations

import argparse
import json
import math
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open

BASE_MODEL_ID = "zenteiq-ai/Dhir-2B"
BASE_REVISION = "7cbe444cd1e45e25197cfa0f683b2cb575858169"


def index_safetensors(root: Path, stack: ExitStack) -> tuple[dict[str, Any], list[str]]:
    files = sorted(Path(root).rglob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"no safetensors files under {root}")
    handles: dict[Path, Any] = {}
    keys: dict[str, Any] = {}
    for path in files:
        handle = stack.enter_context(safe_open(str(path), framework="pt", device="cpu"))
        handles[path] = handle
        for key in handle.keys():
            if key in keys:
                raise ValueError(f"duplicate tensor key across safetensors files: {key}")
            keys[key] = (path, handle)
    return keys, [str(p.relative_to(root)) for p in files]


def layer_name(key: str) -> str:
    import re
    match = re.search(r"(?:^|\.)layers\.(\d+)(?:\.|$)", key)
    return f"layer_{int(match.group(1)):02d}" if match else "non_layer_parameters"


def compare_tensor(a: torch.Tensor, b: torch.Tensor, chunk_elements: int = 1_000_000) -> dict[str, Any]:
    if tuple(a.shape) != tuple(b.shape):
        raise ValueError(f"tensor shape mismatch: {tuple(a.shape)} != {tuple(b.shape)}")
    if a.numel() == 0:
        raise ValueError("empty model tensor")
    af = a.reshape(-1)
    bf = b.reshape(-1)
    diff_sq = base_sq = pilot_sq = dot = abs_sum = 0.0
    changed = 0
    max_abs = 0.0
    for start in range(0, af.numel(), chunk_elements):
        av = af[start:start + chunk_elements].to(torch.float32)
        bv = bf[start:start + chunk_elements].to(torch.float32)
        if not bool(torch.isfinite(av).all()) or not bool(torch.isfinite(bv).all()):
            raise FloatingPointError("non-finite value found in model weights")
        delta = bv - av
        diff_sq += float(torch.sum(delta * delta).item())
        base_sq += float(torch.sum(av * av).item())
        pilot_sq += float(torch.sum(bv * bv).item())
        dot += float(torch.sum(av * bv).item())
        abs_sum += float(torch.sum(delta.abs()).item())
        changed += int(torch.count_nonzero(delta).item())
        max_abs = max(max_abs, float(delta.abs().max().item()))
    count = int(a.numel())
    rms = math.sqrt(diff_sq / count)
    base_rms = math.sqrt(base_sq / count)
    pilot_rms = math.sqrt(pilot_sq / count)
    cosine = dot / math.sqrt(base_sq * pilot_sq) if base_sq > 0 and pilot_sq > 0 else None
    return {
        "shape": list(a.shape),
        "numel": count,
        "base_dtype": str(a.dtype),
        "pilot_dtype": str(b.dtype),
        "changed_elements": changed,
        "changed_fraction": changed / count,
        "delta_rms": rms,
        "base_rms": base_rms,
        "pilot_rms": pilot_rms,
        "relative_rms_delta": rms / max(base_rms, 1e-30),
        "mean_absolute_delta": abs_sum / count,
        "max_absolute_delta": max_abs,
        "cosine_similarity": cosine,
    }


def audit_weight_drift(base_dir: Path, pilot_dir: Path) -> dict[str, Any]:
    with ExitStack() as stack:
        base_index, base_files = index_safetensors(base_dir, stack)
        pilot_index, pilot_files = index_safetensors(pilot_dir, stack)
        base_keys, pilot_keys = set(base_index), set(pilot_index)
        if base_keys != pilot_keys:
            raise ValueError(
                "model tensor key sets differ: "
                f"base_only={sorted(base_keys - pilot_keys)[:20]}, "
                f"pilot_only={sorted(pilot_keys - base_keys)[:20]}"
            )

        per_tensor: dict[str, Any] = {}
        groups: dict[str, dict[str, float]] = {}
        total_params = changed_total = 0
        total_delta_sq = total_base_sq = total_pilot_sq = total_dot = 0.0
        global_max = 0.0

        for key in sorted(base_keys):
            base_handle = base_index[key][1]
            pilot_handle = pilot_index[key][1]
            a = base_handle.get_tensor(key)
            b = pilot_handle.get_tensor(key)
            metrics = compare_tensor(a, b)
            per_tensor[key] = metrics

            n = metrics["numel"]
            changed_total += metrics["changed_elements"]
            total_params += n
            total_delta_sq += (metrics["delta_rms"] ** 2) * n
            total_base_sq += (metrics["base_rms"] ** 2) * n
            total_pilot_sq += (metrics["pilot_rms"] ** 2) * n
            if metrics["cosine_similarity"] is not None:
                total_dot += metrics["cosine_similarity"] * metrics["base_rms"] * metrics["pilot_rms"] * n
            global_max = max(global_max, metrics["max_absolute_delta"])

            group = groups.setdefault(layer_name(key), {
                "parameters": 0, "changed_elements": 0, "delta_sq_sum": 0.0,
                "base_sq_sum": 0.0, "pilot_sq_sum": 0.0, "max_absolute_delta": 0.0,
            })
            group["parameters"] += n
            group["changed_elements"] += metrics["changed_elements"]
            group["delta_sq_sum"] += (metrics["delta_rms"] ** 2) * n
            group["base_sq_sum"] += (metrics["base_rms"] ** 2) * n
            group["pilot_sq_sum"] += (metrics["pilot_rms"] ** 2) * n
            group["max_absolute_delta"] = max(group["max_absolute_delta"], metrics["max_absolute_delta"])
            del a, b

    layer_report = {}
    for name, values in groups.items():
        n = int(values["parameters"])
        delta_rms = math.sqrt(values["delta_sq_sum"] / n)
        base_rms = math.sqrt(values["base_sq_sum"] / n)
        layer_report[name] = {
            "parameters": n,
            "changed_elements": int(values["changed_elements"]),
            "changed_fraction": values["changed_elements"] / n,
            "delta_rms": delta_rms,
            "relative_rms_delta": delta_rms / max(base_rms, 1e-30),
            "max_absolute_delta": values["max_absolute_delta"],
        }

    global_delta_rms = math.sqrt(total_delta_sq / total_params)
    global_base_rms = math.sqrt(total_base_sq / total_params)
    return {
        "status": "READ_ONLY_DENSE_WEIGHT_DRIFT_AUDIT_COMPLETED",
        "base_model_id": BASE_MODEL_ID,
        "base_model_revision": BASE_REVISION,
        "base_safetensors_files": base_files,
        "pilot_safetensors_files": pilot_files,
        "tensor_key_sets_identical": True,
        "tensor_count": len(per_tensor),
        "total_parameters_compared": total_params,
        "changed_parameters": changed_total,
        "changed_parameter_fraction": changed_total / total_params,
        "global_delta_rms": global_delta_rms,
        "global_relative_rms_delta": global_delta_rms / max(global_base_rms, 1e-30),
        "global_max_absolute_delta": global_max,
        "per_layer": layer_report,
        "per_tensor": per_tensor,
        "interpretation": (
            "Exact stored-tensor comparison only. It quantifies checkpoint drift; "
            "it does not by itself establish that drift caused a generation-quality change."
        ),
        "optimizer_created": False,
        "optimizer_steps": 0,
        "backward_called": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-dir", required=True)
    parser.add_argument("--pilot-dir", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    report = audit_weight_drift(Path(args.base_dir), Path(args.pilot_dir))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    compact = {key: value for key, value in report.items() if key not in ("per_tensor", "per_layer")}
    compact["layers_with_largest_relative_drift"] = sorted(
        (
            {"layer": name, **metrics}
            for name, metrics in report["per_layer"].items()
        ),
        key=lambda item: item["relative_rms_delta"],
        reverse=True,
    )[:8]
    print(json.dumps(compact, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
