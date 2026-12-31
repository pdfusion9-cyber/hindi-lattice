#!/usr/bin/env python3
"""Autoregressive sequential parameter-block generator for NeuroCore.

A compact transition is trained on consecutive blocks from a mapped tensor.
At inference it uses only the serialized transition model and its first block:
no NCBAF3 archive, checkpoint, source sample, or network access is needed.
The first prototype deliberately reports rollout fidelity rather than claiming
that a small transition can losslessly regenerate arbitrary model weights.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
from pathlib import Path
from typing import Any

import numpy as np

SCHEMA = "neurocore.sequential_parameter_generator.v1"


class SequentialParameterGeneratorError(ValueError):
    """Invalid sequence, model, or mapped tensor."""


def _canonical_json(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True,
        separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _rmse(prediction: np.ndarray, target: np.ndarray) -> float:
    diff = np.asarray(prediction, dtype=np.float64) - np.asarray(target, dtype=np.float64)
    return float(np.sqrt(np.mean(diff * diff)))


def _normalized_rmse(prediction: np.ndarray, target: np.ndarray) -> float:
    scale = float(np.std(np.asarray(target, dtype=np.float64)))
    return _rmse(prediction, target) / max(scale, 1e-12)


def _float32_sha(values: np.ndarray) -> str:
    return _sha(np.asarray(values, dtype="<f4").tobytes(order="C"))


def fit_transition(
    values: list[float] | np.ndarray,
    *,
    block_size: int = 32,
    train_fraction: float = 0.70,
    ridge: float = 1e-6,
    tensor_name: str = "unidentified_tensor",
    tensor_shape: list[int] | tuple[int, ...] | None = None,
    source_map_sha256: str | None = None,
    source_fidelity: str = "unverified",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fit an affine next-block transition and score open-loop generation."""
    flat = np.asarray(values, dtype=np.float64).reshape(-1)
    if flat.size < block_size * 8:
        raise SequentialParameterGeneratorError("sequence must contain at least eight blocks")
    if type(block_size) is not int or block_size < 1 or flat.size % block_size:
        raise SequentialParameterGeneratorError("block_size must divide the tensor value count")
    if not np.isfinite(flat).all():
        raise SequentialParameterGeneratorError("sequence contains non-finite values")
    if not 0.50 <= train_fraction < 0.95:
        raise SequentialParameterGeneratorError("train_fraction must be in [0.50, 0.95)")
    if not math.isfinite(ridge) or ridge < 0:
        raise SequentialParameterGeneratorError("ridge must be finite and non-negative")

    blocks = flat.reshape(-1, block_size)
    block_count = int(blocks.shape[0])
    split = int(block_count * train_fraction)
    split = max(4, min(block_count - 2, split))
    x_train = blocks[:split - 1]
    y_train = blocks[1:split]

    x_mean = x_train.mean(axis=0)
    y_mean = y_train.mean(axis=0)
    x_scale = x_train.std(axis=0)
    y_scale = y_train.std(axis=0)
    x_scale = np.where(x_scale > 1e-10, x_scale, 1.0)
    y_scale = np.where(y_scale > 1e-10, y_scale, 1.0)

    x_norm = (x_train - x_mean) / x_scale
    y_norm = (y_train - y_mean) / y_scale
    design = np.concatenate(
        [x_norm, np.ones((x_norm.shape[0], 1), dtype=np.float64)], axis=1
    )
    gram = design.T @ design
    penalty = np.eye(gram.shape[0], dtype=np.float64) * ridge
    penalty[-1, -1] = 0.0
    try:
        coefficients = np.linalg.solve(gram + penalty, design.T @ y_norm)
    except np.linalg.LinAlgError as exc:
        raise SequentialParameterGeneratorError("transition fit is singular") from exc

    def predict(previous: np.ndarray) -> np.ndarray:
        normalized = (np.asarray(previous, dtype=np.float64) - x_mean) / x_scale
        row = np.concatenate([normalized, np.ones(1, dtype=np.float64)])
        result = (row @ coefficients) * y_scale + y_mean
        if not np.isfinite(result).all():
            raise SequentialParameterGeneratorError("transition produced non-finite values")
        return result

    # Teacher-forced validation: each prediction receives the true previous block.
    validation_prediction = np.stack(
        [predict(blocks[index - 1]) for index in range(split, block_count)]
    )
    validation_target = blocks[split:]
    teacher_rmse = _rmse(validation_prediction, validation_target)
    teacher_nrmse = _normalized_rmse(validation_prediction, validation_target)

    # Open-loop rollout: only block zero is seeded; all later blocks are generated.
    generated = np.empty_like(blocks)
    generated[0] = blocks[0]
    for index in range(1, block_count):
        generated[index] = predict(generated[index - 1])
    rollout_rmse = _rmse(generated[1:], blocks[1:])
    rollout_nrmse = _normalized_rmse(generated[1:], blocks[1:])
    heldout_rollout_rmse = _rmse(generated[split:], blocks[split:])
    heldout_rollout_nrmse = _normalized_rmse(generated[split:], blocks[split:])

    # Mean-next-block baseline is a simple non-sequential reference.
    baseline = np.repeat(y_mean.reshape(1, -1), block_count - split, axis=0)
    baseline_rmse = _rmse(baseline, validation_target)
    baseline_nrmse = _normalized_rmse(baseline, validation_target)
    predictive_gain = (
        (baseline_nrmse - teacher_nrmse) / baseline_nrmse
        if baseline_nrmse > 1e-12 else 0.0
    )

    if heldout_rollout_nrmse <= 0.25 and predictive_gain >= 0.15:
        quality_gate = "PASS_USEFUL_SEQUENTIAL_GENERATION"
    elif predictive_gain > 0.0:
        quality_gate = "WEAK_POSITIVE_TEACHER_FORCED_GAIN"
    else:
        quality_gate = "NO_MEASURABLE_PREDICTIVE_GAIN"

    shape = list(tensor_shape) if tensor_shape is not None else [int(flat.size)]
    if math.prod(shape) != int(flat.size):
        raise SequentialParameterGeneratorError("tensor_shape does not match value count")

    model: dict[str, Any] = {
        "schema": SCHEMA,
        "generator_type": "affine_autoregressive_next_block_v1",
        "tensor_name": str(tensor_name),
        "tensor_shape": shape,
        "total_values": int(flat.size),
        "block_size": block_size,
        "block_count": block_count,
        "seed_block": blocks[0].tolist(),
        "x_mean": x_mean.tolist(),
        "x_scale": x_scale.tolist(),
        "y_mean": y_mean.tolist(),
        "y_scale": y_scale.tolist(),
        "transition_coefficients": coefficients.tolist(),
        "train_fraction": float(train_fraction),
        "ridge": float(ridge),
        "training_pair_count": int(x_train.shape[0]),
        "source_map_sha256": source_map_sha256,
        "source_fidelity": str(source_fidelity),
        "inference_dependencies": ["serialized_transition_model_only"],
        "requires_source_map_at_inference": False,
        "requires_original_checkpoint_at_inference": False,
        "requires_network_at_inference": False,
    }
    model["model_sha256"] = _sha(_canonical_json(model))

    report = {
        "schema": "neurocore.sequential_parameter_generator.benchmark.v1",
        "status": "PASS_SEQUENTIAL_GENERATOR_FIT_AND_ROLLOUT",
        "tensor_name": str(tensor_name),
        "tensor_shape": shape,
        "block_size": block_size,
        "block_count": block_count,
        "training_pair_count": int(x_train.shape[0]),
        "validation_block_count": int(block_count - split),
        "seed_blocks_stored": 1,
        "generated_blocks": int(block_count - 1),
        "teacher_forced_validation_rmse": teacher_rmse,
        "teacher_forced_validation_nrmse": teacher_nrmse,
        "open_loop_rollout_rmse": rollout_rmse,
        "open_loop_rollout_nrmse": rollout_nrmse,
        "heldout_open_loop_rollout_rmse": heldout_rollout_rmse,
        "heldout_open_loop_rollout_nrmse": heldout_rollout_nrmse,
        "mean_baseline_validation_rmse": baseline_rmse,
        "mean_baseline_validation_nrmse": baseline_nrmse,
        "teacher_forced_predictive_gain_vs_mean_baseline": predictive_gain,
        "quality_gate": quality_gate,
        "generated_output_sha256": _float32_sha(generated.reshape(-1)),
        "source_value_count": int(flat.size),
        "source_fp32_bytes": int(flat.size * 4),
        "model_json_bytes": len(_canonical_json(model)),
        "model_to_source_fp32_ratio": len(_canonical_json(model)) / max(1, int(flat.size * 4)),
        "seed_policy": "first parameter block only",
        "rollout_policy": "each generated block conditions the next block",
        "residual_stream_used": False,
        "periodic_anchor_used": False,
        "network_calls_during_fit_or_generation": 0,
        "requires_source_map_at_inference": False,
        "requires_original_checkpoint_at_inference": False,
        "decoded_weights_written_to_disk": False,
        "source_fidelity": str(source_fidelity),
        "limitations": [
            "This is an affine next-block prototype, not a trained full-scale neural generator.",
            "Open-loop error can compound because every generated block conditions the next.",
            "A successful execution test does not imply useful or lossless weight reconstruction.",
            "The source tensor values were reconstructed from the NCBAF3 map and may already be approximate.",
        ],
    }
    return model, report


def generate_from_model(model: dict[str, Any]) -> np.ndarray:
    """Generate an entire tensor using only a serialized transition model."""
    if model.get("schema") != SCHEMA or model.get("generator_type") != "affine_autoregressive_next_block_v1":
        raise SequentialParameterGeneratorError("unsupported sequential parameter model")
    unsigned = dict(model)
    recorded = unsigned.pop("model_sha256", None)
    if recorded != _sha(_canonical_json(unsigned)):
        raise SequentialParameterGeneratorError("sequential model SHA-256 mismatch")
    block_size = int(model["block_size"])
    block_count = int(model["block_count"])
    if block_size < 1 or block_count < 2:
        raise SequentialParameterGeneratorError("invalid generated sequence dimensions")
    x_mean = np.asarray(model["x_mean"], dtype=np.float64)
    x_scale = np.asarray(model["x_scale"], dtype=np.float64)
    y_mean = np.asarray(model["y_mean"], dtype=np.float64)
    y_scale = np.asarray(model["y_scale"], dtype=np.float64)
    coefficients = np.asarray(model["transition_coefficients"], dtype=np.float64)
    previous = np.asarray(model["seed_block"], dtype=np.float64)
    if any(x.shape != (block_size,) for x in (x_mean, x_scale, y_mean, y_scale, previous)):
        raise SequentialParameterGeneratorError("model vector dimensions do not match block_size")
    if coefficients.shape != (block_size + 1, block_size):
        raise SequentialParameterGeneratorError("transition coefficient dimensions are invalid")

    generated = np.empty((block_count, block_size), dtype=np.float64)
    generated[0] = previous
    for index in range(1, block_count):
        normalized = (previous - x_mean) / x_scale
        row = np.concatenate([normalized, np.ones(1, dtype=np.float64)])
        previous = (row @ coefficients) * y_scale + y_mean
        if not np.isfinite(previous).all():
            raise SequentialParameterGeneratorError("generated sequence became non-finite")
        generated[index] = previous
    shape = [int(value) for value in model["tensor_shape"]]
    if math.prod(shape) != block_count * block_size:
        raise SequentialParameterGeneratorError("model output shape does not match sequence length")
    return generated.reshape(shape).astype(np.float32)


def benchmark_from_map(
    archive_path: Path,
    manifest_path: Path,
    report_path: Path,
    model_path: Path,
    benchmark_path: Path,
    *,
    layer: int,
    expert: int,
    projection: str = "w1",
    block_size: int = 32,
    train_fraction: float = 0.70,
) -> dict[str, Any]:
    """Train and score on one tensor reconstructed from an NCBAF3 map."""
    from neurocore_internal_weight_generator import InternalWeightGenerator
    from neurocore_offline_atom_tensor_runtime import OfflineAtomTensorRuntime

    map_report = json.loads(Path(report_path).read_text(encoding="utf-8"))
    records = map_report.get("mapped_tensors", {})
    matches = [
        (name, record) for name, record in records.items()
        if record.get("layer") == layer
        and record.get("expert") == expert
        and record.get("projection") == projection
    ]
    if len(matches) != 1:
        raise SequentialParameterGeneratorError(
            f"expected exactly one mapped {projection} tensor for layer {layer} expert {expert}; found {len(matches)}"
        )
    tensor_name, metadata = matches[0]
    generator = InternalWeightGenerator(archive_path, manifest_path, cache_bytes=32 * 1024 * 1024)
    runtime = OfflineAtomTensorRuntime(generator)
    shape = runtime.tensor_shape(tensor_name)
    values = runtime.native_tensor_values(tensor_name)
    if math.prod(shape) != len(values):
        raise SequentialParameterGeneratorError("mapped tensor shape/value count mismatch")
    manifest = generator.manifest
    model, report = fit_transition(
        values,
        block_size=block_size,
        train_fraction=train_fraction,
        tensor_name=tensor_name,
        tensor_shape=shape,
        source_map_sha256=str(manifest.get("archive_sha256", "")),
        source_fidelity=str(manifest.get("reconstruction_fidelity", "unverified")),
    )
    generated = generate_from_model(model)
    model_path = Path(model_path)
    benchmark_path = Path(benchmark_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    benchmark_path.parent.mkdir(parents=True, exist_ok=True)
    model_bytes = _canonical_json(model) + b"\n"
    model_path.write_bytes(model_bytes)
    report.update({
        "status": "PASS_SEQUENTIAL_GENERATOR_FIT_AND_ROLLOUT",
        "source_model": map_report.get("source_model"),
        "source_revision": map_report.get("source_revision"),
        "source_map_tensor_shape": shape,
        "source_map_tensor_sampled_row_start": metadata.get("sampled_row_start"),
        "source_map_tensor_sampled_rows": metadata.get("sampled_rows"),
        "source_map_reconstruction_rmse": map_report.get("reconstruction_metrics", {}).get("rmse"),
        "model_file_bytes": len(model_bytes),
        "model_file_sha256": _sha(model_bytes),
        "generated_tensor_shape": list(generated.shape),
        "generated_tensor_sha256": _float32_sha(generated.reshape(-1)),
        "source_map_tensor_sha256": _float32_sha(np.asarray(values, dtype=np.float32)),
        "runtime_stats": runtime.stats(),
    })
    benchmark_path.write_bytes(_canonical_json(report) + b"\n")
    return report


def generate_model_only(model_path: Path, output_report: Path) -> dict[str, Any]:
    """Generate without a map/checkpoint and write only a compact proof report."""
    model = json.loads(Path(model_path).read_text(encoding="utf-8"))
    generated = generate_from_model(model)
    report = {
        "schema": "neurocore.sequential_parameter_generator.runtime_proof.v1",
        "status": "PASS_SEQUENTIAL_GENERATION_FROM_MODEL_ONLY",
        "tensor_name": model["tensor_name"],
        "tensor_shape": list(generated.shape),
        "generated_value_count": int(generated.size),
        "generated_tensor_sha256": _float32_sha(generated.reshape(-1)),
        "model_sha256": model["model_sha256"],
        "network_calls": 0,
        "source_map_required": False,
        "original_checkpoint_required": False,
        "source_samples_required": False,
        "decoded_weights_written_to_disk": False,
        "generator_parameters": "serialized_transition_model_and_first_block_seed",
    }
    output_report = Path(output_report)
    output_report.parent.mkdir(parents=True, exist_ok=True)
    output_report.write_bytes(_canonical_json(report) + b"\n")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    bench = sub.add_parser("benchmark")
    bench.add_argument("--archive", type=Path, required=True)
    bench.add_argument("--manifest", type=Path, required=True)
    bench.add_argument("--report", type=Path, required=True)
    bench.add_argument("--model-out", type=Path, required=True)
    bench.add_argument("--benchmark-out", type=Path, required=True)
    bench.add_argument("--layer", type=int, default=1)
    bench.add_argument("--expert", type=int, default=767)
    bench.add_argument("--projection", choices=["w1", "w2", "w3"], default="w1")
    bench.add_argument("--block-size", type=int, default=32)
    bench.add_argument("--train-fraction", type=float, default=0.70)
    runtime = sub.add_parser("generate")
    runtime.add_argument("--model", type=Path, required=True)
    runtime.add_argument("--output-report", type=Path, required=True)
    args = parser.parse_args()

    if args.command == "benchmark":
        result = benchmark_from_map(
            args.archive, args.manifest, args.report, args.model_out,
            args.benchmark_out, layer=args.layer, expert=args.expert,
            projection=args.projection, block_size=args.block_size,
            train_fraction=args.train_fraction,
        )
    else:
        result = generate_model_only(args.model, args.output_report)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
