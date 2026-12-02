"""NeuroCore-owned post-training ternary backbone conversion and CPU reference ops.

Format:
- signed ternary symbols {-1, 0, +1}
- two-bit little-endian packing, four symbols per byte
- one FP32 scale per output row for linear weights
- non-target tensors remain at their source dtype

The CPU operator is a portable correctness/reference kernel. It avoids expanding
the complete weight matrix, but is not yet a SIMD/AVX performance kernel.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any

import torch
from torch import nn

TERNARY_FORMAT_VERSION = 1
TERNARY_OPERATOR_VERSION = "neurocore_ternary_cpu_reference_v1"
TERNARY_SYMBOLS = (-1, 0, 1)
DEFAULT_THRESHOLD_RATIO = 0.7
EXPECTED_DHIR_PROJECTIONS = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)
_PACK_SHIFTS = torch.tensor([0, 2, 4, 6], dtype=torch.int64)
_DECODE_LUT = torch.tensor([-1, 0, 1, 0], dtype=torch.int8)


def _tensor_sha256(tensor: torch.Tensor) -> str:
    value = tensor.detach().to(device="cpu").contiguous()
    return hashlib.sha256(value.view(torch.uint8).numpy().tobytes()).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_ternary(codes: torch.Tensor) -> None:
    if not isinstance(codes, torch.Tensor):
        raise TypeError("ternary codes must be a torch.Tensor")
    if codes.ndim != 2:
        raise ValueError("ternary codes must be a 2-D [out_features, in_features] tensor")
    if codes.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64):
        raise TypeError("ternary codes must use an integer dtype")
    if not bool(torch.all((codes == -1) | (codes == 0) | (codes == 1))):
        raise ValueError("ternary codes may contain only -1, 0, and +1")


def pack_ternary(codes: torch.Tensor) -> torch.Tensor:
    """Pack a [rows, columns] {-1,0,+1} tensor into uint8, four symbols per byte."""
    _validate_ternary(codes)
    flat = codes.to(device="cpu", dtype=torch.int16).reshape(-1)
    encoded = torch.where(flat < 0, 0, torch.where(flat == 0, 1, 2)).to(torch.int64)
    padding = (-int(encoded.numel())) % 4
    if padding:
        encoded = torch.cat((encoded, torch.ones(padding, dtype=torch.int64)))
    groups = encoded.reshape(-1, 4)
    packed = (
        groups[:, 0]
        | (groups[:, 1] << 2)
        | (groups[:, 2] << 4)
        | (groups[:, 3] << 6)
    ).to(torch.uint8)
    return packed.contiguous()


def unpack_ternary(packed: torch.Tensor, shape: tuple[int, int]) -> torch.Tensor:
    """Unpack a packed ternary matrix. Reserved two-bit code 3 is rejected."""
    if not isinstance(packed, torch.Tensor) or packed.dtype != torch.uint8:
        raise TypeError("packed ternary data must be a uint8 tensor")
    if len(shape) != 2 or any(isinstance(x, bool) or int(x) < 1 for x in shape):
        raise ValueError("shape must contain two positive dimensions")
    rows, columns = int(shape[0]), int(shape[1])
    total = rows * columns
    expected_bytes = (total + 3) // 4
    if packed.numel() != expected_bytes:
        raise ValueError(f"packed byte count mismatch: {packed.numel()} != {expected_bytes}")
    values = packed.detach().to(device="cpu").reshape(-1).to(torch.int64)
    shifts = _PACK_SHIFTS
    encoded = ((values.unsqueeze(1) >> shifts.unsqueeze(0)) & 3).reshape(-1)[:total]
    if bool(torch.any(encoded == 3)):
        raise ValueError("packed ternary data contains reserved symbol code 3")
    decoded = _DECODE_LUT[encoded].to(torch.int8)
    return decoded.reshape(rows, columns)


def unpack_ternary_row(packed_row: torch.Tensor, columns: int) -> torch.Tensor:
    """Decode one packed row for the memory-bounded CPU operator."""
    if packed_row.dtype != torch.uint8 or packed_row.ndim != 1:
        raise TypeError("packed row must be a one-dimensional uint8 tensor")
    if columns < 1 or packed_row.numel() != (columns + 3) // 4:
        raise ValueError("packed row size does not match input feature count")
    values = packed_row.to(torch.int64)
    encoded = ((values.unsqueeze(1) >> _PACK_SHIFTS.unsqueeze(0)) & 3).reshape(-1)[:columns]
    if bool(torch.any(encoded == 3)):
        raise ValueError("packed ternary data contains reserved symbol code 3")
    return _DECODE_LUT[encoded].to(torch.int8)


def quantize_linear_weight(
    weight: torch.Tensor,
    threshold_ratio: float = DEFAULT_THRESHOLD_RATIO,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Post-training row-wise ternarization using threshold=ratio*mean(abs(row)).

    Scale is the mean absolute value of the retained elements in each output row.
    The returned packed tensor is 1-D uint8 and scales are FP32 [out_features].
    """
    if not isinstance(weight, torch.Tensor) or weight.ndim != 2:
        raise ValueError("linear weight must be a 2-D [out_features, in_features] tensor")
    if not weight.is_floating_point():
        raise TypeError("linear weight must be floating point")
    if not math.isfinite(float(threshold_ratio)) or not 0.0 <= float(threshold_ratio) <= 1.0:
        raise ValueError("threshold_ratio must be finite and between 0 and 1")
    source = weight.detach().to(device="cpu", dtype=torch.float32).contiguous()
    if not bool(torch.isfinite(source).all()):
        raise ValueError("linear weight contains non-finite values")
    magnitude = source.abs()
    thresholds = magnitude.mean(dim=1, keepdim=True) * float(threshold_ratio)
    active = magnitude > thresholds
    counts = active.sum(dim=1)
    sums = (magnitude * active).sum(dim=1)
    scales = torch.where(counts > 0, sums / counts.clamp_min(1), torch.zeros_like(sums))
    codes = torch.where(active, torch.sign(source), torch.zeros_like(source)).to(torch.int8)
    packed = pack_ternary(codes)
    kept = int(active.sum().item())
    total = int(source.numel())
    quantized = {
        "algorithm": "rowwise_mean_abs_threshold",
        "threshold_ratio": float(threshold_ratio),
        "scale_granularity": "per_output_row",
        "symbol_set": [-1, 0, 1],
        "packing": "2bit_lsb_first_4_values_per_byte",
        "total_weights": total,
        "nonzero_weights": kept,
        "nonzero_fraction": (kept / total) if total else 0.0,
        "source_weight_sha256": _tensor_sha256(weight),
    }
    return packed, scales.to(torch.float32).contiguous(), quantized


def ternary_linear_cpu(
    inputs: torch.Tensor,
    packed_weight: torch.Tensor,
    scales: torch.Tensor,
    out_features: int,
    in_features: int,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Memory-bounded CPU reference operator for packed ternary linear weights.

    Computes each output row as scale * (sum(positive inputs)-sum(negative inputs)).
    It never materializes the full dequantized matrix. This is a correctness
    kernel, not a claim of optimized CPU throughput.
    """
    if not isinstance(inputs, torch.Tensor) or inputs.ndim < 1:
        raise ValueError("inputs must be a tensor with at least one dimension")
    if inputs.device.type != "cpu":
        raise ValueError("NeuroCore ternary reference operator currently supports CPU tensors only")
    if inputs.shape[-1] != in_features:
        raise ValueError("input feature dimension does not match ternary weight")
    if packed_weight.dtype != torch.uint8 or packed_weight.shape != (out_features, (in_features + 3) // 4):
        raise ValueError("packed weight shape/dtype mismatch")
    if scales.shape != (out_features,) or not scales.is_floating_point():
        raise ValueError("scales must be a floating point [out_features] tensor")
    if not bool(torch.isfinite(scales).all()):
        raise ValueError("scales contain non-finite values")
    if bias is not None and (bias.shape != (out_features,) or not bool(torch.isfinite(bias).all())):
        raise ValueError("bias must be finite with shape [out_features]")

    original_shape = tuple(inputs.shape[:-1])
    flat = inputs.reshape(-1, in_features).to(torch.float32)
    scale32 = scales.to(device="cpu", dtype=torch.float32)
    output = torch.empty((flat.shape[0], out_features), dtype=torch.float32)
    for row_index in range(out_features):
        signed = unpack_ternary_row(packed_weight[row_index], in_features)
        positive = torch.nonzero(signed == 1, as_tuple=False).flatten()
        negative = torch.nonzero(signed == -1, as_tuple=False).flatten()
        accumulator = torch.zeros((flat.shape[0],), dtype=torch.float32)
        if positive.numel():
            accumulator += flat.index_select(1, positive).sum(dim=1)
        if negative.numel():
            accumulator -= flat.index_select(1, negative).sum(dim=1)
        output[:, row_index] = accumulator * scale32[row_index]
    if bias is not None:
        output += bias.detach().to(device="cpu", dtype=torch.float32)
    return output.reshape(*original_shape, out_features).to(dtype=inputs.dtype)


class NeuroCoreTernaryLinear(nn.Module):
    """Drop-in inference module storing packed ternary weights and row scales."""

    def __init__(self, in_features: int, out_features: int, has_bias: bool = False):
        super().__init__()
        if in_features < 1 or out_features < 1:
            raise ValueError("linear dimensions must be positive")
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.register_buffer(
            "packed_weight",
            torch.zeros((self.out_features, (self.in_features + 3) // 4), dtype=torch.uint8),
        )
        self.register_buffer("scales", torch.ones((self.out_features,), dtype=torch.float32))
        if has_bias:
            self.register_buffer("bias", torch.zeros((self.out_features,), dtype=torch.float32))
        else:
            self.register_buffer("bias", None)
        self.conversion_metadata: dict[str, Any] = {}

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        threshold_ratio: float = DEFAULT_THRESHOLD_RATIO,
    ) -> "NeuroCoreTernaryLinear":
        if not isinstance(linear, nn.Linear):
            raise TypeError("source module must be torch.nn.Linear")
        result = cls(linear.in_features, linear.out_features, linear.bias is not None)
        packed, scales, metadata = quantize_linear_weight(linear.weight, threshold_ratio)
        result.packed_weight.copy_(packed.reshape_as(result.packed_weight))
        result.scales.copy_(scales)
        if linear.bias is not None:
            result.bias.copy_(linear.bias.detach().to(device="cpu", dtype=torch.float32))
        result.conversion_metadata = metadata
        return result

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return ternary_linear_cpu(
            inputs,
            self.packed_weight,
            self.scales,
            self.out_features,
            self.in_features,
            self.bias,
        )

    def dequantize_weight(self, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """Diagnostic helper; do not use this full-matrix expansion for deployment."""
        codes = unpack_ternary(
            self.packed_weight.reshape(-1),
            (self.out_features, self.in_features),
        ).to(torch.float32)
        return (codes * self.scales[:, None]).to(dtype=dtype)


def _find_decoder_layers(backbone: nn.Module) -> tuple[str, nn.ModuleList | list | tuple]:
    for path in ("model.layers", "transformer.h", "gpt_neox.layers", "decoder.layers", "layers"):
        try:
            candidate = backbone.get_submodule(path)
        except (AttributeError, KeyError):
            continue
        if isinstance(candidate, (nn.ModuleList, list, tuple)) and candidate:
            if all(isinstance(layer, nn.Module) for layer in candidate):
                return path, candidate
    raise ValueError("could not locate Dhīr decoder block list")


def _get_parent_and_name(root: nn.Module, dotted_path: str) -> tuple[nn.Module, str]:
    parts = dotted_path.split(".")
    if not parts or any(not part for part in parts):
        raise ValueError("invalid module path")
    parent = root.get_submodule(".".join(parts[:-1])) if len(parts) > 1 else root
    return parent, parts[-1]


def _replace_submodule(root: nn.Module, dotted_path: str, replacement: nn.Module) -> None:
    parent, name = _get_parent_and_name(root, dotted_path)
    if name.isdigit() and isinstance(parent, (nn.ModuleList, nn.Sequential)):
        parent[int(name)] = replacement
    elif isinstance(parent, (nn.ModuleList, nn.Sequential)):
        raise ValueError("numeric parent requires a numeric module index")
    else:
        setattr(parent, name, replacement)


def _target_linear_paths(backbone: nn.Module, allow_ternary: bool = False) -> tuple[str, list[tuple[str, nn.Module]]]:
    layers_path, layers = _find_decoder_layers(backbone)
    if len(layers) != 28:
        raise ValueError(f"expected 28 Dhīr decoder layers, found {len(layers)}")
    config = getattr(backbone, "config", None)
    configured_layers = getattr(config, "num_hidden_layers", 28)
    if int(configured_layers) != 28:
        raise ValueError(f"Dhīr config reports {configured_layers} decoder layers, expected 28")
    targets: list[tuple[str, nn.Linear]] = []
    for layer_index, layer in enumerate(layers):
        for suffix in EXPECTED_DHIR_PROJECTIONS:
            try:
                module = layer.get_submodule(suffix)
            except (AttributeError, KeyError):
                raise ValueError(f"missing required Dhīr linear projection: layer {layer_index} {suffix}")
            allowed = (nn.Linear, NeuroCoreTernaryLinear) if allow_ternary else (nn.Linear,)
            if not isinstance(module, allowed):
                raise TypeError(f"Dhīr projection has unsupported type: layer {layer_index} {suffix}")
            full_path = f"{layers_path}.{layer_index}.{suffix}"
            targets.append((full_path, module))
    if len(targets) != 28 * len(EXPECTED_DHIR_PROJECTIONS):
        raise RuntimeError("unexpected Dhīr projection mapping count")
    return layers_path, targets


def convert_dhir_backbone_to_ternary_(
    backbone: nn.Module,
    threshold_ratio: float = DEFAULT_THRESHOLD_RATIO,
) -> dict[str, Any]:
    """Replace exactly the seven attention/MLP projections in each Dhīr layer.

    Embeddings, tied LM head, norms, and other non-target tensors remain at
    their original dtype. Conversion runs on CPU and mutates the supplied model.
    """
    if not isinstance(backbone, nn.Module):
        raise TypeError("backbone must be a torch.nn.Module")
    if any(parameter.device.type != "cpu" for parameter in backbone.parameters()):
        raise ValueError("move the Dhīr backbone to CPU before ternary conversion")
    layers_path, targets = _target_linear_paths(backbone)
    entries = []
    for path, linear in targets:
        source_hash = _tensor_sha256(linear.weight)
        converted = NeuroCoreTernaryLinear.from_linear(linear, threshold_ratio)
        metadata = dict(converted.conversion_metadata)
        metadata["source_weight_sha256"] = source_hash
        _replace_submodule(backbone, path, converted)
        entries.append({
            "module_path": path,
            "in_features": converted.in_features,
            "out_features": converted.out_features,
            "has_bias": converted.bias is not None,
            "source_weight_sha256": source_hash,
            "quantization": metadata,
        })
    return {
        "decoder_layers_path": layers_path,
        "decoder_layers": 28,
        "converted_linear_count": len(entries),
        "expected_linear_count": 28 * len(EXPECTED_DHIR_PROJECTIONS),
        "threshold_ratio": float(threshold_ratio),
        "entries": entries,
    }


def save_ternary_checkpoint(
    backbone: nn.Module,
    directory: str | os.PathLike[str],
    *,
    source_model_id: str,
    source_revision: str,
    tokenizer: Any | None = None,
    conversion_report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write a complete ternary backbone state plus manifest and optional tokenizer."""
    if not source_model_id or len(source_revision) != 40:
        raise ValueError("source model id and immutable 40-character revision are required")
    _, targets = _target_linear_paths(backbone, allow_ternary=True)
    non_ternary = [path for path, module in targets if not isinstance(module, NeuroCoreTernaryLinear)]
    if non_ternary:
        raise ValueError("backbone still has unconverted Dhīr projections; convert before saving")
    report = conversion_report or {}
    entries = report.get("entries")
    if not entries:
        entries = []
        for path, module in targets:
            assert isinstance(module, NeuroCoreTernaryLinear)
            entries.append({
                "module_path": path,
                "in_features": module.in_features,
                "out_features": module.out_features,
                "has_bias": module.bias is not None,
                "quantization": dict(module.conversion_metadata),
            })
    if len(entries) != len(targets):
        raise ValueError("conversion report does not cover all eligible Dhīr projections")

    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    state = {
        key: value.detach().to(device="cpu").contiguous()
        for key, value in backbone.state_dict().items()
    }
    state_path = root / "ternary_backbone_state.pt"
    fd, temporary_name = tempfile.mkstemp(prefix="ternary-state-", suffix=".pt", dir=root)
    os.close(fd)
    temporary_path = Path(temporary_name)
    try:
        torch.save(state, temporary_path)
        os.replace(temporary_path, state_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()

    config_path = root / "config"
    if hasattr(getattr(backbone, "config", None), "save_pretrained"):
        backbone.config.save_pretrained(str(config_path))
    tokenizer_files: list[dict[str, str]] = []
    if tokenizer is not None:
        tokenizer_path = root / "tokenizer"
        tokenizer_path.mkdir(parents=True, exist_ok=True)
        tokenizer.save_pretrained(str(tokenizer_path))
        for item in sorted(tokenizer_path.rglob("*")):
            if item.is_file():
                tokenizer_files.append({
                    "path": str(item.relative_to(root)),
                    "sha256": _file_sha256(item),
                })

    config = getattr(backbone, "config", None)
    manifest = {
        "format": "neurocore_ternary_backbone",
        "format_version": TERNARY_FORMAT_VERSION,
        "package_status": (
            "BACKBONE_AND_TOKENIZER_COMPLETE" if tokenizer is not None
            else "BACKBONE_COMPLETE_TOKENIZER_NOT_INCLUDED"
        ),
        "source_model_id": source_model_id,
        "source_revision": source_revision,
        "source_config": {
            key: getattr(config, key)
            for key in ("model_type", "vocab_size", "hidden_size", "num_hidden_layers",
                        "num_attention_heads", "num_key_value_heads", "tie_word_embeddings")
            if config is not None and hasattr(config, key)
        },
        "weight_representation": {
            "symbols": [-1, 0, 1],
            "bits_per_symbol": 2,
            "values_per_byte": 4,
            "packing": "2bit_lsb_first_four_values_per_byte",
            "scale_dtype": "float32",
            "scale_granularity": "per_output_row",
            "non_target_tensors": "preserved_at_source_dtype",
        },
        "conversion_algorithm": {
            "name": "rowwise_mean_abs_threshold",
            "threshold_ratio": float(report.get("threshold_ratio", DEFAULT_THRESHOLD_RATIO)),
            "scale": "mean_absolute_value_of_retained_weights_per_output_row",
        },
        "cpu_operator": TERNARY_OPERATOR_VERSION,
        "decoder_layers_path": report.get("decoder_layers_path"),
        "decoder_layers": 28,
        "converted_linear_count": len(entries),
        "converted_modules": entries,
        "state_file": state_path.name,
        "state_sha256": _file_sha256(state_path),
        "state_tensor_count": len(state),
        "tokenizer_files": tokenizer_files,
        "tokenizer_included": tokenizer is not None,
        "training_performed": False,
        "full_model_pretraining_performed": False,
    }
    manifest_path = root / "manifest.json"
    temporary_manifest = manifest_path.with_suffix(".json.tmp")
    temporary_manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    os.replace(temporary_manifest, manifest_path)
    return manifest


def load_ternary_checkpoint(
    backbone: nn.Module,
    directory: str | os.PathLike[str],
    *,
    expected_source_model_id: str | None = None,
    expected_source_revision: str | None = None,
) -> dict[str, Any]:
    """Rebuild ternary modules, verify provenance/hash, and strictly load all tensors."""
    root = Path(directory)
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError("ternary checkpoint manifest.json is missing")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("format") != "neurocore_ternary_backbone" or manifest.get("format_version") != TERNARY_FORMAT_VERSION:
        raise ValueError("unsupported NeuroCore ternary checkpoint format")
    if expected_source_model_id and manifest.get("source_model_id") != expected_source_model_id:
        raise ValueError("ternary checkpoint source model id mismatch")
    if expected_source_revision and manifest.get("source_revision") != expected_source_revision:
        raise ValueError("ternary checkpoint source revision mismatch")
    state_path = root / manifest["state_file"]
    if not state_path.is_file() or _file_sha256(state_path) != manifest.get("state_sha256"):
        raise ValueError("ternary checkpoint state file is missing or has a SHA-256 mismatch")

    _, targets = _target_linear_paths(backbone, allow_ternary=True)
    entry_by_path = {item["module_path"]: item for item in manifest.get("converted_modules", [])}
    target_paths = {path for path, _ in targets}
    if set(entry_by_path) != target_paths:
        raise ValueError("ternary manifest projection coverage does not match Dhīr topology")
    for path, module in targets:
        entry = entry_by_path[path]
        if int(entry["in_features"]) != int(module.in_features) or int(entry["out_features"]) != int(module.out_features):
            raise ValueError("ternary manifest tensor shape mismatch: " + path)
        if bool(entry["has_bias"]) != (module.bias is not None):
            raise ValueError("ternary manifest bias mismatch: " + path)
        replacement = NeuroCoreTernaryLinear(
            int(entry["in_features"]), int(entry["out_features"]), bool(entry["has_bias"])
        )
        _replace_submodule(backbone, path, replacement)

    try:
        state = torch.load(state_path, map_location="cpu", weights_only=True)
    except TypeError:
        state = torch.load(state_path, map_location="cpu")
    if not isinstance(state, dict) or not all(isinstance(value, torch.Tensor) for value in state.values()):
        raise ValueError("ternary checkpoint state must be a tensor-only state_dict")
    backbone.load_state_dict(state, strict=True)
    return manifest
