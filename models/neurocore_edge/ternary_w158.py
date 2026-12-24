"""Portable W1.58 ternary packing for the Dhīr-2B NeuroCore backbone.

Weights are represented as five ternary values per byte (1.6 raw bits/value).
Per-output-row groups carry FP16 scales. The checkpoint stores packed trits;
Linear modules lazily expand matrices to the source compute dtype on first use.
This portable implementation is not a fused native INT8-activation CPU/NPU kernel.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

PACK_FORMAT = "neurocore-w158-r8-trit5-v2"
DEFAULT_GROUP_SIZE = 256
DEFAULT_THRESHOLD_FACTOR = 0.70
TRIT_POWERS = (1, 3, 9, 27, 81)


def _pack_trits_2d(trits: torch.Tensor) -> torch.Tensor:
    """Pack an int8 {-1,0,+1} matrix with five trits per uint8."""
    if trits.ndim != 2:
        raise ValueError("trits must be a rank-2 matrix")
    if trits.numel() and not bool(((trits >= -1) & (trits <= 1)).all()):
        raise ValueError("ternary values must be in {-1,0,+1}")
    rows, cols = trits.shape
    pad = (-cols) % 5
    if pad:
        trits = F.pad(trits, (0, pad), value=0)
    digits = trits.to(torch.int16) + 1
    powers = torch.tensor(TRIT_POWERS, dtype=torch.int16, device=digits.device)
    codes = (digits.reshape(rows, -1, 5) * powers).sum(dim=-1)
    return codes.to(torch.uint8)


def _unpack_trits_2d(packed: torch.Tensor, columns: int) -> torch.Tensor:
    """Inverse of _pack_trits_2d."""
    if packed.ndim != 2 or packed.dtype != torch.uint8:
        raise ValueError("packed trits must be a rank-2 uint8 matrix")
    powers = torch.tensor(TRIT_POWERS, dtype=torch.int64, device=packed.device)
    digits = torch.remainder(packed.to(torch.int64).unsqueeze(-1) // powers, 3)
    trits = (digits - 1).reshape(packed.shape[0], -1)
    if columns < 0 or columns > trits.shape[1]:
        raise ValueError("invalid original column count")
    return trits[:, :columns].to(torch.int8)


class PackedTernaryWeight(nn.Module):
    """Ternary base (5 trits/byte) plus an 8-bit residual correction.

    This hybrid representation is not a pure 1.58-bit checkpoint. The int8
    residual recovers most information discarded by ternarization; a per-row,
    per-group FP16 residual scale keeps the correction compact.
    """

    def __init__(self, packed: torch.Tensor, scales: torch.Tensor,
                 shape: tuple[int, int], group_size: int = DEFAULT_GROUP_SIZE,
                 residuals: torch.Tensor | None = None,
                 residual_scales: torch.Tensor | None = None,
                 use_residuals: bool = True):
        super().__init__()
        rows, cols = int(shape[0]), int(shape[1])
        if rows < 1 or cols < 1 or group_size < 1:
            raise ValueError("invalid packed matrix dimensions")
        groups = math.ceil(cols / group_size)
        expected_packed_cols = math.ceil(group_size / 5)
        if packed.shape != (rows, groups, expected_packed_cols) or packed.dtype != torch.uint8:
            raise ValueError("packed matrix shape/dtype mismatch")
        if scales.shape != (rows, groups) or scales.dtype != torch.float16:
            raise ValueError("scale matrix shape/dtype mismatch")
        if use_residuals:
            if residuals is None:
                residuals = torch.zeros((rows, cols), dtype=torch.int8, device=packed.device)
            if residual_scales is None:
                residual_scales = torch.ones((rows, groups), dtype=torch.float16, device=packed.device)
            if residuals.shape != (rows, cols) or residuals.dtype != torch.int8:
                raise ValueError("int8 residual matrix shape/dtype mismatch")
            if residual_scales.shape != (rows, groups) or residual_scales.dtype != torch.float16:
                raise ValueError("residual scale matrix shape/dtype mismatch")
            residuals = residuals.contiguous()
            residual_scales = residual_scales.contiguous()
        elif residuals is not None or residual_scales is not None:
            raise ValueError("pure ternary mode must not contain residual tensors")
        self.register_buffer("packed", packed.contiguous())
        self.register_buffer("scales", scales.contiguous())
        self.register_buffer("residuals", residuals)
        self.register_buffer("residual_scales", residual_scales)
        self.rows = rows
        self.cols = cols
        self.group_size = int(group_size)
        self.use_residuals = bool(use_residuals)

    @classmethod
    def empty(cls, shape: tuple[int, int], group_size: int = DEFAULT_GROUP_SIZE,
              device: str | torch.device = "cpu",
              use_residuals: bool = True) -> "PackedTernaryWeight":
        rows, cols = map(int, shape)
        groups = math.ceil(cols / group_size)
        packed = torch.zeros((rows, groups, math.ceil(group_size / 5)), dtype=torch.uint8, device=device)
        scales = torch.ones((rows, groups), dtype=torch.float16, device=device)
        residuals = torch.zeros((rows, cols), dtype=torch.int8, device=device) if use_residuals else None
        residual_scales = torch.ones((rows, groups), dtype=torch.float16, device=device) if use_residuals else None
        return cls(packed, scales, (rows, cols), group_size, residuals, residual_scales, use_residuals)

    @classmethod
    def from_tensor(cls, weight: torch.Tensor, *, group_size: int = DEFAULT_GROUP_SIZE,
                    threshold_factor: float = DEFAULT_THRESHOLD_FACTOR,
                    row_chunk: int = 256,
                    use_residuals: bool = True) -> "PackedTernaryWeight":
        if weight.ndim != 2:
            raise ValueError(f"only 2-D matrices can be ternarized, got {tuple(weight.shape)}")
        if group_size < 5 or row_chunk < 1 or not 0.0 <= threshold_factor < 2.0:
            raise ValueError("invalid quantization settings")
        source = weight.detach().to(device="cpu")
        rows, cols = map(int, source.shape)
        groups = math.ceil(cols / group_size)
        bytes_per_group = math.ceil(group_size / 5)
        packed = torch.empty((rows, groups, bytes_per_group), dtype=torch.uint8)
        scales = torch.empty((rows, groups), dtype=torch.float16)
        residuals = torch.empty((rows, cols), dtype=torch.int8) if use_residuals else None
        residual_scales = torch.empty((rows, groups), dtype=torch.float16) if use_residuals else None
        for r0 in range(0, rows, row_chunk):
            r1 = min(rows, r0 + row_chunk)
            block_rows = source[r0:r1]
            for group_id in range(groups):
                c0 = group_id * group_size
                c1 = min(cols, c0 + group_size)
                values = block_rows[:, c0:c1].to(torch.float32)
                absolute = values.abs()
                threshold = absolute.mean(dim=1, keepdim=True) * threshold_factor
                selected = absolute > threshold
                q = torch.where(selected, values.sign(), torch.zeros_like(values)).to(torch.int8)
                selected_count = selected.sum(dim=1).clamp_min(1)
                scale = (absolute * selected).sum(dim=1) / selected_count
                scale = torch.where(scale > 1e-8, scale, torch.ones_like(scale))
                scales[r0:r1, group_id] = scale.to(torch.float16)

                if use_residuals:
                    # Optional hybrid mode: retain the quantization error as int8.
                    base = q.to(torch.float32) * scale.unsqueeze(1)
                    error = values - base
                    residual_scale = error.abs().amax(dim=1).clamp_min(1e-8) / 127.0
                    residual_q = torch.round(error / residual_scale.unsqueeze(1)).clamp(-127, 127).to(torch.int8)
                    residuals[r0:r1, c0:c1] = residual_q
                    residual_scales[r0:r1, group_id] = residual_scale.to(torch.float16)

                q_fixed = torch.zeros((r1-r0, group_size), dtype=torch.int8)
                q_fixed[:, :c1-c0] = q
                packed[r0:r1, group_id] = _pack_trits_2d(q_fixed)
        return cls(packed, scales, (rows, cols), group_size, residuals, residual_scales, use_residuals)

    def unpack_rows(self, row_start: int, row_end: int, *,
                    dtype: torch.dtype = torch.bfloat16,
                    device: str | torch.device | None = None) -> torch.Tensor:
        """Unpack only a bounded output-row slice, avoiding a full dense cache."""
        if not (0 <= row_start < row_end <= self.rows):
            raise ValueError("invalid row slice")
        target = self.packed.device if device is None else torch.device(device)
        packed = self.packed[row_start:row_end].to(target)
        scales = self.scales[row_start:row_end].to(target, dtype=torch.float32)
        if self.use_residuals:
            residuals = self.residuals[row_start:row_end].to(target, dtype=torch.float32)
            residual_scales = self.residual_scales[row_start:row_end].to(target, dtype=torch.float32)
        _, groups, _ = packed.shape
        pieces = []
        for group_id in range(groups):
            q = _unpack_trits_2d(packed[:, group_id, :], self.group_size)
            c0 = group_id * self.group_size
            c1 = min(self.cols, c0 + self.group_size)
            base = q.to(torch.float32) * scales[:, group_id:group_id+1]
            if self.use_residuals:
                correction = residuals[:, c0:c1] * residual_scales[:, group_id:group_id+1]
                base = base[:, :c1-c0] + correction
            else:
                base = base[:, :c1-c0]
            pieces.append(base)
        return torch.cat(pieces, dim=1).to(dtype=dtype)

    def unpack(self, *, dtype: torch.dtype = torch.bfloat16,
               device: str | torch.device | None = None) -> torch.Tensor:
        return self.unpack_rows(0, self.rows, dtype=dtype, device=device)

    def lookup_rows(self, indices: torch.Tensor, *, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        target_device = indices.device
        local_indices = indices.reshape(-1).to(device=self.packed.device, dtype=torch.long)
        selected_packed = self.packed.index_select(0, local_indices)
        selected_scales = self.scales.index_select(0, local_indices).to(torch.float32)
        if self.use_residuals:
            selected_residuals = self.residuals.index_select(0, local_indices).to(torch.float32)
            selected_residual_scales = self.residual_scales.index_select(0, local_indices).to(torch.float32)
        _, groups, _ = selected_packed.shape
        pieces = []
        for group_id in range(groups):
            q = _unpack_trits_2d(selected_packed[:, group_id, :], self.group_size)
            c0 = group_id * self.group_size
            c1 = min(self.cols, c0 + self.group_size)
            base = q.to(torch.float32) * selected_scales[:, group_id:group_id+1]
            if self.use_residuals:
                correction = (
                    selected_residuals[:, c0:c1]
                    * selected_residual_scales[:, group_id:group_id+1]
                )
                base = base[:, :c1-c0] + correction
            else:
                base = base[:, :c1-c0]
            pieces.append(base)
        rows = torch.cat(pieces, dim=1).to(dtype=dtype)
        return rows.reshape(*indices.shape, self.cols).to(target_device)

    @property
    def parameter_count(self) -> int:
        return self.rows * self.cols

    @property
    def packed_bytes(self) -> int:
        return self.packed.numel()

    @property
    def scale_bytes(self) -> int:
        return self.scales.numel() * self.scales.element_size()

    @property
    def residual_bytes(self) -> int:
        return 0 if self.residuals is None else self.residuals.numel()

    @property
    def residual_scale_bytes(self) -> int:
        return 0 if self.residual_scales is None else self.residual_scales.numel() * self.residual_scales.element_size()

    @property
    def ternary_payload_bits_per_weight(self) -> float:
        return 8.0 * self.packed_bytes / max(1, self.parameter_count)

    @property
    def effective_bits_per_weight(self) -> float:
        total = self.packed_bytes + self.scale_bytes + self.residual_bytes + self.residual_scale_bytes
        return 8.0 * total / max(1, self.parameter_count)


class PackedTernaryLinear(nn.Module):
    def __init__(self, packed_weight: PackedTernaryWeight, bias: torch.Tensor | None = None,
                 output_dtype: torch.dtype = torch.bfloat16, output_chunk_rows: int = 128):
        super().__init__()
        if output_chunk_rows < 1:
            raise ValueError("output_chunk_rows must be positive")
        self.packed_weight = packed_weight
        self.in_features = packed_weight.cols
        self.out_features = packed_weight.rows
        self.output_dtype = output_dtype
        self.output_chunk_rows = int(output_chunk_rows)
        # Runtime-only cache: never registered as a buffer or serialized.
        self._cache_dense_weights = False
        self._cached_weight: torch.Tensor | None = None
        if bias is None:
            self.register_buffer("bias", None)
        else:
            self.register_buffer("bias", bias.detach().to("cpu").clone())

    @classmethod
    def from_linear(cls, module: nn.Linear, **kwargs) -> "PackedTernaryLinear":
        packed = PackedTernaryWeight.from_tensor(module.weight, **kwargs)
        return cls(packed, module.bias, module.weight.dtype)

    def enable_dense_cache(self, enabled: bool = True) -> None:
        """Enable/disable a runtime-only dense weight cache for repeated CPU inference.

        The cache trades RAM for speed, is not part of state_dict/checkpoints, and is
        rebuilt lazily in the input dtype/device on first use.
        """
        self._cache_dense_weights = bool(enabled)
        if not self._cache_dense_weights:
            self._cached_weight = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute in streaming mode, or reuse a runtime-only dense weight cache."""
        if self._cache_dense_weights:
            cached = self._cached_weight
            if (cached is None or cached.dtype != x.dtype or cached.device != x.device):
                cached = self.packed_weight.unpack(dtype=x.dtype, device=x.device)
                self._cached_weight = cached
            bias = None if self.bias is None else self.bias.to(
                device=x.device, dtype=x.dtype
            )
            return F.linear(x, cached, bias)

        outputs = []
        for row_start in range(0, self.out_features, self.output_chunk_rows):
            row_end = min(self.out_features, row_start + self.output_chunk_rows)
            weight = self.packed_weight.unpack_rows(
                row_start, row_end, dtype=x.dtype, device=x.device
            )
            bias = None if self.bias is None else self.bias[row_start:row_end].to(
                device=x.device, dtype=x.dtype
            )
            outputs.append(F.linear(x, weight, bias))
        return torch.cat(outputs, dim=-1)


class PackedTernaryEmbedding(nn.Module):
    def __init__(self, packed_weight: PackedTernaryWeight, padding_idx: int | None = None,
                 output_dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        self.packed_weight = packed_weight
        self.num_embeddings = packed_weight.rows
        self.embedding_dim = packed_weight.cols
        self.padding_idx = padding_idx
        self.output_dtype = output_dtype

    @classmethod
    def from_embedding(cls, module: nn.Embedding, **kwargs) -> "PackedTernaryEmbedding":
        packed = PackedTernaryWeight.from_tensor(module.weight, **kwargs)
        return cls(packed, module.padding_idx, module.weight.dtype)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.packed_weight.lookup_rows(input_ids, dtype=self.output_dtype)


def _get_parent(root: nn.Module, dotted_path: str) -> tuple[nn.Module, str]:
    parts = dotted_path.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    return parent, parts[-1]


def _replace_linear_children(module: nn.Module, prefix: str, *, group_size: int,
                             threshold_factor: float, row_chunk: int, use_residuals: bool,
                             specs: dict[str, dict[str, Any]], counters: dict[str, int]) -> None:
    for name, child in list(module.named_children()):
        path = f"{prefix}.{name}" if prefix else name
        if isinstance(child, (PackedTernaryLinear, PackedTernaryEmbedding)):
            continue
        if isinstance(child, nn.Linear):
            replacement = PackedTernaryLinear.from_linear(
                child, group_size=group_size, threshold_factor=threshold_factor,
                row_chunk=row_chunk, use_residuals=use_residuals
            )
            setattr(module, name, replacement)
            specs[path] = {"kind": "linear", "shape": list(child.weight.shape),
                           "group_size": group_size, "has_bias": child.bias is not None,
                           "output_dtype": str(child.weight.dtype), "use_residuals": use_residuals}
            counters["linear_modules"] += 1
            counters["matrix_parameters"] += child.weight.numel()
        elif isinstance(child, nn.Embedding):
            replacement = PackedTernaryEmbedding.from_embedding(
                child, group_size=group_size, threshold_factor=threshold_factor, row_chunk=row_chunk
            )
            setattr(module, name, replacement)
            specs[path] = {"kind": "embedding", "shape": list(child.weight.shape),
                           "group_size": group_size, "padding_idx": child.padding_idx,
                           "output_dtype": str(child.weight.dtype), "use_residuals": use_residuals}
            counters["embedding_modules"] += 1
            counters["matrix_parameters"] += child.weight.numel()
        else:
            _replace_linear_children(child, path, group_size=group_size,
                                     threshold_factor=threshold_factor, row_chunk=row_chunk,
                                     use_residuals=use_residuals, specs=specs, counters=counters)


def pack_neurocore_backbone(model: nn.Module, *, group_size: int = DEFAULT_GROUP_SIZE,
                            threshold_factor: float = DEFAULT_THRESHOLD_FACTOR,
                            row_chunk: int = 256,
                            use_residuals: bool = True) -> dict[str, Any]:
    """Replace Dhīr's tied embedding/head and all backbone Linear matrices in-place."""
    if not hasattr(model, "backbone"):
        raise TypeError("expected a Dhir2BNeuroCore wrapper with .backbone")
    backbone = model.backbone
    try:
        embedding = backbone.model.embed_tokens
        lm_head = backbone.lm_head
    except AttributeError as exc:
        raise ValueError("Dhīr backbone does not expose model.embed_tokens and lm_head") from exc
    if not isinstance(embedding, nn.Embedding) or not isinstance(lm_head, nn.Linear):
        raise TypeError("Dhīr embedding/head have already been packed or are unsupported")
    if embedding.weight.data_ptr() != lm_head.weight.data_ptr():
        raise ValueError("expected tied Dhīr embedding and LM head weights")

    specs: dict[str, dict[str, Any]] = {}
    counters = {"linear_modules": 0, "embedding_modules": 0, "matrix_parameters": 0}
    tied = PackedTernaryWeight.from_tensor(
        embedding.weight, group_size=group_size,
        threshold_factor=threshold_factor, row_chunk=row_chunk,
        use_residuals=use_residuals
    )
    backbone.model.embed_tokens = PackedTernaryEmbedding(tied, embedding.padding_idx, embedding.weight.dtype)
    backbone.lm_head = PackedTernaryLinear(tied, lm_head.bias, lm_head.weight.dtype)
    specs["model.embed_tokens"] = {
        "kind": "embedding", "shape": list(embedding.weight.shape),
        "group_size": group_size, "padding_idx": embedding.padding_idx,
        "output_dtype": str(embedding.weight.dtype), "weight_id": "tied_token_embedding",
        "use_residuals": use_residuals
    }
    specs["lm_head"] = {
        "kind": "linear", "shape": list(lm_head.weight.shape),
        "group_size": group_size, "has_bias": lm_head.bias is not None,
        "output_dtype": str(lm_head.weight.dtype), "weight_id": "tied_token_embedding",
        "use_residuals": use_residuals
    }
    counters["embedding_modules"] += 1
    counters["linear_modules"] += 1
    counters["matrix_parameters"] += embedding.weight.numel()

    _replace_linear_children(backbone, "", group_size=group_size,
                             threshold_factor=threshold_factor, row_chunk=row_chunk,
                             use_residuals=use_residuals, specs=specs, counters=counters)

    unique_matrices = {}
    for module in backbone.modules():
        if isinstance(module, (PackedTernaryLinear, PackedTernaryEmbedding)):
            unique_matrices[id(module.packed_weight)] = module.packed_weight
    packed_bytes = sum(x.packed_bytes for x in unique_matrices.values())
    scale_bytes = sum(x.scale_bytes for x in unique_matrices.values())
    residual_bytes = sum(x.residual_bytes for x in unique_matrices.values())
    residual_scale_bytes = sum(x.residual_scale_bytes for x in unique_matrices.values())
    matrix_parameters = sum(x.parameter_count for x in unique_matrices.values())
    return {
        "format": PACK_FORMAT,
        "group_size": group_size,
        "threshold_factor": threshold_factor,
        "residual_format": "signed-int8-per-row-group" if use_residuals else "none",
        "ternary_payload_bits_per_matrix_weight": 8.0 * packed_bytes / max(1, matrix_parameters),
        **counters,
        "unique_matrices": len(unique_matrices),
        "matrix_parameters_unique": matrix_parameters,
        "packed_weight_bytes": packed_bytes,
        "scale_bytes": scale_bytes,
        "residual_bytes": residual_bytes,
        "residual_scale_bytes": residual_scale_bytes,
        "effective_bits_per_matrix_weight": 8.0 * (
            packed_bytes + scale_bytes + residual_bytes + residual_scale_bytes
        ) / max(1, matrix_parameters),
        "module_specs": specs,
    }


def _build_empty_packed_matrix(shape: list[int] | tuple[int, int], group_size: int,
                               use_residuals: bool = True) -> PackedTernaryWeight:
    return PackedTernaryWeight.empty(
        (int(shape[0]), int(shape[1])), group_size=group_size,
        use_residuals=use_residuals
    )


def replace_backbone_with_empty_packed(backbone: nn.Module,
                                       module_specs: dict[str, dict[str, Any]]) -> None:
    """Recreate the packed module topology before loading a packed state_dict."""
    tied = None
    for path, spec in module_specs.items():
        parent, attr = _get_parent(backbone, path)
        kind = spec["kind"]
        if spec.get("weight_id") == "tied_token_embedding":
            if tied is None:
                tied = _build_empty_packed_matrix(
                    spec["shape"], int(spec["group_size"]),
                    bool(spec.get("use_residuals", True))
                )
            packed = tied
        else:
            packed = _build_empty_packed_matrix(
                spec["shape"], int(spec["group_size"]),
                bool(spec.get("use_residuals", True))
            )
        if kind == "embedding":
            dtype_text = spec.get("output_dtype", "torch.bfloat16")
            dtype_map = {"torch.bfloat16": torch.bfloat16, "torch.float16": torch.float16, "torch.float32": torch.float32}
            if dtype_text not in dtype_map:
                raise ValueError(f"unsupported embedding output dtype: {dtype_text}")
            replacement = PackedTernaryEmbedding(packed, spec.get("padding_idx"), dtype_map[dtype_text])
        elif kind == "linear":
            bias = torch.zeros(int(spec["shape"][0]), dtype=torch.bfloat16) if spec.get("has_bias") else None
            linear_dtype = spec.get("output_dtype", "torch.bfloat16")
            dtype_map = {"torch.bfloat16": torch.bfloat16, "torch.float16": torch.float16, "torch.float32": torch.float32}
            if linear_dtype not in dtype_map:
                raise ValueError(f"unsupported linear output dtype: {linear_dtype}")
            replacement = PackedTernaryLinear(packed, bias, dtype_map[linear_dtype])
        else:
            raise ValueError(f"unknown packed module kind: {kind}")
        setattr(parent, attr, replacement)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_ternary_checkpoint(model: nn.Module, tokenizer: Any, output_dir: str | Path,
                            packing_report: dict[str, Any]) -> dict[str, Any]:
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    state_path = root / "model_state.pt"
    torch.save(model.state_dict(), state_path)
    tokenizer_dir = root / "tokenizer"
    tokenizer.save_pretrained(str(tokenizer_dir))
    config = model.backbone.config.to_dict()
    facts = getattr(model, "facts", {})
    from dhir2b_neurocore import ARCHITECTURE_VERSION, REVIEWED_UPSTREAM_SHA256
    source_root = Path(__file__).resolve().parent / "dhir_vendor"
    observed_source_hashes = {}
    for filename, expected in REVIEWED_UPSTREAM_SHA256.items():
        source_file = source_root / filename
        if not source_file.is_file() or _sha256_file(source_file) != expected:
            raise ValueError(f"reviewed Dhīr vendor source hash mismatch: {filename}")
        observed_source_hashes[filename] = expected
    manifest = {
        "format": PACK_FORMAT,
        "architecture_version": ARCHITECTURE_VERSION,
        "base_model_id": model.base_model_id,
        "base_revision": model.base_revision,
        "dhir_config": config,
        "source_facts": facts,
        "runtime": "direct_pretrained_transformer",
        "experts": False,
        "router": False,
        "additional_training_required_for_inference": False,
        "module_specs": packing_report["module_specs"],
        "packing_report": {k: v for k, v in packing_report.items() if k != "module_specs"},
        "model_state_sha256": _sha256_file(state_path),
        "tokenizer_vocab_size": int(model.vocab_size),
        "reviewed_dhir_vendor_source_sha256": observed_source_hashes,
    }
    (root / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def load_ternary_checkpoint(directory: str | Path):
    """Load a standalone packed NeuroCore checkpoint without downloading BF16 weights."""
    root = Path(directory)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("format") != PACK_FORMAT:
        raise ValueError("unsupported ternary checkpoint format")
    state_path = root / "model_state.pt"
    if _sha256_file(state_path) != manifest.get("model_state_sha256"):
        raise ValueError("packed model state SHA-256 mismatch")
    from dhir_vendor.configuration_dhir import DhirConfig
    from dhir_vendor.modeling_dhir import DhirForCausalLM
    from dhir2b_neurocore import Dhir2BNeuroCore, REVIEWED_UPSTREAM_SHA256, ARCHITECTURE_VERSION
    from neurocore_tokenizer import NeuroCoreTokenizer, REVIEWED_DHIR2B_TOKENIZER_FILES_SHA256

    expected_source_hashes = dict(REVIEWED_UPSTREAM_SHA256)
    if manifest.get("reviewed_dhir_vendor_source_sha256") != expected_source_hashes:
        raise ValueError("packed checkpoint does not match reviewed Dhīr vendor source hashes")
    source_root = Path(__file__).resolve().parent / "dhir_vendor"
    for filename, expected in expected_source_hashes.items():
        source_file = source_root / filename
        if not source_file.is_file() or _sha256_file(source_file) != expected:
            raise ValueError(f"reviewed Dhīr vendor source hash mismatch: {filename}")

    config = DhirConfig.from_dict(dict(manifest["dhir_config"]))
    with torch.device("meta"):
        backbone = DhirForCausalLM(config)
    replace_backbone_with_empty_packed(backbone, manifest["module_specs"])
    if manifest.get("architecture_version") != ARCHITECTURE_VERSION:
        raise ValueError("ternary checkpoint architecture version mismatch")
    model = Dhir2BNeuroCore(
        backbone, manifest["base_model_id"], manifest["base_revision"],
        source_facts=manifest.get("source_facts"),
    )
    state = torch.load(state_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True, assign=True)
    model.eval()
    tokenizer = NeuroCoreTokenizer.from_pretrained(
        root / "tokenizer",
        base_model_id=manifest["base_model_id"],
        base_revision=manifest["base_revision"],
        expected_vocab_size=int(manifest["tokenizer_vocab_size"]),
        expected_tokenizer_files_sha256=REVIEWED_DHIR2B_TOKENIZER_FILES_SHA256,
    )
    return model, tokenizer, manifest
