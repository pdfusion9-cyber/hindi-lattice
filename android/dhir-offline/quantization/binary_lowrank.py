"""Research prototype: sub-1-bit low-rank binary PTQ for Dhīr linear weights.

This is an architecture-independent experimental adaptation, NOT the official
NanoQuant or LittleBit implementation. Original dense weights are never modified.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


def _sign(x: np.ndarray) -> np.ndarray:
    return np.where(x >= 0, 1.0, -1.0).astype(np.float32)


def _pack_sign(x: np.ndarray) -> np.ndarray:
    # 1 => +1, 0 => -1. Pack in C order for deterministic decoding.
    bits = (x > 0).astype(np.uint8).reshape(-1)
    return np.packbits(bits, bitorder="little")


def _unpack_sign(bits: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    count = int(shape[0] * shape[1])
    raw = np.unpackbits(np.asarray(bits, dtype=np.uint8), bitorder="little")[:count]
    return np.where(raw.reshape(shape) != 0, 1.0, -1.0).astype(np.float32)


def _block_storage_bytes(rows: int, cols: int, rank: int) -> int:
    factor_bytes = ((rows * rank + 7) // 8) + ((cols * rank + 7) // 8)
    scale_bytes = 2 * (rows + cols + rank)  # FP16 row, column and latent scales
    return int(factor_bytes + scale_bytes)


def rank_for_target_bpw(rows: int, cols: int, target_bpw: float,
                        residual_rank: int = 0) -> int:
    """Choose the largest primary rank whose byte-aligned payload meets target BPW."""
    if rows < 1 or cols < 1 or not (0 < target_bpw <= 16) or residual_rank < 0:
        raise ValueError("invalid matrix dimensions, target_bpw or residual_rank")
    budget_bytes = target_bpw * rows * cols / 8.0
    residual_bytes = (_block_storage_bytes(rows, cols, residual_rank)
                      if residual_rank else 0)
    lo, hi, best = 1, min(rows, cols), 0
    while lo <= hi:
        mid = (lo + hi) // 2
        used = _block_storage_bytes(rows, cols, mid) + residual_bytes
        if used <= budget_bytes:
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1
    if best == 0:
        raise ValueError("target BPW is too small for one packed binary rank")
    return best


@dataclass
class BinaryBlock:
    rows: int
    cols: int
    rank: int
    u_packed: np.ndarray
    v_packed: np.ndarray
    row_scale: np.ndarray
    col_scale: np.ndarray
    latent_scale: np.ndarray

    @classmethod
    def from_dense_factors(cls, u: np.ndarray, v: np.ndarray,
                           row_scale: np.ndarray, col_scale: np.ndarray,
                           latent_scale: np.ndarray) -> "BinaryBlock":
        u = _sign(u)
        v = _sign(v)
        return cls(
            rows=int(u.shape[0]), cols=int(v.shape[0]), rank=int(u.shape[1]),
            u_packed=_pack_sign(u), v_packed=_pack_sign(v),
            row_scale=np.asarray(row_scale, dtype=np.float16),
            col_scale=np.asarray(col_scale, dtype=np.float16),
            latent_scale=np.asarray(latent_scale, dtype=np.float16),
        )

    def reconstruct(self) -> np.ndarray:
        u = _unpack_sign(self.u_packed, (self.rows, self.rank))
        v = _unpack_sign(self.v_packed, (self.cols, self.rank))
        core = (u * self.latent_scale.astype(np.float32)) @ v.T
        return (self.row_scale.astype(np.float32)[:, None] *
                core * self.col_scale.astype(np.float32)[None, :])


@dataclass
class QuantizedWeight:
    primary: BinaryBlock
    residual: BinaryBlock | None = None
    method: str = "nanoquant-inspired-ptq"

    def reconstruct(self) -> np.ndarray:
        result = self.primary.reconstruct()
        if self.residual is not None:
            result = result + self.residual.reconstruct()
        return result

    @property
    def effective_bpw(self) -> float:
        m, n = self.primary.rows, self.primary.cols
        blocks = [self.primary] + ([self.residual] if self.residual else [])
        return float(self.packed_bytes * 8 / (m * n))

    @property
    def packed_bytes(self) -> int:
        blocks = [self.primary] + ([self.residual] if self.residual else [])
        total = 0
        for b in blocks:
            total += b.u_packed.nbytes + b.v_packed.nbytes
            total += b.row_scale.nbytes + b.col_scale.nbytes + b.latent_scale.nbytes
        return int(total)


def _randomized_svd(a: np.ndarray, rank: int, seed: int = 17,
                    oversample: int = 12, power_iters: int = 1):
    m, n = a.shape
    k = min(min(m, n), rank + oversample)
    rng = np.random.default_rng(seed)
    omega = rng.standard_normal((n, k), dtype=np.float32)
    y = a @ omega
    for _ in range(power_iters):
        y = a @ (a.T @ y)
    q, _ = np.linalg.qr(y, mode="reduced")
    b = q.T @ a
    ub, s, vh = np.linalg.svd(b, full_matrices=False)
    return (q @ ub[:, :rank]).astype(np.float32), s[:rank].astype(np.float32), vh[:rank, :].T.astype(np.float32)


def _fit_scales(w: np.ndarray, base: np.ndarray, rounds: int = 3):
    m, n = w.shape
    row = np.ones(m, dtype=np.float32)
    col = np.ones(n, dtype=np.float32)
    eps = 1e-8
    for _ in range(rounds):
        bc = base * col[None, :]
        den = np.sum(bc * bc, axis=1) + eps
        row = np.clip(np.sum(w * bc, axis=1) / den, 1e-4, 1e4)
        br = base * row[:, None]
        den = np.sum(br * br, axis=0) + eps
        col = np.clip(np.sum(w * br, axis=0) / den, 1e-4, 1e4)
    return row, col


def _latent_least_squares(w: np.ndarray, u: np.ndarray, v: np.ndarray,
                          damping: float = 1e-4) -> np.ndarray:
    gram = (u.T @ u) * (v.T @ v)
    cross = np.diag(u.T @ w @ v)
    return np.linalg.solve(
        gram + damping * np.eye(gram.shape[0], dtype=np.float32), cross
    ).astype(np.float32)


def _svd_sign_init(w: np.ndarray, rank: int, seed: int = 17):
    left, singular, right = _randomized_svd(w, rank, seed=seed)
    u, v = _sign(left), _sign(right)
    alpha = _latent_least_squares(w, u, v)
    base = (u * alpha) @ v.T
    row, col = _fit_scales(w, base)
    return u, v, alpha, row, col


def _binary_admm_refine(w: np.ndarray, x_calib: np.ndarray, rank: int,
                        iterations: int = 8, rho: float = 0.5,
                        seed: int = 17):
    """ADMM-style binary factor refinement with diagonal activation Hessian."""
    u, v, alpha, _, _ = _svd_sign_init(w, rank, seed)
    m, n = w.shape
    if x_calib is None or x_calib.size == 0:
        h = np.ones(n, dtype=np.float32)
    else:
        h = np.mean(np.asarray(x_calib, dtype=np.float32) ** 2, axis=0)
        h = np.maximum(h, 1e-5)
        h = h / max(float(np.mean(h)), 1e-8)

    zu, zv = u.copy(), v.copy()
    du, dv = np.zeros_like(u), np.zeros_like(v)
    eye = np.eye(rank, dtype=np.float32)

    for _ in range(max(1, iterations)):
        # U step: full rank-space solve, weighted by activation Hessian diagonal.
        d = v * alpha[None, :]
        hd = h[:, None] * d
        gram_u = d.T @ hd + rho * eye
        rhs_u = w @ hd + rho * (zu - du)
        u_float = np.linalg.solve(gram_u, rhs_u.T).T
        zu = _sign(u_float + du)
        du += u_float - zu
        u = zu

        # V step: diagonal-preconditioned ADMM update; h_j is the
        # per-input-channel Hessian diagonal from calibration activations.
        a = u * alpha[None, :]
        gram_v = a.T @ a
        cross_v = w.T @ a
        grad_v = v @ gram_v - cross_v
        diag_v = np.maximum(np.diag(gram_v), 1e-6)
        v_float = v - (h[:, None] * grad_v) / (
            h[:, None] * diag_v[None, :] + rho
        )
        zv = _sign(v_float + dv)
        dv += v_float - zv
        v = zv

        alpha = _latent_least_squares(w, u, v)

    base = (u * alpha[None, :]) @ v.T
    row, col = _fit_scales(w, base)
    return BinaryBlock.from_dense_factors(u, v, row, col, alpha)


def quantize_nanoquant_ptq(weight: np.ndarray, calibration_activations: np.ndarray,
                           target_bpw: float = 0.55, iterations: int = 8,
                           residual_rank: int = 0, seed: int = 17) -> QuantizedWeight:
    """NanoQuant-inspired PTQ: activation-Hessian diagonal + ADMM binary factors.

    The official NanoQuant includes a more elaborate ADMM initialization and
    block/model reconstruction. This portable implementation is a research
    baseline, not a claim of paper-equivalent reproduction.
    """
    w = np.asarray(weight, dtype=np.float32)
    if w.ndim != 2 or not np.isfinite(w).all():
        raise ValueError("weight must be a finite 2-D matrix")
    x = np.asarray(calibration_activations, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != w.shape[1]:
        raise ValueError("calibration activations must have shape [samples, in_features]")
    rank = rank_for_target_bpw(*w.shape, target_bpw, residual_rank)
    primary = _binary_admm_refine(w, x, rank, iterations, seed=seed)
    residual = None
    if residual_rank > 0:
        remainder = w - primary.reconstruct()
        residual = _binary_admm_refine(
            remainder, x, residual_rank, max(2, iterations // 2), seed=seed + 1
        )
    return QuantizedWeight(primary, residual, "nanoquant-inspired-ptq")


def quantize_littlebit_qat(weight: np.ndarray, calibration_activations: np.ndarray,
                           rank: int, steps: int = 12, learning_rate: float = 2e-3,
                           residual_rank: int = 0, seed: int = 17) -> QuantizedWeight:
    """LittleBit-inspired SVD-sign + STE QAT on factors only, not model weights."""
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is required for the LittleBit-inspired QAT path") from exc

    w = np.asarray(weight, dtype=np.float32)
    x = np.asarray(calibration_activations, dtype=np.float32)
    if w.ndim != 2 or x.ndim != 2 or x.shape[1] != w.shape[1]:
        raise ValueError("invalid weight or calibration activation shape")
    u0, v0, a0, row0, col0 = _svd_sign_init(w, rank, seed)
    device = torch.device("cpu")
    torch.manual_seed(seed)

    def t(a):
        return torch.as_tensor(np.asarray(a), dtype=torch.float32, device=device)

    u_param = torch.nn.Parameter(t(u0) * 1.5)
    v_param = torch.nn.Parameter(t(v0) * 1.5)
    log_alpha = torch.nn.Parameter(torch.log(torch.clamp(torch.abs(t(a0)), min=1e-6)))
    alpha_sign = torch.sign(t(a0))
    log_row = torch.nn.Parameter(torch.log(torch.clamp(t(np.abs(row0)), min=1e-6)))
    log_col = torch.nn.Parameter(torch.log(torch.clamp(t(np.abs(col0)), min=1e-6)))
    row_sign, col_sign = torch.sign(t(row0)), torch.sign(t(col0))
    xt, wt = t(x), t(w)
    target = xt @ wt.T
    params = [u_param, v_param, log_alpha, log_row, log_col]
    optimizer = torch.optim.Adam(params, lr=learning_rate)

    for _ in range(max(1, steps)):
        optimizer.zero_grad(set_to_none=True)
        us = u_param + (torch.where(u_param >= 0, 1.0, -1.0) - u_param).detach()
        vs = v_param + (torch.where(v_param >= 0, 1.0, -1.0) - v_param).detach()
        alpha = alpha_sign * torch.exp(torch.clamp(log_alpha, -12, 12))
        row = row_sign * torch.exp(torch.clamp(log_row, -12, 12))
        col = col_sign * torch.exp(torch.clamp(log_col, -12, 12))
        pred = ((xt * col[None, :]) @ (vs * alpha[None, :])) @ us.T
        pred = pred * row[None, :]
        loss = torch.mean((pred - target) ** 2)
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        u_final = torch.where(u_param >= 0, 1.0, -1.0).cpu().numpy()
        v_final = torch.where(v_param >= 0, 1.0, -1.0).cpu().numpy()
        alpha_final = (alpha_sign * torch.exp(torch.clamp(log_alpha, -12, 12))).cpu().numpy()
        row_final = (row_sign * torch.exp(torch.clamp(log_row, -12, 12))).cpu().numpy()
        col_final = (col_sign * torch.exp(torch.clamp(log_col, -12, 12))).cpu().numpy()

    primary = BinaryBlock.from_dense_factors(
        u_final, v_final, row_final, col_final, alpha_final
    )
    residual = None
    if residual_rank > 0:
        remainder = w - primary.reconstruct()
        ru, rv, ra, rr, rc = _svd_sign_init(remainder, residual_rank, seed + 1)
        residual = BinaryBlock.from_dense_factors(ru, rv, rr, rc, ra)
    return QuantizedWeight(primary, residual, "littlebit-inspired-factor-qat")


def quality_metrics(weight: np.ndarray, activation: np.ndarray,
                    quantized: QuantizedWeight) -> dict[str, float | int | str]:
    w = np.asarray(weight, dtype=np.float32)
    x = np.asarray(activation, dtype=np.float32)
    q = quantized.reconstruct()
    ref = x @ w.T
    pred = x @ q.T
    denom_w = float(np.linalg.norm(w)) + 1e-12
    denom_y = float(np.linalg.norm(ref)) + 1e-12
    cosine = float(np.sum(ref * pred) / (
        (np.linalg.norm(ref) * np.linalg.norm(pred)) + 1e-12
    ))
    return {
        "method": quantized.method,
        "relative_weight_fro_error": float(np.linalg.norm(w - q) / denom_w),
        "relative_activation_output_error": float(np.linalg.norm(ref - pred) / denom_y),
        "activation_output_cosine": cosine,
        "target_weight_bytes_fp16": int(w.size * 2),
        "packed_factor_bytes": quantized.packed_bytes,
        "effective_bits_per_weight": quantized.effective_bpw,
    }
