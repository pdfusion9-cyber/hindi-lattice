from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
QUANTIZATION_DIR = ROOT / "android" / "dhir-offline" / "quantization"
sys.path.insert(0, str(QUANTIZATION_DIR))

from binary_lowrank import (  # noqa: E402
    _pack_sign, _unpack_sign, rank_for_target_bpw,
    quantize_nanoquant_ptq, quantize_littlebit_qat, quality_metrics,
)


def test_sign_pack_roundtrip():
    x = np.array([[1, -1, 1], [-1, -1, 1]], dtype=np.float32)
    assert np.array_equal(_unpack_sign(_pack_sign(x), x.shape), x)


def test_rank_budget_is_bounded_and_compressed():
    rank = rank_for_target_bpw(2048, 2048, 0.55)
    assert 1 <= rank < 2048
    from binary_lowrank import QuantizedWeight, BinaryBlock
    u = np.ones((2048, rank), dtype=np.float32)
    v = np.ones((2048, rank), dtype=np.float32)
    q = QuantizedWeight(BinaryBlock.from_dense_factors(
        u, v, np.ones(2048), np.ones(2048), np.ones(rank)
    ))
    assert q.effective_bpw <= 0.55
    assert q.packed_bytes < 2048 * 2048 * 2


def test_nanoquant_ptq_matrix_smoke():
    rng = np.random.default_rng(3)
    a = rng.normal(size=(64, 8)).astype(np.float32)
    b = rng.normal(size=(8, 48)).astype(np.float32)
    w = a @ b + 0.02 * rng.normal(size=(64, 48)).astype(np.float32)
    x = rng.normal(size=(96, 48)).astype(np.float32)
    q = quantize_nanoquant_ptq(w, x, target_bpw=2.0, iterations=3)
    reconstructed = q.reconstruct()
    assert reconstructed.shape == w.shape
    assert np.isfinite(reconstructed).all()
    metrics = quality_metrics(w, x, q)
    assert metrics["packed_factor_bytes"] > 0
    assert metrics["relative_activation_output_error"] >= 0
    assert 0 < metrics["effective_bits_per_weight"] <= 2.0


def test_residual_compensation_path():
    rng = np.random.default_rng(4)
    w = rng.normal(size=(32, 24)).astype(np.float32)
    x = rng.normal(size=(40, 24)).astype(np.float32)
    q = quantize_nanoquant_ptq(
        w, x, target_bpw=2.8, iterations=2, residual_rank=2
    )
    assert q.residual is not None
    assert q.reconstruct().shape == w.shape
    assert np.isfinite(q.reconstruct()).all()


def test_littlebit_factor_qat_smoke():
    rng = np.random.default_rng(5)
    w = rng.normal(size=(24, 20)).astype(np.float32)
    x = rng.normal(size=(16, 20)).astype(np.float32)
    q = quantize_littlebit_qat(w, x, rank=3, steps=2)
    assert q.reconstruct().shape == w.shape
    assert np.isfinite(q.reconstruct()).all()
