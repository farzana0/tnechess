"""CP/Tucker decomposition of game tensors, rank sweeps, temporal peaks."""

from __future__ import annotations

import numpy as np
import tensorly as tl
from tensorly.decomposition import parafac, tucker


def cp_decompose(tensor: np.ndarray, rank: int, seed: int = 0):
    """CP via tensorly parafac; returns (weights, factors, rel_error)."""
    t = tl.tensor(tensor.astype(np.float64))
    cp = parafac(
        t,
        rank=rank,
        init="random",
        random_state=seed,
        normalize_factors=True,
        n_iter_max=300,
        tol=1e-9,
    )
    rec = tl.cp_to_tensor(cp)
    rel = float(tl.norm(t - rec) / tl.norm(t))
    return cp.weights, cp.factors, rel


def tucker_decompose(tensor: np.ndarray, ranks, seed: int = 0):
    """Tucker via tensorly; returns (core, factors, rel_error)."""
    t = tl.tensor(tensor.astype(np.float64))
    core, factors = tucker(t, rank=ranks, init="random", random_state=seed, n_iter_max=200)
    rec = tl.tucker_to_tensor((core, factors))
    rel = float(tl.norm(t - rec) / tl.norm(t))
    return core, factors, rel


def rank_sweep(tensor: np.ndarray, ranks=range(2, 9), seed: int = 0) -> dict[int, float]:
    """CP relative reconstruction error for each rank."""
    return {r: cp_decompose(tensor, r, seed=seed)[2] for r in ranks}


def temporal_peaks(temporal_factors: np.ndarray) -> list[int]:
    """One peak ply per component: the largest one-step |change| of its
    temporal loading. Returns distinct plies (1-based ply of the move made
    between snapshots t-1 and t)."""
    peaks = []
    for r in range(temporal_factors.shape[1]):
        diffs = np.abs(np.diff(temporal_factors[:, r]))
        peaks.append(int(np.argmax(diffs)) + 1)
    return sorted(set(peaks))


def effective_rank(matrix: np.ndarray) -> float:
    """Participation ratio of squared singular values."""
    s = np.linalg.svd(matrix, compute_uv=False)
    p = s**2
    if p.sum() == 0:
        return 0.0
    return float(p.sum() ** 2 / (p**2).sum())
