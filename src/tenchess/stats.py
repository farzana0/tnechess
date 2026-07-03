"""Permutation tests and p-value aggregation used by the experiments."""

from __future__ import annotations

import numpy as np
from scipy import stats as sps


def topk_overlap(ranking: list, annotated: set, k: int) -> float:
    """|top-k of ranking ∩ annotated| / k."""
    return len(set(ranking[:k]) & annotated) / k


def perm_test_topk(
    ranking: list,
    annotated: set,
    players: list,
    k: int,
    n_perm: int = 1000,
    rng: np.random.Generator | None = None,
) -> dict:
    """One-sided permutation test: is the top-k overlap larger than for k
    squares drawn uniformly from the position's players? Add-one p-value."""
    rng = rng or np.random.default_rng(0)
    obs = topk_overlap(ranking, annotated, k)
    null = np.empty(n_perm)
    players_arr = np.array(players)
    for i in range(n_perm):
        draw = rng.choice(players_arr, size=k, replace=False)
        null[i] = len(set(draw.tolist()) & annotated) / k
    p = (1.0 + float((null >= obs).sum())) / (1.0 + n_perm)
    return {
        "observed": obs,
        "null_mean": float(null.mean()),
        "null_q95": float(np.quantile(null, 0.95)),
        "null_q025": float(np.quantile(null, 0.025)),
        "null_q975": float(np.quantile(null, 0.975)),
        "p": p,
        "k": k,
        "n_players": len(players),
    }


def perm_test_peaks(
    peak_plies: list[int],
    abs_deltas: np.ndarray,
    n_perm: int = 1000,
    rng: np.random.Generator | None = None,
) -> dict:
    """One-sided test: mean |delta| at peak plies vs the same number of
    distinct plies drawn uniformly. abs_deltas[t] is |Δ| of move t+1 (len T-1)."""
    rng = rng or np.random.default_rng(0)
    idx = np.array([p - 1 for p in peak_plies])
    obs = float(abs_deltas[idx].mean())
    m = len(idx)
    null = np.empty(n_perm)
    for i in range(n_perm):
        draw = rng.choice(len(abs_deltas), size=m, replace=False)
        null[i] = abs_deltas[draw].mean()
    p = (1.0 + float((null >= obs).sum())) / (1.0 + n_perm)
    return {
        "observed": obs,
        "null_mean": float(null.mean()),
        "p": p,
        "n_peaks": m,
    }


def stouffer(pvalues: list[float]) -> dict:
    """Stouffer's Z combination of one-sided p-values (equal weights)."""
    ps = np.clip(np.asarray(pvalues, dtype=float), 1e-12, 1 - 1e-12)
    z = sps.norm.isf(ps)
    z_comb = float(z.sum() / np.sqrt(len(ps)))
    return {"z": z_comb, "p": float(sps.norm.sf(z_comb)), "n": len(ps)}


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    rho, _ = sps.spearmanr(a, b)
    return float(rho)
