import numpy as np

from tenchess.data_io import load_games
from tenchess.decomposition import (
    cp_decompose,
    effective_rank,
    rank_sweep,
    temporal_peaks,
    tucker_decompose,
)
from tenchess.tensorize import game_tensor


def _small_game_tensor():
    games = load_games()
    boards = games["legall_1750"]["boards"]
    return game_tensor(boards)


def test_cp_shapes_and_error_decreases_with_rank():
    g = _small_game_tensor()
    _, factors, err3 = cp_decompose(g, rank=3, seed=0)
    assert [f.shape for f in factors] == [(g.shape[0], 3), (8, 3), (8, 3), (19, 3)]
    errs = rank_sweep(g, ranks=[2, 6], seed=0)
    assert errs[6] <= errs[2] + 1e-6
    assert 0.0 <= err3 <= 1.0


def test_cp_is_seeded():
    g = _small_game_tensor()
    _, f1, e1 = cp_decompose(g, rank=3, seed=7)
    _, f2, e2 = cp_decompose(g, rank=3, seed=7)
    assert e1 == e2
    np.testing.assert_allclose(f1[0], f2[0])


def test_tucker_runs():
    g = _small_game_tensor()
    core, factors, err = tucker_decompose(g, ranks=[4, 4, 4, 8], seed=0)
    assert core.shape == (4, 4, 4, 8)
    assert 0.0 <= err <= 1.0


def test_temporal_peaks_find_a_step_change():
    t = np.zeros((30, 2))
    t[:, 0] = np.linspace(0, 1, 30)
    t[15:, 1] = 5.0  # jump between snapshots 14 and 15 -> ply 15
    assert 15 in temporal_peaks(t)


def test_effective_rank_extremes():
    rank1 = np.outer(np.arange(1, 5), np.arange(1, 7)).astype(float)
    assert abs(effective_rank(rank1) - 1.0) < 1e-9
    assert effective_rank(np.eye(6)) > 5.9
