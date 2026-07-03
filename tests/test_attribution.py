import chess
import numpy as np
import pytest

from tenchess import values
from tenchess.attribution import (
    CoalitionGame,
    CPSurrogate,
    exact_shapley,
    fit_cp_surrogate,
    mc_shapley,
    move_importance,
    player_squares,
    sample_coalitions,
    shapley_from_surrogate,
    tn_shap,
)

SMALL = "4k3/8/3q4/8/8/2N5/1P6/4K3 w - - 0 1"  # 3 non-king pieces


def test_players_exclude_kings():
    board = chess.Board(SMALL)
    players = player_squares(board)
    assert len(players) == 3
    assert board.king(chess.WHITE) not in players
    assert board.king(chess.BLACK) not in players


def test_full_coalition_is_original_board():
    board = chess.Board(SMALL)
    game = CoalitionGame(board, values.material)
    assert game.value(set(game.players)) == values.material(board)


def test_empty_coalition_material_is_zero():
    board = chess.Board(SMALL)
    game = CoalitionGame(board, values.material)
    assert game.value(set()) == 0.0  # only kings remain


def test_exact_shapley_material_is_additive():
    # material is an additive game: phi(square) = signed piece value
    board = chess.Board(SMALL)
    game = CoalitionGame(board, values.material)
    attr = exact_shapley(game)
    expect = {"b2": 1.0, "c3": 3.0, "d6": -9.0}
    got = {chess.square_name(sq): p for sq, p in zip(attr.squares, attr.phi)}
    for name, val in expect.items():
        assert got[name] == pytest.approx(val, abs=1e-9)


def test_mc_shapley_matches_exact_on_small_position():
    board = chess.Board(SMALL)
    exact = exact_shapley(CoalitionGame(board, values.combined))
    mc = mc_shapley(
        CoalitionGame(board, values.combined),
        n_permutations=300,
        rng=np.random.default_rng(0),
    )
    np.testing.assert_allclose(mc.phi, exact.phi, atol=0.35)
    # efficiency: sum phi = v(full) - v(empty), exact for permutation sampling
    game = CoalitionGame(board, values.combined)
    assert mc.phi.sum() == pytest.approx(
        game.value(set(game.players)) - game.value(set()), abs=1e-9
    )


def test_mc_shapley_reports_uncertainty():
    board = chess.Board(SMALL)
    attr = mc_shapley(CoalitionGame(board, values.mobility), n_permutations=50)
    assert attr.se.shape == attr.phi.shape
    assert (attr.se >= 0).all()


@pytest.mark.parametrize("baseline", ["empty", "modal", "permute"])
def test_baselines_run_and_preserve_full_coalition(baseline):
    board = chess.Board(SMALL)
    ctx = [chess.Board(SMALL), chess.Board()]
    game = CoalitionGame(
        board, values.material, baseline=baseline, context_boards=ctx,
        rng=np.random.default_rng(3),
    )
    game.resample_reference()
    assert game.value(set(game.players)) == values.material(board)
    game.value(set())  # must not raise


def test_permute_baseline_preserves_material():
    board = chess.Board(SMALL)
    game = CoalitionGame(
        board, values.material, baseline="permute", rng=np.random.default_rng(1)
    )
    for _ in range(5):
        game.resample_reference()
        assert game.value(set()) == pytest.approx(values.material(board))


def test_surrogate_recovers_multilinear_game_exactly():
    # ground truth IS a rank-2 multilinear function: fit + DP must recover
    # its Shapley values (checked against brute force).
    rng = np.random.default_rng(4)
    n = 6
    truth = CPSurrogate(
        c0=0.3,
        a=rng.uniform(-0.6, 0.6, size=(2, n)),
        b=rng.uniform(0.8, 1.2, size=(2, n)),
    )
    z = sample_coalitions(n, 400, rng)
    y = truth.predict(z)
    fitted = fit_cp_surrogate(z, y, rank=2, n_restarts=4, rng=rng)
    assert fitted.train_r2 > 0.99
    phi_dp = shapley_from_surrogate(truth, list(range(n))).phi
    # brute-force Shapley of the true function
    import itertools, math
    phi_bf = np.zeros(n)
    for i in range(n):
        others = [j for j in range(n) if j != i]
        for s in range(n):
            w = 1.0 / (n * math.comb(n - 1, s))
            for sub in itertools.combinations(others, s):
                z0 = np.zeros(n)
                z0[list(sub)] = 1
                z1 = z0.copy()
                z1[i] = 1
                phi_bf[i] += w * (truth.predict(z1) - truth.predict(z0)).item()
    np.testing.assert_allclose(phi_dp, phi_bf, atol=1e-8)
    # and the fitted surrogate's Shapley values agree closely too
    phi_fit = shapley_from_surrogate(fitted, list(range(n))).phi
    np.testing.assert_allclose(phi_fit, phi_bf, atol=0.1)


def test_tn_shap_reports_fidelity_and_matches_exact():
    board = chess.Board(SMALL)
    attr, info = tn_shap(
        CoalitionGame(board, values.material),
        rank=2,
        n_train=200,
        rng=np.random.default_rng(0),
    )
    assert info["holdout_r2"] > 0.95  # material is multilinear: easy
    exact = exact_shapley(CoalitionGame(board, values.material))
    np.testing.assert_allclose(attr.phi, exact.phi, atol=0.25)


def test_move_importance_orders_obvious_capture_first():
    # White knight on c4 can capture a hanging queen on e5
    board = chess.Board("4k3/8/8/4q3/2N5/8/8/4K3 w - - 0 1")
    rows = move_importance(board, values.material)
    assert rows[0]["uci"] == "c4e5"
    assert rows[0]["delta"] == pytest.approx(9.0)
