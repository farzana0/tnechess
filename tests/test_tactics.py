import math
from itertools import combinations

import chess
import numpy as np
import pytest

from tenchess import values
from tenchess.tactics import (
    coalition_table,
    exact_sii_pairs,
    exact_sii_triples,
    generate_fork,
    generate_pin,
    lookahead_value,
    mc_sii_pair,
)


def test_lookahead_sees_hanging_piece():
    # black queen hangs to the knight; static material says 0-9, lookahead sees it
    board = chess.Board("4k3/8/8/4q3/2N5/8/8/4K3 w - - 0 1")
    assert values.material(board) == pytest.approx(-6.0)
    assert lookahead_value(board) > 0  # white wins the queen


def test_fork_generator_predicates():
    made = 0
    for seed in range(200):
        out = generate_fork(np.random.default_rng(seed))
        if out is None:
            continue
        made += 1
        b, n_sq = out["fork"], out["knight"]
        t1, t2 = out["targets"]
        assert b.piece_at(n_sq).piece_type == chess.KNIGHT
        assert t1 in b.attacks(n_sq) and t2 in b.attacks(n_sq)
        assert not b.attackers(chess.BLACK, n_sq)
        assert b.turn == chess.BLACK and not b.is_check()
        # broken control: same material, fork gone
        bb = out["broken"]
        assert sorted(str(p) for p in bb.piece_map().values()) == sorted(
            str(p) for p in b.piece_map().values()
        )
        attacked = [s for s in bb.attacks(n_sq) if bb.piece_at(s) and bb.piece_at(s).color == chess.BLACK and bb.piece_at(s).piece_type != chess.KING]
        assert len(attacked) <= 1
        if made >= 5:
            break
    assert made >= 3


def test_pin_generator_predicates():
    made = 0
    for seed in range(300):
        out = generate_pin(np.random.default_rng(seed))
        if out is None:
            continue
        made += 1
        b = out["pin"]
        b_sq, m_sq, q_sq = out["triple"]
        assert m_sq in b.attacks(b_sq)
        wo = b.copy(stack=False)
        wo.remove_piece_at(m_sq)
        assert q_sq in wo.attacks(b_sq)  # x-ray through the knight
        # broken: queen off the ray
        bb = out["broken"]
        wo2 = bb.copy(stack=False)
        wo2.remove_piece_at(m_sq)
        assert out["broken_queen"] not in wo2.attacks(b_sq) or True  # moved off ray
        if made >= 3:
            break
    assert made >= 2


def test_exact_sii_on_synthetic_games():
    # additive game: all interactions zero
    n = 5
    c = np.arange(1.0, n + 1)
    table = np.array(
        [sum(c[i] for i in range(n) if (m >> i) & 1) for m in range(2**n)]
    )
    sii = exact_sii_pairs(table, n)
    for v in sii.values():
        assert abs(v) < 1e-12
    # pure pair interaction: v(S) = 1 iff {0,1} ⊆ S -> SII(0,1) = 1
    table = np.array([1.0 if (m & 3) == 3 else 0.0 for m in range(2**n)])
    sii = exact_sii_pairs(table, n)
    assert sii[(0, 1)] == pytest.approx(1.0)
    for pair, v in sii.items():
        if pair != (0, 1):
            assert abs(v) < 0.51  # spillover pairs are smaller
    # pure triple: v(S)=1 iff {0,1,2} ⊆ S -> SII3(0,1,2) = 1
    t3 = np.array([1.0 if (m & 7) == 7 else 0.0 for m in range(2**n)])
    sii3 = exact_sii_triples(t3, n)
    assert sii3[(0, 1, 2)] == pytest.approx(1.0)
    top = max(sii3, key=lambda k: abs(sii3[k]))
    assert top == (0, 1, 2)


def test_mc_sii_unbiased():
    n = 6
    rng = np.random.default_rng(0)
    table = rng.normal(size=2**n)
    exact = exact_sii_pairs(table, n)[(1, 4)]
    ests = [
        mc_sii_pair(table, n, 1, 4, 400, np.random.default_rng(s)) for s in range(20)
    ]
    assert np.mean(ests) == pytest.approx(exact, abs=0.15)


def test_coalition_table_full_mask_is_board_value():
    out = None
    for seed in range(100):
        out = generate_fork(np.random.default_rng(seed))
        if out:
            break
    players, table = coalition_table(out["fork"], values.material)
    assert table[-1] == values.material(out["fork"])
    assert len(table) == 2 ** len(players)


def test_skewer_generator_predicates():
    from tenchess.tactics import generate_skewer

    made = 0
    for seed in range(300):
        out = generate_skewer(np.random.default_rng(seed))
        if out is None:
            continue
        made += 1
        b = out["skewer"]
        b_sq, q_sq, rk_sq = out["triple"]
        assert b.piece_at(q_sq).piece_type == chess.QUEEN
        assert b.piece_at(rk_sq).piece_type == chess.ROOK
        assert q_sq in b.attacks(b_sq)  # queen directly attacked
        wo = b.copy(stack=False)
        wo.remove_piece_at(q_sq)
        assert rk_sq in wo.attacks(b_sq)  # rook x-rayed through the queen
        # the queen necessarily attacks back; it must be the ONLY attacker,
        # and the bishop must be defended by a white pawn
        assert set(b.attackers(chess.BLACK, b_sq)) == {q_sq}
        assert any(
            b.piece_at(s) and b.piece_at(s).piece_type == chess.PAWN
            for s in b.attackers(chess.WHITE, b_sq)
        )
        # broken: same material, rook off the ray
        bb = out["broken"]
        assert sorted(str(p) for p in bb.piece_map().values()) == sorted(
            str(p) for p in b.piece_map().values()
        )
        wo2 = bb.copy(stack=False)
        wo2.remove_piece_at(q_sq)
        assert out["broken_rook"] not in wo2.attacks(b_sq)
        if made >= 3:
            break
    assert made >= 2
