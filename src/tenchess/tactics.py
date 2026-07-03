"""Constructed tactic positions (forks, relative pins) and exact Shapley
interaction indices over piece coalitions.

Positions are CONSTRUCTED and verified with python-chess attack predicates at
generation time — never hand-labeled. Coalition players are non-king pieces
(6-8 per position), so the full 2^n coalition value table is computed exactly
and interaction indices are exact (Grabisch-Roubens discrete derivatives).
"""

from __future__ import annotations

import math
from itertools import combinations

import chess
import numpy as np

from tenchess import values as V

FILLER_MAX = 4


# --------------------------------------------------------------- value fns


def lookahead_value(board: chess.Board, depth: int = 2) -> float:
    """Alpha-beta negamax with material leaves, White's perspective (pawns)."""

    def negamax(b: chess.Board, d: int, alpha: float, beta: float, color: int) -> float:
        if d == 0 or b.is_game_over():
            if b.is_checkmate():
                return -1000.0  # side to move is mated
            return color * V.material(b)
        best = -math.inf
        moves = sorted(b.legal_moves, key=lambda m: not b.is_capture(m))
        for move in moves:
            b.push(move)
            val = -negamax(b, d - 1, -beta, -alpha, -color)
            b.pop()
            if val > best:
                best = val
            if best > alpha:
                alpha = best
            if alpha >= beta:
                break
        return best

    color = 1 if board.turn == chess.WHITE else -1
    return color * negamax(board, depth, -math.inf, math.inf, color)


# ---------------------------------------------------------------- generators


def _place_kings_and_filler(
    board: chess.Board, rng: np.random.Generator, protected: set[int]
) -> chess.Board | None:
    """Add kings and 2-4 pawns per side without touching protected squares.

    Returns None if a valid placement isn't found quickly."""
    for _ in range(200):
        b = board.copy(stack=False)
        free = [
            sq for sq in chess.SQUARES
            if b.piece_at(sq) is None and sq not in protected
        ]
        rng.shuffle(free)
        # place kings first: away from protected squares and each other
        kings = []
        for color in (chess.WHITE, chess.BLACK):
            spot = None
            for s in free:
                if s in kings:
                    continue
                if kings and chess.square_distance(s, kings[0]) <= 1:
                    continue
                if any(chess.square_distance(s, p) <= 1 for p in protected):
                    continue
                spot = s
                break
            if spot is None:
                break
            kings.append(spot)
            b.set_piece_at(spot, chess.Piece(chess.KING, color))
            free.remove(spot)
        if len(kings) < 2:
            continue
        n_filler = int(rng.integers(2, FILLER_MAX + 1))
        placed = 0
        filler_sqs = []
        for s in free:
            if placed >= n_filler:
                break
            rank = chess.square_rank(s)
            color = chess.WHITE if placed % 2 == 0 else chess.BLACK
            # keep fillers outside promotion range of the 2-ply horizon
            if color == chess.WHITE and rank not in (1, 2, 3, 4):
                continue
            if color == chess.BLACK and rank not in (3, 4, 5, 6):
                continue
            pawn = chess.Piece(chess.PAWN, color)
            b.set_piece_at(s, pawn)
            # inert filler: attacks nothing occupied or protected
            if any(s2 in protected or b.piece_at(s2) for s2 in b.attacks(s)):
                b.remove_piece_at(s)
                continue
            placed += 1
            filler_sqs.append(s)
        if placed < 2:
            continue
        # inert filler, part 2: nothing attacks or defends the fillers
        if any(
            b.attackers(chess.WHITE, s) or b.attackers(chess.BLACK, s)
            for s in filler_sqs
        ):
            continue
        return b
    return None


def _basic_ok(board: chess.Board, turn: bool) -> bool:
    board.turn = turn
    if not board.is_valid():
        return False
    if board.is_check():
        return False
    return True


def generate_fork(rng: np.random.Generator) -> dict | None:
    """One verified knight-fork position + its broken control, or None."""
    n_sq = int(rng.integers(0, 64))
    att = [s for s in chess.SQUARES if chess.square_distance(s, n_sq) <= 2]
    att = [
        s for s in att
        if (abs(chess.square_file(s) - chess.square_file(n_sq)),
            abs(chess.square_rank(s) - chess.square_rank(n_sq))) in ((1, 2), (2, 1))
    ]
    if len(att) < 3:
        return None
    picks = rng.choice(len(att), size=2, replace=False)
    t1, t2 = att[int(picks[0])], att[int(picks[1])]
    board = chess.Board(fen=None)
    board.set_piece_at(n_sq, chess.Piece(chess.KNIGHT, chess.WHITE))
    for t, ptype in ((t1, chess.ROOK), (t2, chess.BISHOP)):
        board.set_piece_at(t, chess.Piece(ptype, chess.BLACK))
    protected = {n_sq, t1, t2}
    full = _place_kings_and_filler(board, rng, protected)
    if full is None:
        return None
    if not _basic_ok(full, chess.BLACK):
        return None
    # predicates: knight attacks both, knight unattacked, targets undefended
    if t1 not in full.attacks(n_sq) or t2 not in full.attacks(n_sq):
        return None
    if full.attackers(chess.BLACK, n_sq):
        return None
    if full.attackers(chess.BLACK, t1) or full.attackers(chess.BLACK, t2):
        return None
    # broken control: displace one target off the knight's attack set
    broken = None
    for d in rng.permutation(64):
        d = int(d)
        if full.piece_at(d) is not None or d in full.attacks(n_sq):
            continue
        if chess.square_distance(d, t2) != 1:
            continue
        cand = full.copy(stack=False)
        piece = cand.remove_piece_at(t2)
        cand.set_piece_at(d, piece)
        if not _basic_ok(cand, chess.BLACK):
            continue
        if cand.attackers(chess.BLACK, n_sq) or cand.attackers(chess.BLACK, t1) or cand.attackers(chess.BLACK, d):
            continue
        broken = (cand, d)
        break
    if broken is None:
        return None
    return {
        "fork": full,
        "broken": broken[0],
        "knight": n_sq,
        "targets": (t1, t2),
        "broken_target": broken[1],
    }


def generate_pin(rng: np.random.Generator) -> dict | None:
    """Relative pin: white bishop pins black knight against black queen."""
    diag = rng.permutation(64)
    for b_sq in diag:
        b_sq = int(b_sq)
        f0, r0 = chess.square_file(b_sq), chess.square_rank(b_sq)
        df, dr = (1, 1) if f0 < 4 else (-1, 1)
        if r0 > 4:
            dr = -1
        f1, r1 = f0 + 2 * df, r0 + 2 * dr
        f2, r2 = f0 + 4 * df, r0 + 4 * dr
        if not (0 <= f2 < 8 and 0 <= r2 < 8):
            continue
        m_sq = chess.square(f1, r1)
        q_sq = chess.square(f2, r2)
        board = chess.Board(fen=None)
        board.set_piece_at(b_sq, chess.Piece(chess.BISHOP, chess.WHITE))
        board.set_piece_at(m_sq, chess.Piece(chess.KNIGHT, chess.BLACK))
        board.set_piece_at(q_sq, chess.Piece(chess.QUEEN, chess.BLACK))
        protected = {b_sq, m_sq, q_sq,
                     chess.square(f0 + df, r0 + dr), chess.square(f0 + 3 * df, r0 + 3 * dr)}
        full = _place_kings_and_filler(board, rng, protected)
        if full is None:
            continue
        if not _basic_ok(full, chess.BLACK):
            continue
        # geometric pin predicates via attack maps
        if m_sq not in full.attacks(b_sq):
            continue
        without = full.copy(stack=False)
        without.remove_piece_at(m_sq)
        if q_sq not in without.attacks(b_sq):
            continue  # bishop must x-ray the queen through the knight
        if full.attackers(chess.BLACK, b_sq):
            continue
        # broken control: queen one step off the ray
        broken = None
        for d in rng.permutation(64):
            d = int(d)
            if chess.square_distance(d, q_sq) != 1 or full.piece_at(d) is not None:
                continue
            cand = full.copy(stack=False)
            cand.set_piece_at(d, cand.remove_piece_at(q_sq))
            wo = cand.copy(stack=False)
            wo.remove_piece_at(m_sq)
            if d in wo.attacks(b_sq):
                continue  # still on the ray
            if not _basic_ok(cand, chess.BLACK):
                continue
            if cand.attackers(chess.BLACK, b_sq):
                continue
            broken = (cand, d)
            break
        if broken is None:
            continue
        return {
            "pin": full,
            "broken": broken[0],
            "triple": (b_sq, m_sq, q_sq),
            "broken_queen": broken[1],
        }
    return None


def generate_skewer(rng: np.random.Generator) -> dict | None:
    """Skewer: white bishop attacks a black queen with a black rook behind it
    on the same diagonal (value-reversed pin). The queen necessarily attacks
    the bishop back along the ray, so the bishop is defended by a white pawn
    (that is what makes real skewers work). Broken control: rook one
    king-step off the ray."""
    for b_sq in rng.permutation(64):
        b_sq = int(b_sq)
        f0, r0 = chess.square_file(b_sq), chess.square_rank(b_sq)
        if not (2 <= r0 <= 5):
            continue  # room for the defending pawn, outside promotion range
        df, dr = (1 if f0 < 4 else -1), (1 if r0 < 4 else -1)
        f1, r1 = f0 + 2 * df, r0 + 2 * dr
        f2, r2 = f0 + 4 * df, r0 + 4 * dr
        if not (0 <= f2 < 8 and 0 <= r2 < 8):
            continue
        q_sq = chess.square(f1, r1)  # queen in front (attacked)
        rk_sq = chess.square(f2, r2)  # rook behind (x-rayed)
        # defending pawn: off the backward ray extension
        pf = f0 + df if dr == 1 else (f0 + 1 if f0 + 1 < 8 else f0 - 1)
        if not (0 <= pf < 8):
            continue
        p_sq = chess.square(pf, r0 - 1)
        board = chess.Board(fen=None)
        board.set_piece_at(b_sq, chess.Piece(chess.BISHOP, chess.WHITE))
        board.set_piece_at(p_sq, chess.Piece(chess.PAWN, chess.WHITE))
        board.set_piece_at(q_sq, chess.Piece(chess.QUEEN, chess.BLACK))
        board.set_piece_at(rk_sq, chess.Piece(chess.ROOK, chess.BLACK))
        if b_sq not in board.attacks(p_sq):
            continue  # pawn must actually defend the bishop
        protected = {b_sq, q_sq, rk_sq, p_sq,
                     chess.square(f0 + df, r0 + dr),
                     chess.square(f0 + 3 * df, r0 + 3 * dr)}
        full = _place_kings_and_filler(board, rng, protected)
        if full is None:
            continue
        if not _basic_ok(full, chess.BLACK):
            continue
        if q_sq not in full.attacks(b_sq):
            continue
        without = full.copy(stack=False)
        without.remove_piece_at(q_sq)
        if rk_sq not in without.attacks(b_sq):
            continue  # must x-ray the rook through the queen
        if set(full.attackers(chess.BLACK, b_sq)) != {q_sq}:
            continue  # only the skewered queen may attack the bishop
        if full.attackers(chess.BLACK, p_sq):
            continue  # the defender itself must be safe
        broken = None
        for d in rng.permutation(64):
            d = int(d)
            if chess.square_distance(d, rk_sq) != 1 or full.piece_at(d) is not None:
                continue
            cand = full.copy(stack=False)
            cand.set_piece_at(d, cand.remove_piece_at(rk_sq))
            wo = cand.copy(stack=False)
            wo.remove_piece_at(q_sq)
            if d in wo.attacks(b_sq):
                continue  # still on the ray
            if not _basic_ok(cand, chess.BLACK):
                continue
            if set(cand.attackers(chess.BLACK, b_sq)) != {q_sq}:
                continue
            broken = (cand, d)
            break
        if broken is None:
            continue
        return {
            "skewer": full,
            "broken": broken[0],
            "triple": (b_sq, q_sq, rk_sq),
            "broken_rook": broken[1],
        }
    return None


# --------------------------------------------------- exact coalition tables


def coalition_table(board: chess.Board, value_fn) -> tuple[list[int], np.ndarray]:
    """players (non-king squares) and v over all 2^n coalitions (bitmask)."""
    players = sorted(
        sq for sq, pc in board.piece_map().items() if pc.piece_type != chess.KING
    )
    n = len(players)
    pieces = {sq: board.piece_at(sq) for sq in players}
    table = np.zeros(2**n)
    for mask in range(2**n):
        b = board.copy(stack=False)
        for i, sq in enumerate(players):
            if not (mask >> i) & 1:
                b.remove_piece_at(sq)
        table[mask] = value_fn(b)
    return players, table


def exact_sii_pairs(table: np.ndarray, n: int) -> dict[tuple[int, int], float]:
    """Exact pairwise Shapley interaction index from a full table."""
    out = {}
    others_cache = {}
    for i, j in combinations(range(n), 2):
        rest = [k for k in range(n) if k not in (i, j)]
        total = 0.0
        for r in range(len(rest) + 1):
            w = math.factorial(r) * math.factorial(n - r - 2) / math.factorial(n - 1)
            for sub in combinations(rest, r):
                s = sum(1 << k for k in sub)
                d = (
                    table[s | (1 << i) | (1 << j)]
                    - table[s | (1 << i)]
                    - table[s | (1 << j)]
                    + table[s]
                )
                total += w * d
        out[(i, j)] = total
    return out


def exact_sii_triples(table: np.ndarray, n: int) -> dict[tuple[int, int, int], float]:
    """Exact third-order Shapley interaction index."""
    out = {}
    for i, j, k in combinations(range(n), 3):
        rest = [x for x in range(n) if x not in (i, j, k)]
        total = 0.0
        bi, bj, bk = 1 << i, 1 << j, 1 << k
        for r in range(len(rest) + 1):
            w = math.factorial(r) * math.factorial(n - r - 3) / math.factorial(n - 2)
            for sub in combinations(rest, r):
                s = sum(1 << x for x in sub)
                d = (
                    table[s | bi | bj | bk]
                    - table[s | bi | bj]
                    - table[s | bi | bk]
                    - table[s | bj | bk]
                    + table[s | bi]
                    + table[s | bj]
                    + table[s | bk]
                    - table[s]
                )
                total += w * d
        out[(i, j, k)] = total
    return out


def mc_sii_pair(
    table: np.ndarray, n: int, i: int, j: int, m: int, rng: np.random.Generator
) -> float:
    """Unbiased MC estimate: SII(i,j) = E[Δij(S)], S drawn size-uniform."""
    rest = [k for k in range(n) if k not in (i, j)]
    acc = 0.0
    for _ in range(m):
        r = int(rng.integers(0, len(rest) + 1))
        sub = rng.choice(rest, size=r, replace=False) if r else []
        s = int(sum(1 << int(k) for k in sub))
        acc += (
            table[s | (1 << i) | (1 << j)]
            - table[s | (1 << i)]
            - table[s | (1 << j)]
            + table[s]
        )
    return acc / m
