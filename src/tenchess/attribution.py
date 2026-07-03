"""TN-SHAP-style square attribution.

The coalition game: players are the occupied non-king squares of a position.
For a coalition S, v(S) = value_fn(board where every player square outside S
is replaced by baseline content). Kings are never players: removing a king
breaks most chess semantics, so both kings always stay on the board.

Baselines (parameter, never hardcoded):
  - "empty":   masked squares are cleared.
  - "modal":   masked squares get their modal content (most frequent
               piece-or-empty) across the game's snapshots ("mean board"
               analog for discrete boards; requires context_boards).
  - "permute": the true contents of the masked squares are randomly permuted
               among those squares (one draw per Monte-Carlo sample; material
               is preserved).

Two estimators:
  - `mc_shapley`: permutation-sampling Monte Carlo with per-square standard
    errors (std of marginal contributions / sqrt(#permutations)).
  - `fit_cp_surrogate` + `shapley_from_surrogate`: fit
    f(z) = c0 + sum_r prod_i (b_ri + a_ri z_i), a rank-R CP / multilinear
    tensor-network surrogate of the coalition game, then compute its Shapley
    values exactly by dynamic programming (O(n^2) per component).
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from itertools import combinations

import chess
import numpy as np

BASELINES = ("empty", "modal", "permute")


def player_squares(board: chess.Board) -> list[int]:
    """Occupied squares excluding kings, sorted for determinism."""
    return sorted(
        sq
        for sq, piece in board.piece_map().items()
        if piece.piece_type != chess.KING
    )


def modal_contents(
    squares: list[int], context_boards: list[chess.Board]
) -> dict[int, chess.Piece | None]:
    """Most frequent content of each square across the game's snapshots."""
    out: dict[int, chess.Piece | None] = {}
    for sq in squares:
        counts = Counter(
            (p.piece_type, p.color) if (p := b.piece_at(sq)) else None
            for b in context_boards
        )
        top = counts.most_common(1)[0][0]
        out[sq] = chess.Piece(*top) if top is not None else None
    return out


class CoalitionGame:
    """v(S) for one (position, value function, baseline)."""

    def __init__(
        self,
        board: chess.Board,
        value_fn,
        baseline: str = "empty",
        context_boards: list[chess.Board] | None = None,
        rng: np.random.Generator | None = None,
    ):
        if baseline not in BASELINES:
            raise ValueError(f"unknown baseline {baseline!r}; use one of {BASELINES}")
        if baseline == "modal" and not context_boards:
            raise ValueError("modal baseline needs context_boards (game snapshots)")
        self.board = board
        self.value_fn = value_fn
        self.baseline = baseline
        self.players = player_squares(board)
        self.rng = rng or np.random.default_rng(0)
        self.n_evals = 0
        self._true = {sq: board.piece_at(sq) for sq in self.players}
        self._modal = (
            modal_contents(self.players, context_boards)
            if baseline == "modal"
            else None
        )

    def resample_reference(self) -> None:
        """For the permute baseline: draw a fresh permutation of true contents."""
        if self.baseline == "permute":
            perm = self.rng.permutation(len(self.players))
            self._perm_ref = {
                self.players[i]: self._true[self.players[int(j)]]
                for i, j in enumerate(perm)
            }

    def _masked_content(self, sq: int) -> chess.Piece | None:
        if self.baseline == "empty":
            return None
        if self.baseline == "modal":
            return self._modal[sq]
        return self._perm_ref[sq]

    def value(self, present: set[int]) -> float:
        """v(S): evaluate with player squares outside `present` masked."""
        b = self.board.copy(stack=False)
        for sq in self.players:
            if sq in present:
                continue
            piece = self._masked_content(sq)
            if piece is None:
                b.remove_piece_at(sq)
            else:
                b.set_piece_at(sq, piece)
        self.n_evals += 1
        return float(self.value_fn(b))


@dataclass
class Attribution:
    squares: list[int]
    phi: np.ndarray
    se: np.ndarray
    meta: dict = field(default_factory=dict)

    def ranking(self) -> list[int]:
        """Squares sorted by |phi|, largest first."""
        order = np.argsort(-np.abs(self.phi))
        return [self.squares[i] for i in order]

    def as_rows(self) -> list[dict]:
        return [
            {
                "square": chess.square_name(sq),
                "phi": float(self.phi[i]),
                "se": float(self.se[i]),
            }
            for i, sq in enumerate(self.squares)
        ]


def mc_shapley(
    game: CoalitionGame, n_permutations: int = 100, rng: np.random.Generator | None = None
) -> Attribution:
    """Permutation-sampling Shapley estimate with standard errors."""
    rng = rng or np.random.default_rng(0)
    players = game.players
    n = len(players)
    contribs = np.zeros((n_permutations, n))
    for m in range(n_permutations):
        game.resample_reference()
        order = rng.permutation(n)
        present: set[int] = set()
        prev = game.value(present)
        for idx in order:
            present.add(players[int(idx)])
            v = game.value(present)
            contribs[m, int(idx)] = v - prev
            prev = v
    phi = contribs.mean(axis=0)
    se = contribs.std(axis=0, ddof=1) / math.sqrt(n_permutations)
    return Attribution(players, phi, se, {"method": "mc", "n_permutations": n_permutations})


def exact_shapley(game: CoalitionGame, max_players: int = 14) -> Attribution:
    """Exact Shapley by full enumeration (only for small positions)."""
    players = game.players
    n = len(players)
    if n > max_players:
        raise ValueError(f"{n} players is too many for exact enumeration")
    game.resample_reference()
    values = {}
    for s in range(n + 1):
        for subset in combinations(range(n), s):
            values[frozenset(subset)] = game.value({players[i] for i in subset})
    phi = np.zeros(n)
    for i in range(n):
        others = [j for j in range(n) if j != i]
        for s in range(n):
            w = 1.0 / (n * math.comb(n - 1, s))
            for subset in combinations(others, s):
                fs = frozenset(subset)
                phi[i] += w * (values[fs | {i}] - values[fs])
    return Attribution(players, phi, np.zeros(n), {"method": "exact"})


# ---------------------------------------------------------------- surrogate


def sample_coalitions(
    n_players: int, n_samples: int, rng: np.random.Generator
) -> np.ndarray:
    """Size-stratified random coalitions (uniform size, then uniform subset),
    always including the empty and full coalitions."""
    zs = [np.zeros(n_players), np.ones(n_players)]
    for _ in range(max(0, n_samples - 2)):
        s = int(rng.integers(0, n_players + 1))
        z = np.zeros(n_players)
        z[rng.choice(n_players, size=s, replace=False)] = 1.0
        zs.append(z)
    return np.array(zs)


@dataclass
class CPSurrogate:
    """f(z) = c0 + sum_r prod_i (b[r, i] + a[r, i] * z[i])."""

    c0: float
    a: np.ndarray  # (rank, n)
    b: np.ndarray  # (rank, n)
    train_r2: float = float("nan")

    def predict(self, z: np.ndarray) -> np.ndarray:
        z = np.atleast_2d(z)
        # factors: (samples, rank, n)
        f = self.b[None, :, :] + self.a[None, :, :] * z[:, None, :]
        return self.c0 + f.prod(axis=2).sum(axis=1)


def fit_cp_surrogate(
    z: np.ndarray,
    y: np.ndarray,
    rank: int = 4,
    n_sweeps: int = 60,
    ridge: float = 1e-6,
    n_restarts: int = 2,
    rng: np.random.Generator | None = None,
) -> CPSurrogate:
    """Alternating least squares over the (b_ri, a_ri) pairs of each site i."""
    rng = rng or np.random.default_rng(0)
    n = z.shape[1]
    y = np.asarray(y, dtype=float)
    best: CPSurrogate | None = None
    var_y = max(float(((y - y.mean()) ** 2).mean()), 1e-12)
    for _ in range(n_restarts):
        c0 = float(y.mean())
        a = 0.01 * rng.standard_normal((rank, n))
        b = 1.0 + 0.01 * rng.standard_normal((rank, n))
        for _ in range(n_sweeps):
            # per-sample per-component factor products
            f = b[None, :, :] + a[None, :, :] * z[:, None, :]  # (m, R, n)
            prods = f.prod(axis=2)  # (m, R)
            resid = y - c0 - prods.sum(axis=1)
            c0 += float(resid.mean())
            for i in rng.permutation(n):
                f = b[None, :, :] + a[None, :, :] * z[:, None, :]
                fi = f[:, :, i]
                with np.errstate(divide="ignore", invalid="ignore"):
                    p_others = np.where(
                        np.abs(fi) > 1e-12, f.prod(axis=2) / fi, 0.0
                    )  # (m, R)
                # rebuild exactly where division was unsafe
                bad = np.abs(fi) <= 1e-12
                if bad.any():
                    mask = np.ones(n, dtype=bool)
                    mask[i] = False
                    full = f[:, :, mask].prod(axis=2)
                    p_others = np.where(bad, full, p_others)
                # design: [p_others, p_others * z_i] for each component
                design = np.concatenate(
                    [p_others, p_others * z[:, i : i + 1]], axis=1
                )  # (m, 2R)
                target = y - c0
                gram = design.T @ design + ridge * np.eye(2 * rank)
                theta = np.linalg.solve(gram, design.T @ target)
                b[:, i] = theta[:rank]
                a[:, i] = theta[rank:]
        pred = CPSurrogate(c0, a, b).predict(z)
        r2 = 1.0 - float(((y - pred) ** 2).mean()) / var_y
        cand = CPSurrogate(c0, a.copy(), b.copy(), train_r2=r2)
        if best is None or cand.train_r2 > best.train_r2:
            best = cand
    return best


def shapley_from_surrogate(surrogate: CPSurrogate, squares: list[int]) -> Attribution:
    """Exact Shapley values of the surrogate.

    For one component prod_i (b_i + a_i z_i), player i's Shapley value is
        a_i * sum_s w(s) * e_s,   w(s) = 1 / (n * C(n-1, s)),
    where e_s = sum over size-s subsets S of the other players of
    prod_{j in S} (b_j + a_j) * prod_{j not in S} b_j — read off as the
    coefficients of prod_{j != i} (b_j + (b_j + a_j) t). The additive c0
    contributes nothing. Summed over components; O(R n^3) total, n <= ~40.
    """
    n = len(squares)
    phi = np.zeros(n)
    weights = np.array([1.0 / (n * math.comb(n - 1, s)) for s in range(n)])
    for r in range(surrogate.a.shape[0]):
        a, b = surrogate.a[r], surrogate.b[r]
        present = b + a  # factor when player j is in S
        for i in range(n):
            coeffs = np.array([1.0])
            for j in range(n):
                if j == i:
                    continue
                # multiply polynomial by (b_j + present_j * t)
                nxt = np.zeros(len(coeffs) + 1)
                nxt[:-1] += coeffs * b[j]
                nxt[1:] += coeffs * present[j]
                coeffs = nxt
            phi[i] += a[i] * float((weights * coeffs).sum())
    return Attribution(list(squares), phi, np.zeros(n), {"method": "cp_surrogate"})


def tn_shap(
    game: CoalitionGame,
    rank: int = 4,
    n_train: int = 1500,
    n_holdout: int = 200,
    rng: np.random.Generator | None = None,
) -> tuple[Attribution, dict]:
    """Fit the CP surrogate to sampled coalitions; exact Shapley on it.

    Returns (attribution, info) where info reports train/holdout R^2 — never
    present surrogate attributions without their fidelity numbers.
    """
    rng = rng or np.random.default_rng(0)
    players = game.players
    n = len(players)
    game.resample_reference()
    z_train = sample_coalitions(n, n_train, rng)
    y_train = np.array(
        [game.value({players[i] for i in np.flatnonzero(z)}) for z in z_train]
    )
    surrogate = fit_cp_surrogate(z_train, y_train, rank=rank, rng=rng)
    z_hold = sample_coalitions(n, n_holdout, rng)
    y_hold = np.array(
        [game.value({players[i] for i in np.flatnonzero(z)}) for z in z_hold]
    )
    pred = surrogate.predict(z_hold)
    var = max(float(((y_hold - y_hold.mean()) ** 2).mean()), 1e-12)
    holdout_r2 = 1.0 - float(((y_hold - pred) ** 2).mean()) / var
    attr = shapley_from_surrogate(surrogate, players)
    info = {
        "rank": rank,
        "train_r2": surrogate.train_r2,
        "holdout_r2": holdout_r2,
        "n_train": len(z_train),
    }
    attr.meta.update(info)
    return attr, info


# ------------------------------------------------------------- move deltas


def move_importance(board: chess.Board, value_fn) -> list[dict]:
    """Delta-value of every legal move, from the mover's perspective."""
    sign = 1.0 if board.turn == chess.WHITE else -1.0
    v0 = float(value_fn(board))
    rows = []
    for move in board.legal_moves:
        b = board.copy(stack=False)
        san = board.san(move)
        b.push(move)
        rows.append(
            {
                "move": san,
                "uci": move.uci(),
                "delta": sign * (float(value_fn(b)) - v0),
            }
        )
    rows.sort(key=lambda r: -r["delta"])
    return rows
