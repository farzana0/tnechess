"""Self-generated DTM tablebases for KRvK and KQvK (no downloads).

State: (wk, bk, p, side_to_move), p = the white rook or queen. DTM is in
plies; white-to-move winning states have odd DTM (1 = mate in one). Computed
by retrograde breadth-first induction:

  - black-to-move states with no legal moves are mate (DTM 0) if in check,
    else stalemate;
  - a white-to-move state is a win with DTM d+1 as soon as one successor is a
    lost black-to-move state with DTM d (white minimizes);
  - a black-to-move state is lost with DTM d+1 once ALL its moves lead to
    white wins (black maximizes) — tracked with out-degree counters, so a
    state where black can capture the piece (a draw) is never marked lost.

Everything is dependency-free square arithmetic; python-chess is used only in
the validation helpers (`validate_playouts`), which play 200 random winning
positions greedily by tabulated DTM and check mate arrives in exactly DTM plies.
"""

from __future__ import annotations

import numpy as np

WHITE, BLACK = 0, 1


def _king_attacks() -> list[list[int]]:
    out = []
    for sq in range(64):
        f, r = sq % 8, sq // 8
        acc = []
        for df in (-1, 0, 1):
            for dr in (-1, 0, 1):
                if df == dr == 0:
                    continue
                nf, nr = f + df, r + dr
                if 0 <= nf < 8 and 0 <= nr < 8:
                    acc.append(nr * 8 + nf)
        out.append(acc)
    return out


KING_ATT = _king_attacks()

_ROOK_DIRS = ((1, 0), (-1, 0), (0, 1), (0, -1))
_BISHOP_DIRS = ((1, 1), (1, -1), (-1, 1), (-1, -1))


def slider_attacks(sq: int, occupied: tuple[int, ...], dirs) -> list[int]:
    f0, r0 = sq % 8, sq // 8
    acc = []
    for df, dr in dirs:
        f, r = f0 + df, r0 + dr
        while 0 <= f < 8 and 0 <= r < 8:
            t = r * 8 + f
            acc.append(t)
            if t in occupied:
                break
            f, r = f + df, r + dr
    return acc


def piece_attacks(kind: str, sq: int, occupied: tuple[int, ...]) -> list[int]:
    dirs = _ROOK_DIRS if kind == "R" else _ROOK_DIRS + _BISHOP_DIRS
    return slider_attacks(sq, occupied, dirs)


def state_index(wk: int, bk: int, p: int) -> int:
    return (wk * 64 + bk) * 64 + p


class Tablebase:
    """DTM tables for one white slider piece kind ('R' or 'Q')."""

    def __init__(self, kind: str):
        assert kind in ("R", "Q")
        self.kind = kind
        n = 64 * 64 * 64
        # per side-to-move arrays
        self.legal = np.zeros((2, n), dtype=bool)
        self.dtm = np.full((2, n), -1, dtype=np.int16)  # -1 = not a win
        self._build()

    # -- state helpers -------------------------------------------------
    def _is_legal(self, wk: int, bk: int, p: int, stm: int) -> bool:
        if wk == bk or wk == p or bk == p:
            return False
        if bk in KING_ATT[wk]:
            return False
        if stm == WHITE:
            # side not to move (black) must not be in check
            if bk in piece_attacks(self.kind, p, (wk, bk)):
                return False
        return True

    def _black_moves(self, wk: int, bk: int, p: int):
        """Yield ('move', new_bk) or ('capture', p). Assumes legal btm state."""
        for t in KING_ATT[bk]:
            if t == wk or t in KING_ATT[wk]:
                continue
            if t == p:
                yield ("capture", t)  # legality: t not adjacent wk, checked above
            else:
                if t not in piece_attacks(self.kind, p, (wk,)):
                    yield ("move", t)

    def _white_moves(self, wk: int, bk: int, p: int):
        """Yield successor (wk', p'). Assumes legal wtm state."""
        for t in KING_ATT[wk]:
            if t == p or t == bk or t in KING_ATT[bk]:
                continue
            yield (t, p)
        for t in piece_attacks(self.kind, p, (wk, bk)):
            if t == wk or t == bk:
                continue
            yield (wk, t)

    # -- construction ---------------------------------------------------
    def _build(self) -> None:
        kind = self.kind
        legal, dtm = self.legal, self.dtm
        counter = np.zeros(64 * 64 * 64, dtype=np.int8)  # btm out-degree
        frontier_btm: list[tuple[int, int, int]] = []

        for wk in range(64):
            for bk in range(64):
                if wk == bk or bk in KING_ATT[wk]:
                    continue
                for p in range(64):
                    if p == wk or p == bk:
                        continue
                    in_check = bk in piece_attacks(kind, p, (wk,))
                    # white to move: legal iff black NOT in check
                    if not in_check:
                        legal[WHITE, state_index(wk, bk, p)] = True
                    # black to move: always legal here
                    idx = state_index(wk, bk, p)
                    legal[BLACK, idx] = True
                    nmoves = sum(1 for _ in self._black_moves(wk, bk, p))
                    counter[idx] = nmoves
                    if nmoves == 0 and in_check:
                        dtm[BLACK, idx] = 0
                        frontier_btm.append((wk, bk, p))

        # retrograde BFS, alternating sides
        d = 0
        frontier_wtm: list[tuple[int, int, int]] = []
        while frontier_btm or frontier_wtm:
            # white predecessors of lost btm states: win with dtm d+1
            frontier_wtm = []
            for wk, bk, p in frontier_btm:
                for wk2, p2 in self._white_unmoves(wk, bk, p):
                    idx = state_index(wk2, bk, p2)
                    if legal[WHITE, idx] and dtm[WHITE, idx] == -1:
                        dtm[WHITE, idx] = d + 1
                        frontier_wtm.append((wk2, bk, p2))
            # black predecessors of won wtm states: counter--, lost when 0
            frontier_btm = []
            for wk, bk, p in frontier_wtm:
                for bk2 in self._black_unmoves(wk, bk, p):
                    idx = state_index(wk, bk2, p)
                    if dtm[BLACK, idx] == -1:
                        counter[idx] -= 1
                        if counter[idx] == 0:
                            dtm[BLACK, idx] = d + 2
                            frontier_btm.append((wk, bk2, p))
            d += 2

    def _white_unmoves(self, wk: int, bk: int, p: int):
        """Legal wtm predecessors (wk', p') of the btm state (wk, bk, p)."""
        kind = self.kind
        for wk2 in KING_ATT[wk]:
            if wk2 == bk or wk2 == p or bk in KING_ATT[wk2]:
                continue
            # predecessor must be legal wtm: black not in check there
            if bk not in piece_attacks(kind, p, (wk2, bk)):
                yield (wk2, p)
        for p2 in piece_attacks(kind, p, (wk, bk)):
            if p2 == wk or p2 == bk:
                continue
            if bk not in piece_attacks(kind, p2, (wk, bk)):
                yield (wk, p2)

    def _black_unmoves(self, wk: int, bk: int, p: int):
        """Legal btm predecessors bk' of the wtm state (wk, bk, p)."""
        for bk2 in KING_ATT[bk]:
            if bk2 == wk or bk2 == p or bk2 in KING_ATT[wk]:
                continue
            yield bk2

    # -- accessors -------------------------------------------------------
    def wtm_dtm_tensor(self) -> np.ndarray:
        """V64[wk, bk, p]: DTM plies for white to move; -1 = illegal/draw."""
        v = self.dtm[WHITE].astype(np.float64).reshape(64, 64, 64).copy()
        v[~self.legal[WHITE].reshape(64, 64, 64)] = -1
        return v

    def wtm_legal_mask(self) -> np.ndarray:
        return self.legal[WHITE].reshape(64, 64, 64).copy()

    def max_moves(self) -> int:
        wins = self.dtm[WHITE][self.legal[WHITE] & (self.dtm[WHITE] > 0)]
        return int((wins.max() + 1) // 2)


def factored_view(v64: np.ndarray) -> np.ndarray:
    """64x64x64 -> 8^6 with axes (wk_r, wk_f, bk_r, bk_f, p_r, p_f)."""
    return v64.reshape(8, 8, 8, 8, 8, 8)


# -- validation against python-chess ------------------------------------


def _to_board(kind: str, wk: int, bk: int, p: int, stm: int):
    import chess

    board = chess.Board(fen=None)
    board.set_piece_at(wk, chess.Piece(chess.KING, chess.WHITE))
    board.set_piece_at(bk, chess.Piece(chess.KING, chess.BLACK))
    ptype = chess.ROOK if kind == "R" else chess.QUEEN
    board.set_piece_at(p, chess.Piece(ptype, chess.WHITE))
    board.turn = chess.WHITE if stm == WHITE else chess.BLACK
    return board


def validate_playouts(tb: Tablebase, n_positions: int = 200, seed: int = 0) -> dict:
    """Greedy-DTM playouts from random winning wtm positions must mate in
    exactly the tabulated number of plies. Returns a report dict."""
    import chess

    rng = np.random.default_rng(seed)
    win_idx = np.flatnonzero(tb.legal[WHITE] & (tb.dtm[WHITE] > 0))
    picks = rng.choice(win_idx, size=min(n_positions, len(win_idx)), replace=False)
    checked = 0
    for idx in picks:
        wk, bk, p = idx // 4096, (idx // 64) % 64, idx % 64
        expect = int(tb.dtm[WHITE, idx])
        board = _to_board(tb.kind, int(wk), int(bk), int(p), WHITE)
        plies = 0
        while not board.is_game_over():
            best_move, best_val = None, None
            for move in board.legal_moves:
                nb = board.copy(stack=False)
                nb.push(move)
                if nb.is_checkmate():
                    val = 0
                elif len(nb.piece_map()) < 3 or nb.is_stalemate():
                    val = 10_000  # draw: worst for white, best for black
                else:
                    sqs = {pc.piece_type: sq for sq, pc in nb.piece_map().items()}
                    wk2 = nb.king(chess.WHITE)
                    bk2 = nb.king(chess.BLACK)
                    p2 = next(
                        sq for sq, pc in nb.piece_map().items()
                        if pc.piece_type not in (chess.KING,)
                    )
                    stm2 = WHITE if nb.turn == chess.WHITE else BLACK
                    d = int(tb.dtm[stm2, state_index(wk2, bk2, p2)])
                    val = 10_000 if d < 0 else d
                if best_val is None or (
                    val < best_val if board.turn == chess.WHITE else val > best_val
                ):
                    best_val, best_move = val, move
            board.push(best_move)
            plies += 1
            if plies > expect:
                break
        if not board.is_checkmate() or plies != expect:
            return {
                "ok": False,
                "failed_at": {"wk": int(wk), "bk": int(bk), "p": int(p)},
                "expected_plies": expect,
                "got_plies": plies,
                "checked": checked,
            }
        checked += 1
    return {"ok": True, "checked": checked}
