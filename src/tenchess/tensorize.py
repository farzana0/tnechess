"""Board, move, and game tensors.

Channel layout of the board tensor X in R^{8 x 8 x 19} (dtype float32).
Rows index ranks (row 0 = rank 1, White's back rank), columns index files
(col 0 = file a). Channels:

    0..5   white pieces, one-hot occupancy: P, N, B, R, Q, K
    6..11  black pieces, one-hot occupancy: p, n, b, r, q, k
    12     side to move: constant plane of 1s if White to move, else 0s
    13     White kingside castling right (constant plane)
    14     White queenside castling right
    15     black kingside castling right
    16     black queenside castling right
    17     en-passant target square, one-hot (as tracked by python-chess:
           set after any double pawn push)
    18     halfmove clock / 100, constant plane

The fullmove number is deliberately not encoded (no positional content);
`detensorize` therefore recovers every board field except that counter.
"""

from __future__ import annotations

import chess
import numpy as np
from scipy import sparse

N_CHANNELS = 19
SHAPE = (8, 8, N_CHANNELS)
N_FLAT = 8 * 8 * N_CHANNELS

_PIECE_ORDER = [
    chess.PAWN,
    chess.KNIGHT,
    chess.BISHOP,
    chess.ROOK,
    chess.QUEEN,
    chess.KING,
]
_CASTLING_CHANNELS = {
    (chess.WHITE, "K"): 13,
    (chess.WHITE, "Q"): 14,
    (chess.BLACK, "K"): 15,
    (chess.BLACK, "Q"): 16,
}


def piece_channel(piece_type: int, color: bool) -> int:
    """Channel index for a piece type/color pair."""
    base = 0 if color == chess.WHITE else 6
    return base + _PIECE_ORDER.index(piece_type)


def square_rc(square: int) -> tuple[int, int]:
    """(row, col) of a python-chess square index; row 0 = rank 1."""
    return chess.square_rank(square), chess.square_file(square)


def flat_index(channel: int, square: int) -> int:
    """Index into vec(X) for (channel, square); vec uses C-order of (8,8,19)."""
    r, c = square_rc(square)
    return (r * 8 + c) * N_CHANNELS + channel


def tensorize(board: chess.Board) -> np.ndarray:
    """Board -> X in R^{8x8x19}, float32."""
    x = np.zeros(SHAPE, dtype=np.float32)
    for square, piece in board.piece_map().items():
        r, c = square_rc(square)
        x[r, c, piece_channel(piece.piece_type, piece.color)] = 1.0
    if board.turn == chess.WHITE:
        x[:, :, 12] = 1.0
    if board.has_kingside_castling_rights(chess.WHITE):
        x[:, :, 13] = 1.0
    if board.has_queenside_castling_rights(chess.WHITE):
        x[:, :, 14] = 1.0
    if board.has_kingside_castling_rights(chess.BLACK):
        x[:, :, 15] = 1.0
    if board.has_queenside_castling_rights(chess.BLACK):
        x[:, :, 16] = 1.0
    if board.ep_square is not None:
        r, c = square_rc(board.ep_square)
        x[r, c, 17] = 1.0
    x[:, :, 18] = board.halfmove_clock / 100.0
    return x


def detensorize(x: np.ndarray) -> chess.Board:
    """Inverse of `tensorize` (fullmove number defaults to 1)."""
    board = chess.Board(fen=None)  # empty board
    for r in range(8):
        for c in range(8):
            for k in range(12):
                if x[r, c, k] > 0.5:
                    color = chess.WHITE if k < 6 else chess.BLACK
                    ptype = _PIECE_ORDER[k % 6]
                    board.set_piece_at(chess.square(c, r), chess.Piece(ptype, color))
    board.turn = chess.WHITE if x[0, 0, 12] > 0.5 else chess.BLACK
    castling = ""
    if x[0, 0, 13] > 0.5:
        castling += "K"
    if x[0, 0, 14] > 0.5:
        castling += "Q"
    if x[0, 0, 15] > 0.5:
        castling += "k"
    if x[0, 0, 16] > 0.5:
        castling += "q"
    board.set_castling_fen(castling or "-")
    ep = np.argwhere(x[:, :, 17] > 0.5)
    board.ep_square = chess.square(int(ep[0][1]), int(ep[0][0])) if len(ep) else None
    board.halfmove_clock = int(round(float(x[0, 0, 18]) * 100.0))
    return board


def board_key(board: chess.Board) -> tuple:
    """All board state encoded by the tensor, for exact roundtrip comparison."""
    return (
        board.board_fen(),
        board.turn,
        board.castling_rights,
        board.ep_square,
        board.halfmove_clock,
    )


def move_operator(board: chess.Board, move: chess.Move) -> tuple[sparse.csr_matrix, np.ndarray]:
    """Sparse affine operator (A, b) with vec(X_{t+1}) = A @ vec(X_t) + b.

    A is (1216, 1216) sparse, b dense. The operator is affine rather than
    linear because the side-to-move flip, en-passant reset, and halfmove-clock
    update need constant terms. A and b are constructed from the move plus the
    minimal local context that determines the transformation (piece type on the
    from-square, capture/castling/en-passant flags, revoked castling rights) --
    NOT from the successor tensor, so the consistency test in
    tests/test_tensorize.py is a genuine algebraic check.
    """
    piece = board.piece_at(move.from_square)
    if piece is None:
        raise ValueError(f"no piece on {chess.square_name(move.from_square)}")
    color = piece.color

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    b = np.zeros(N_FLAT, dtype=np.float32)

    # Squares whose piece content this move touches.
    touched = {move.from_square, move.to_square}
    rook_from = rook_to = None
    if board.is_castling(move):
        back = 0 if color == chess.WHITE else 7
        if board.is_kingside_castling(move):
            rook_from, rook_to = chess.square(7, back), chess.square(5, back)
        else:
            rook_from, rook_to = chess.square(0, back), chess.square(3, back)
        touched |= {rook_from, rook_to}
    ep_captured = None
    if board.is_en_passant(move):
        ep_captured = move.to_square + (-8 if color == chess.WHITE else 8)
        touched.add(ep_captured)

    # Identity on piece channels of untouched squares.
    for sq in chess.SQUARES:
        if sq in touched:
            continue
        for k in range(12):
            idx = flat_index(k, sq)
            rows.append(idx)
            cols.append(idx)
            vals.append(1.0)
    # Touched squares: from-square, ep-captured square, rook-from all become
    # empty (no incoming entries). The to-square receives only the mover.
    src_channel = piece_channel(piece.piece_type, color)
    dst_channel = (
        piece_channel(move.promotion, color) if move.promotion else src_channel
    )
    rows.append(flat_index(dst_channel, move.to_square))
    cols.append(flat_index(src_channel, move.from_square))
    vals.append(1.0)
    if rook_from is not None:
        rk = piece_channel(chess.ROOK, color)
        rows.append(flat_index(rk, rook_to))
        cols.append(flat_index(rk, rook_from))
        vals.append(1.0)

    # Side to move flips: new = 1 - old on channel 12.
    for sq in chess.SQUARES:
        idx = flat_index(12, sq)
        rows.append(idx)
        cols.append(idx)
        vals.append(-1.0)
        b[idx] += 1.0

    # Castling rights: retained unless revoked by this move.
    revoked = set()
    if piece.piece_type == chess.KING:
        revoked |= {(color, "K"), (color, "Q")}
    corners = {
        chess.H1: (chess.WHITE, "K"),
        chess.A1: (chess.WHITE, "Q"),
        chess.H8: (chess.BLACK, "K"),
        chess.A8: (chess.BLACK, "Q"),
    }
    for sq in (move.from_square, move.to_square):
        if sq in corners:
            revoked.add(corners[sq])
    for key, ch in _CASTLING_CHANNELS.items():
        if key in revoked:
            continue  # channel zeroed: no entries
        for sq in chess.SQUARES:
            idx = flat_index(ch, sq)
            rows.append(idx)
            cols.append(idx)
            vals.append(1.0)

    # En passant channel: always cleared; set anew after a double pawn push.
    is_double_push = piece.piece_type == chess.PAWN and abs(
        chess.square_rank(move.to_square) - chess.square_rank(move.from_square)
    ) == 2
    if is_double_push:
        ep_sq = (move.from_square + move.to_square) // 2
        b[flat_index(17, ep_sq)] = 1.0

    # Halfmove clock: reset on pawn move or capture, else +0.01 on all entries.
    if piece.piece_type != chess.PAWN and not board.is_capture(move):
        for sq in chess.SQUARES:
            idx = flat_index(18, sq)
            rows.append(idx)
            cols.append(idx)
            vals.append(1.0)
            b[idx] += 0.01

    a = sparse.csr_matrix(
        (np.array(vals, dtype=np.float32), (rows, cols)), shape=(N_FLAT, N_FLAT)
    )
    return a, b


def apply_move_operator(
    a: sparse.csr_matrix, b: np.ndarray, x: np.ndarray
) -> np.ndarray:
    """vec -> apply -> reshape back to (8, 8, 19)."""
    return (a @ x.reshape(-1) + b).reshape(SHAPE).astype(np.float32)


def game_boards(game: "chess.pgn.Game") -> list[chess.Board]:
    """All positions of a game, initial position included (length T = plies+1)."""
    board = game.board()
    boards = [board.copy()]
    for move in game.mainline_moves():
        board.push(move)
        boards.append(board.copy())
    return boards


def game_tensor(boards: list[chess.Board]) -> np.ndarray:
    """Game stack G in R^{T x 8 x 8 x 19}."""
    return np.stack([tensorize(b) for b in boards], axis=0)


N_PROMO = 5  # none, N, B, R, Q
_PROMO_INDEX = {None: 0, chess.KNIGHT: 1, chess.BISHOP: 2, chess.ROOK: 3, chess.QUEEN: 4}


def move_tensor(moves: list[chess.Move]) -> np.ndarray:
    """Move tensor M in R^{T x 64 x 64 x 5}, one-hot per ply."""
    m = np.zeros((len(moves), 64, 64, N_PROMO), dtype=np.float32)
    for t, mv in enumerate(moves):
        m[t, mv.from_square, mv.to_square, _PROMO_INDEX[mv.promotion]] = 1.0
    return m
