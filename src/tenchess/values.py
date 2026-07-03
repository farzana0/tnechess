"""Value functions: board -> float, all from White's perspective, all pure.

These are deliberately cheap heuristics (this project probes attribution
methods, not chess strength). All functions tolerate boards produced by the
masking machinery, including boards with missing pieces; king-dependent terms
return 0 contribution for a side without a king (masking never removes kings,
but tests exercise the degenerate case).
"""

from __future__ import annotations

import hashlib
import shutil

import chess

PIECE_VALUES = {
    chess.PAWN: 1.0,
    chess.KNIGHT: 3.0,
    chess.BISHOP: 3.0,
    chess.ROOK: 5.0,
    chess.QUEEN: 9.0,
    chess.KING: 0.0,
}


def material(board: chess.Board) -> float:
    """Material balance in pawns, White minus Black."""
    total = 0.0
    for piece in board.piece_map().values():
        val = PIECE_VALUES[piece.piece_type]
        total += val if piece.color == chess.WHITE else -val
    return total


def _legal_move_count(board: chess.Board, color: bool) -> int:
    if board.turn == color:
        return board.legal_moves.count()
    b = board.copy(stack=False)
    b.turn = color
    b.ep_square = None  # ep squares are meaningless after a turn flip
    return b.legal_moves.count()


def mobility(board: chess.Board) -> float:
    """Legal-move-count difference, scaled to roughly pawn units (x0.1)."""
    return 0.1 * (
        _legal_move_count(board, chess.WHITE) - _legal_move_count(board, chess.BLACK)
    )


def _king_zone(king_sq: int) -> list[int]:
    kf, kr = chess.square_file(king_sq), chess.square_rank(king_sq)
    zone = []
    for df in (-1, 0, 1):
        for dr in (-1, 0, 1):
            f, r = kf + df, kr + dr
            if 0 <= f < 8 and 0 <= r < 8:
                zone.append(chess.square(f, r))
    return zone


def _king_safety_side(board: chess.Board, color: bool) -> float:
    king_sq = board.king(color)
    if king_sq is None:
        return 0.0
    kf, kr = chess.square_file(king_sq), chess.square_rank(king_sq)
    forward = 1 if color == chess.WHITE else -1
    shield = 0
    for df in (-1, 0, 1):
        f, r = kf + df, kr + forward
        if 0 <= f < 8 and 0 <= r < 8:
            piece = board.piece_at(chess.square(f, r))
            if piece and piece.piece_type == chess.PAWN and piece.color == color:
                shield += 1
    attackers = 0
    enemy = not color
    for sq in _king_zone(king_sq):
        attackers += len(board.attackers(enemy, sq))
    return 0.3 * shield - 0.15 * attackers


def king_safety(board: chess.Board) -> float:
    """Pawn-shield minus king-zone-attacker proxy, White minus Black."""
    return _king_safety_side(board, chess.WHITE) - _king_safety_side(board, chess.BLACK)


def combined(board: chess.Board) -> float:
    """Hand-tuned blend: material dominates, mobility and king safety modulate."""
    return material(board) + 0.5 * mobility(board) + king_safety(board)


def random_value(board: chess.Board, seed: int = 0) -> float:
    """Seeded random value in [-3, 3], deterministic per (position, seed).

    Negative control: carries no chess information, but is a fixed function of
    the position so coalition games are well-defined.
    """
    key = f"{board.board_fen()} {int(board.turn)} {seed}".encode()
    h = hashlib.sha256(key).digest()
    u = int.from_bytes(h[:8], "big") / 2**64
    return 6.0 * u - 3.0


def stockfish_available() -> bool:
    return shutil.which("stockfish") is not None


def stockfish_value(board: chess.Board, depth: int = 8) -> float:
    """Engine eval in pawns (White's perspective). Raises if not installed."""
    if not stockfish_available():
        raise RuntimeError("stockfish is not installed; skip engine experiments")
    import chess.engine

    with chess.engine.SimpleEngine.popen_uci("stockfish") as engine:
        info = engine.analyse(board, chess.engine.Limit(depth=depth))
        score = info["score"].white().score(mate_score=10000)
        return max(-30.0, min(30.0, score / 100.0))


VALUE_FUNCTIONS = {
    "material": material,
    "mobility": mobility,
    "king_safety": king_safety,
    "combined": combined,
    "random": random_value,
}
