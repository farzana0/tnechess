import random

import chess
import numpy as np
import pytest

from tenchess.tensorize import (
    N_FLAT,
    SHAPE,
    apply_move_operator,
    board_key,
    detensorize,
    game_tensor,
    move_operator,
    move_tensor,
    tensorize,
)


def random_game_positions(seed: int, n_games: int, max_plies: int = 120):
    """Yield (board_before, move) pairs from random legal games."""
    rng = random.Random(seed)
    for _ in range(n_games):
        board = chess.Board()
        for _ in range(max_plies):
            moves = list(board.legal_moves)
            if not moves or board.is_game_over():
                break
            move = rng.choice(moves)
            yield board.copy(), move
            board.push(move)


def test_shape_and_dtype():
    x = tensorize(chess.Board())
    assert x.shape == SHAPE
    assert x.dtype == np.float32
    assert x.size == N_FLAT
    # exactly 32 pieces on the start position
    assert x[:, :, :12].sum() == 32


def test_roundtrip_500_positions():
    count = 0
    for board, _move in random_game_positions(seed=1, n_games=12):
        back = detensorize(tensorize(board))
        assert board_key(back) == board_key(board)
        count += 1
        if count >= 500:
            break
    assert count >= 500


def test_roundtrip_start_position():
    board = chess.Board()
    assert board_key(detensorize(tensorize(board))) == board_key(board)


def _assert_operator_consistent(board: chess.Board, move: chess.Move):
    a, b = move_operator(board, move)
    predicted = apply_move_operator(a, b, tensorize(board))
    nxt = board.copy()
    nxt.push(move)
    expected = tensorize(nxt)
    np.testing.assert_allclose(predicted, expected, atol=1e-6)


def test_move_operator_random_games():
    n = 0
    for board, move in random_game_positions(seed=2, n_games=8):
        _assert_operator_consistent(board, move)
        n += 1
        if n >= 400:
            break
    assert n >= 300  # random games occasionally end early


@pytest.mark.parametrize(
    "fen,uci",
    [
        # castling, both colors and sides
        ("r3k2r/pppq1ppp/2n2n2/3pp3/3PP3/2N2N2/PPPQ1PPP/R3K2R w KQkq - 4 8", "e1g1"),
        ("r3k2r/pppq1ppp/2n2n2/3pp3/3PP3/2N2N2/PPPQ1PPP/R3K2R w KQkq - 4 8", "e1c1"),
        ("r3k2r/pppq1ppp/2n2n2/3pp3/3PP3/2N2N2/PPPQ1PPP/R3K2R b KQkq - 4 8", "e8g8"),
        ("r3k2r/pppq1ppp/2n2n2/3pp3/3PP3/2N2N2/PPPQ1PPP/R3K2R b KQkq - 4 8", "e8c8"),
        # en passant capture
        ("rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3", "e5f6"),
        # double pawn push (creates ep square)
        ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", "e2e4"),
        # promotions, with and without capture
        ("8/2P5/8/8/8/1k6/5p2/1K6 w - - 0 1", "c7c8q"),
        ("8/2P5/8/8/8/1k6/5p2/1K6 b - - 0 1", "f2f1n"),
        ("1n6/2P5/8/8/8/1k6/8/1K6 w - - 0 1", "c7b8r"),
        # rook capture that revokes the opponent's castling right
        ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "a1a8"),
        # king move revoking both rights
        ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "e1e2"),
    ],
)
def test_move_operator_edge_cases(fen, uci):
    board = chess.Board(fen)
    move = chess.Move.from_uci(uci)
    assert move in board.legal_moves
    _assert_operator_consistent(board, move)


def test_game_and_move_tensors():
    board = chess.Board()
    moves = [chess.Move.from_uci(u) for u in ["e2e4", "e7e5", "g1f3"]]
    boards = [board.copy()]
    for m in moves:
        board.push(m)
        boards.append(board.copy())
    g = game_tensor(boards)
    assert g.shape == (4, 8, 8, 19)
    assert g.dtype == np.float32
    m = move_tensor(moves)
    assert m.shape == (3, 64, 64, 5)
    assert m.sum() == 3  # one-hot per ply
