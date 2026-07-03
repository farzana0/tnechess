import chess
import pytest

from tenchess import values


def test_material_start_and_known():
    assert values.material(chess.Board()) == 0.0
    # White up a queen for a rook
    board = chess.Board("4k3/8/8/8/8/8/8/Q3K3 w - - 0 1")
    assert values.material(board) == 9.0
    board = chess.Board("r3k3/8/8/8/8/8/8/4K3 w - - 0 1")
    assert values.material(board) == -5.0


def test_mobility_symmetric_at_start():
    assert values.mobility(chess.Board()) == 0.0


def test_king_safety_prefers_shielded_king():
    shielded = chess.Board("4k3/8/8/8/8/8/5PPP/6K1 w - - 0 1")
    bare = chess.Board("4k3/8/8/8/8/8/8/6K1 w - - 0 1")
    assert values.king_safety(shielded) > values.king_safety(bare)


def test_values_are_pure():
    board = chess.Board()
    fen = board.fen()
    for name, fn in values.VALUE_FUNCTIONS.items():
        v1, v2 = fn(board), fn(board)
        assert v1 == v2, name
        assert board.fen() == fen, name


def test_random_value_seeded_and_bounded():
    b1, b2 = chess.Board(), chess.Board()
    assert values.random_value(b1, 0) == values.random_value(b2, 0)
    assert values.random_value(b1, 0) != values.random_value(b1, 1)
    b2.push_san("e4")
    assert values.random_value(b1, 0) != values.random_value(b2, 0)
    assert -3.0 <= values.random_value(b1, 0) <= 3.0


def test_values_tolerate_kingless_boards():
    board = chess.Board("8/8/8/3q4/8/8/3Q4/8 w - - 0 1")
    for name, fn in values.VALUE_FUNCTIONS.items():
        fn(board)  # must not raise


def test_stockfish_wrapper_skips_gracefully():
    if values.stockfish_available():
        pytest.skip("stockfish present; wrapper exercised in experiments")
    with pytest.raises(RuntimeError):
        values.stockfish_value(chess.Board())
