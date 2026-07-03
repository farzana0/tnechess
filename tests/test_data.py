import chess

from tenchess.data_io import load_annotations, load_games


def test_games_parse_and_are_legal():
    games = load_games()
    assert 6 <= len(games) <= 10
    for key, g in games.items():
        assert len(g["moves"]) >= 13, key
        assert len(g["boards"]) == len(g["moves"]) + 1


def test_annotations_reference_real_moments():
    games = load_games()
    anns = load_annotations()
    assert set(anns) == set(games)
    for key, moments in anns.items():
        assert 2 <= len(moments) <= 3, key
        boards = games[key]["boards"]
        moves = games[key]["moves"]
        for m in moments:
            ply = m["ply"]
            assert 0 <= ply < len(moves), (key, ply)
            board = boards[ply]
            # the annotated famous move must be the move actually played there
            assert board.san(moves[ply]) == m["move"], (key, ply, m["move"])
            for sq in m["squares"]:
                chess.parse_square(sq)  # raises if not a real square
