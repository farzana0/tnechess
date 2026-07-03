"""Load the bundled games and annotations."""

from __future__ import annotations

import importlib.util
import io
import pathlib

import chess
import chess.pgn
import yaml

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"


def load_games() -> dict[str, dict]:
    """{game_id: {"title", "pgn", "game" (chess.pgn.Game), "boards", "moves"}}."""
    spec = importlib.util.spec_from_file_location("tenchess_games", DATA_DIR / "games.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = {}
    for key, entry in mod.GAMES.items():
        game = chess.pgn.read_game(io.StringIO(entry["pgn"]))
        if game is None or game.errors:
            raise ValueError(f"bundled PGN failed to parse: {key}: {game and game.errors}")
        board = game.board()
        boards = [board.copy()]
        moves = []
        for mv in game.mainline_moves():
            moves.append(mv)
            board.push(mv)
            boards.append(board.copy())
        out[key] = {
            "title": entry["title"],
            "pgn": entry["pgn"],
            "game": game,
            "boards": boards,
            "moves": moves,
        }
    return out


def load_annotations() -> dict[str, list[dict]]:
    """{game_id: [{"ply", "move", "description", "squares"}]}."""
    with open(DATA_DIR / "annotations.yaml") as fh:
        return yaml.safe_load(fh)
