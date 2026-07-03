"""Tensorize the bundled games; sanity summaries and material trajectories.

Also re-verifies, on the real (non-random) games, that the sparse affine move
operator reproduces every successor tensor exactly.
"""

import numpy as np

from common import Timer, make_parser, save_csv, save_json

from tenchess import values
from tenchess.data_io import load_games
from tenchess.tensorize import (
    apply_move_operator,
    game_tensor,
    move_operator,
    move_tensor,
    tensorize,
)


def main() -> None:
    args = make_parser(__doc__).parse_args()
    games = load_games()
    summary = {}
    rows = []
    with Timer() as timer:
        for key, g in games.items():
            boards, moves = g["boards"], g["moves"]
            gt = game_tensor(boards)
            mt = move_tensor(moves)
            max_op_err = 0.0
            for board, move in zip(boards[:-1], moves):
                a, b = move_operator(board, move)
                pred = apply_move_operator(a, b, tensorize(board))
                nxt = board.copy()
                nxt.push(move)
                max_op_err = max(
                    max_op_err, float(np.abs(pred - tensorize(nxt)).max())
                )
            mats = [values.material(b) for b in boards]
            for t, m in enumerate(mats):
                rows.append({"game": key, "ply": t, "material": m})
            summary[key] = {
                "title": g["title"],
                "plies": len(moves),
                "game_tensor_shape": list(gt.shape),
                "move_tensor_shape": list(mt.shape),
                "nonzeros_game_tensor": int((gt != 0).sum()),
                "max_move_operator_error": max_op_err,
                "final_material": mats[-1],
            }
    save_json(
        "01_tensorize",
        {"elapsed_s": round(timer.elapsed, 2), "games": summary},
        seed=args.seed,
    )
    save_csv("01_material_trajectories", rows)
    worst = max(s["max_move_operator_error"] for s in summary.values())
    print(f"max move-operator error across all real games: {worst:g}")
    assert worst < 1e-6


if __name__ == "__main__":
    main()
