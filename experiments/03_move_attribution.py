"""Move importance at the annotated key moments.

For each moment: Delta-value of every legal move under the combined heuristic,
and the rank of the actually played (annotated) move. If Stockfish is
installed, also the Spearman correlation with a shallow engine ranking
(optional; skipped gracefully otherwise).
"""

import numpy as np

from common import Timer, make_parser, save_csv, save_json

from tenchess import values
from tenchess.attribution import move_importance
from tenchess.data_io import load_annotations, load_games
from tenchess.stats import spearman


def main() -> None:
    args = make_parser(__doc__).parse_args()
    games = load_games()
    anns = load_annotations()
    engine = values.stockfish_available()

    rows, summary = [], []
    with Timer() as timer:
        for gkey, moments in anns.items():
            boards, moves = games[gkey]["boards"], games[gkey]["moves"]
            for m in moments:
                ply = m["ply"]
                board = boards[ply]
                played = moves[ply]
                moment_id = f"{gkey}@{ply}"
                ranked = move_importance(board, values.combined)
                for rank, r in enumerate(ranked, start=1):
                    rows.append({"moment": moment_id, "rank": rank, **r})
                played_rank = next(
                    i for i, r in enumerate(ranked, start=1) if r["uci"] == played.uci()
                )
                entry = {
                    "moment": moment_id,
                    "played_move": m["move"],
                    "played_rank": played_rank,
                    "n_legal": len(ranked),
                    "played_percentile": 1.0 - (played_rank - 1) / max(len(ranked) - 1, 1),
                }
                if engine:
                    engine_scores = {}
                    for r in ranked:
                        b = board.copy(stack=False)
                        b.push_uci(r["uci"])
                        sign = 1.0 if board.turn else -1.0
                        engine_scores[r["uci"]] = sign * values.stockfish_value(b, depth=6)
                    heur = np.array([r["delta"] for r in ranked])
                    eng = np.array([engine_scores[r["uci"]] for r in ranked])
                    entry["spearman_vs_engine"] = spearman(heur, eng)
                summary.append(entry)

    med = float(np.median([s["played_percentile"] for s in summary]))
    save_json(
        "03_move_attribution",
        {
            "elapsed_s": round(timer.elapsed, 2),
            "stockfish_used": engine,
            "note": None if engine else "stockfish not installed; engine comparison skipped",
            "per_moment": summary,
            "median_played_percentile": med,
        },
        seed=args.seed,
    )
    save_csv("03_move_deltas", rows)
    print(f"median percentile of the played famous move: {med:.3f} (stockfish={engine})")


if __name__ == "__main__":
    main()
