"""CP decomposition of the game tensors; rank sweep; pre-registered H3 test.

H3: plies where the rank-4 CP temporal factors jump the most should coincide
with large |Δmaterial| moves more than uniformly random plies do.
Also decomposes the move tensor M (rank 4) for completeness, and includes the
cross-game stack (exploratory, not pre-registered).
"""

import numpy as np

from common import Timer, make_parser, save_csv, save_json

from tenchess import values
from tenchess.data_io import load_games
from tenchess.decomposition import cp_decompose, rank_sweep, temporal_peaks
from tenchess.stats import perm_test_peaks, stouffer
from tenchess.tensorize import game_tensor, move_tensor

H3_RANK = 4
SWEEP = range(2, 9)


def main() -> None:
    args = make_parser(__doc__).parse_args()
    games = load_games()

    sweep_rows, factor_rows, h3_tests, summaries = [], [], [], {}
    with Timer() as timer:
        for gkey, g in games.items():
            boards, moves = g["boards"], g["moves"]
            gt = game_tensor(boards)
            errs = rank_sweep(gt, ranks=SWEEP, seed=args.seed)
            for r, e in errs.items():
                sweep_rows.append({"game": gkey, "rank": r, "rel_error": e})

            weights, factors, rel = cp_decompose(gt, rank=H3_RANK, seed=args.seed)
            temporal = factors[0]  # (T, R)
            mats = np.array([values.material(b) for b in boards])
            abs_deltas = np.abs(np.diff(mats))
            peaks = temporal_peaks(temporal)
            test = perm_test_peaks(
                peaks, abs_deltas, n_perm=1000, rng=np.random.default_rng(args.seed)
            )
            test["game"] = gkey
            test["peak_plies"] = peaks
            h3_tests.append(test)

            for t in range(temporal.shape[0]):
                row = {"game": gkey, "ply": t, "material": float(mats[t])}
                for r in range(H3_RANK):
                    row[f"factor_{r}"] = float(temporal[t, r])
                factor_rows.append(row)

            _, _, mrel = cp_decompose(move_tensor(moves), rank=H3_RANK, seed=args.seed)
            summaries[gkey] = {
                "plies": len(moves),
                "cp_rank4_rel_error": rel,
                "move_tensor_rank4_rel_error": mrel,
                "peak_plies": peaks,
            }

        # exploratory: all games stacked on a common (truncated) length
        min_t = min(len(g["boards"]) for g in games.values())
        stack = np.stack(
            [game_tensor(g["boards"][:min_t]) for g in games.values()], axis=0
        )
        _, sfactors, srel = cp_decompose(stack, rank=H3_RANK, seed=args.seed)

    results = {
        "elapsed_s": round(timer.elapsed, 2),
        "h3_rank": H3_RANK,
        "per_game": summaries,
        "H3": {
            "per_game": h3_tests,
            "stouffer": stouffer([t["p"] for t in h3_tests]),
            "mean_observed": float(np.mean([t["observed"] for t in h3_tests])),
            "mean_null": float(np.mean([t["null_mean"] for t in h3_tests])),
        },
        "exploratory_cross_game": {
            "note": "NOT pre-registered; shared spatial components across games",
            "stack_shape": list(stack.shape),
            "rank4_rel_error": srel,
        },
    }
    save_json("04_cp", results, seed=args.seed)
    save_csv("04_rank_sweep", sweep_rows)
    save_csv("04_temporal_factors", factor_rows)
    print(
        f"H3 Stouffer p={results['H3']['stouffer']['p']:.4g} "
        f"(observed mean |dMat| at peaks {results['H3']['mean_observed']:.3f} "
        f"vs null {results['H3']['mean_null']:.3f})"
    )


if __name__ == "__main__":
    main()
