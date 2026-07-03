"""Exploratory analyses — NOT pre-registered. Run after 02 and 04.

1. H1 aggregate mean-overlap test: the pre-registered Stouffer aggregation is
   dominated by moments with exactly zero overlap (discrete p = 1 maps to a
   large negative z). As a post-hoc check, test the *mean* top-k overlap across
   all 15 moments against the null distribution of the mean of 15 random draws.
2. H3 peak audit: at the plies where CP temporal factors jump the most, what
   actually changed on the board (capture? castling? check?), to explain the
   pre-registered H3 failure.
"""

import json

import numpy as np

from common import Timer, make_parser, save_json

from tenchess.data_io import load_annotations, load_games

N_PERM = 10000


def main() -> None:
    args = make_parser(__doc__).parse_args()
    rng = np.random.default_rng(args.seed)
    with open("results/02_attribution.json") as fh:
        r02 = json.load(fh)
    with open("results/04_cp.json") as fh:
        r04 = json.load(fh)

    with Timer() as timer:
        # 1. aggregate mean-overlap permutation test (combined and random fns)
        agg = {}
        for key in ("H1_tnshap", "H2_tnshap_random_control"):
            per = r02[key]["per_moment"]
            obs_mean = float(np.mean([t["observed"] for t in per]))
            # exact null per moment: overlap*k ~ Hypergeometric(m hits in n, draw k)
            params = []
            for t in per:
                n = t["n_players"]
                m = int(round(t["null_mean"] * n))  # |annotated ∩ players|
                params.append((m, n - m, t["k"]))
            null_means = np.zeros(N_PERM)
            for i in range(N_PERM):
                draws = [rng.hypergeometric(m, rest, k) / k for m, rest, k in params]
                null_means[i] = float(np.mean(draws))
            p = (1.0 + float((null_means >= obs_mean).sum())) / (1.0 + N_PERM)
            agg[key] = {
                "observed_mean_overlap": obs_mean,
                "null_mean_of_means": float(null_means.mean()),
                "null_q975": float(np.quantile(null_means, 0.975)),
                "p_one_sided": p,
            }

        # 2. what happens at the H3 peak plies?
        games = load_games()
        audits = {}
        for gkey, info in r04["per_game"].items():
            boards, moves = games[gkey]["boards"], games[gkey]["moves"]
            rows = []
            for ply in info["peak_plies"]:
                move = moves[ply - 1]
                board = boards[ply - 1]
                rows.append(
                    {
                        "ply": ply,
                        "san": board.san(move),
                        "is_capture": board.is_capture(move),
                        "is_castling": board.is_castling(move),
                        "gives_check": board.gives_check(move),
                        "is_pawn_move": board.piece_at(move.from_square).piece_type == 1,
                    }
                )
            audits[gkey] = rows
        flat = [r for rows in audits.values() for r in rows]
        frac = {
            k: float(np.mean([r[k] for r in flat]))
            for k in ("is_capture", "is_castling", "gives_check", "is_pawn_move")
        }

    save_json(
        "06_exploratory",
        {
            "note": "EXPLORATORY, not pre-registered",
            "elapsed_s": round(timer.elapsed, 2),
            "aggregate_overlap_tests": agg,
            "h3_peak_audit": audits,
            "h3_peak_event_fractions": frac,
        },
        seed=args.seed,
    )
    print("aggregate overlap:", {k: round(v["p_one_sided"], 4) for k, v in agg.items()})
    print("peak-ply event fractions:", frac)


if __name__ == "__main__":
    main()
