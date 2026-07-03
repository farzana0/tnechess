"""Square attributions on the annotated key positions.

Computes, for every annotated moment:
  - MC Shapley (with SEs) for all 5 value functions x all 3 baselines;
  - the TN-SHAP surrogate attribution (combined value fn, empty baseline),
    with train/holdout R^2;
and the pre-registered statistics for H1 (concentration on tactic squares),
H2 (random-value negative control) and H4 (baseline stability).
Budgets follow experiments/PREREGISTRATION.md.
"""

import zlib

import chess
import numpy as np

from common import Timer, make_parser, save_csv, save_json

from tenchess import values
from tenchess.attribution import BASELINES, CoalitionGame, mc_shapley, tn_shap
from tenchess.data_io import load_annotations, load_games
from tenchess.stats import perm_test_topk, spearman, stouffer

N_PERMUTATIONS = 100
N_PERM_TEST = 1000
SURROGATE_RANK = 4
SURROGATE_TRAIN = 1500


def main() -> None:
    ap = make_parser(__doc__)
    ap.add_argument("--mc-permutations", type=int, default=N_PERMUTATIONS)
    ap.add_argument("--surrogate-train", type=int, default=SURROGATE_TRAIN)
    args = ap.parse_args()
    games = load_games()
    anns = load_annotations()

    attr_rows = []
    h1_tests, h1_mc_tests, h2_tests, h2_mc_tests = [], [], [], []
    h4_rows = []
    surrogate_fidelity = []
    moment_index = []

    with Timer() as timer:
        for gkey, moments in anns.items():
            boards = games[gkey]["boards"]
            for m in moments:
                ply = m["ply"]
                board = boards[ply]
                moment_id = f"{gkey}@{ply}"
                annotated = {chess.parse_square(s) for s in m["squares"]}
                k = len(annotated)
                moment_index.append(
                    {
                        "moment": moment_id,
                        "move": m["move"],
                        "fen": board.fen(),
                        "annotated": ",".join(sorted(m["squares"])),
                    }
                )

                mc_by = {}
                for vname, vfn in values.VALUE_FUNCTIONS.items():
                    vf = (lambda b, f=vfn: f(b, seed=args.seed)) if vname == "random" else vfn
                    for baseline in BASELINES:
                        rng = np.random.default_rng(
                            [args.seed, zlib.crc32(moment_id.encode()), zlib.crc32((vname + baseline).encode())]
                        )
                        game = CoalitionGame(
                            board, vf, baseline=baseline,
                            context_boards=boards, rng=rng,
                        )
                        attr = mc_shapley(game, args.mc_permutations, rng=rng)
                        mc_by[(vname, baseline)] = attr
                        for row in attr.as_rows():
                            attr_rows.append(
                                {
                                    "moment": moment_id,
                                    "method": "mc",
                                    "value_fn": vname,
                                    "baseline": baseline,
                                    **row,
                                }
                            )

                # TN-SHAP surrogate: primary H1/H2 statistic
                for vname in ("combined", "random"):
                    vfn = values.VALUE_FUNCTIONS[vname]
                    vf = (lambda b, f=vfn: f(b, seed=args.seed)) if vname == "random" else vfn
                    rng = np.random.default_rng(
                        [args.seed, zlib.crc32(moment_id.encode()), zlib.crc32(("tnshap" + vname).encode())]
                    )
                    game = CoalitionGame(board, vf, baseline="empty", rng=rng)
                    attr, info = tn_shap(
                        game, rank=SURROGATE_RANK, n_train=args.surrogate_train, rng=rng
                    )
                    surrogate_fidelity.append(
                        {"moment": moment_id, "value_fn": vname, **info}
                    )
                    for row in attr.as_rows():
                        attr_rows.append(
                            {
                                "moment": moment_id,
                                "method": "tnshap",
                                "value_fn": vname,
                                "baseline": "empty",
                                **row,
                            }
                        )
                    test = perm_test_topk(
                        attr.ranking(), annotated, game.players, k,
                        n_perm=N_PERM_TEST, rng=np.random.default_rng(args.seed),
                    )
                    test["moment"] = moment_id
                    (h1_tests if vname == "combined" else h2_tests).append(test)

                # MC check for H1/H2 on the same config
                for vname, store in (("combined", h1_mc_tests), ("random", h2_mc_tests)):
                    attr = mc_by[(vname, "empty")]
                    test = perm_test_topk(
                        attr.ranking(), annotated, attr.squares, k,
                        n_perm=N_PERM_TEST, rng=np.random.default_rng(args.seed + 1),
                    )
                    test["moment"] = moment_id
                    store.append(test)

                # H4: baseline stability of |phi| rankings (combined value fn)
                pairs = [("empty", "modal"), ("empty", "permute"), ("modal", "permute")]
                for b1, b2 in pairs:
                    rho = spearman(
                        np.abs(mc_by[("combined", b1)].phi),
                        np.abs(mc_by[("combined", b2)].phi),
                    )
                    h4_rows.append(
                        {"moment": moment_id, "pair": f"{b1}-{b2}", "rho": rho}
                    )

    h4_mean = float(np.mean([r["rho"] for r in h4_rows]))
    results = {
        "elapsed_s": round(timer.elapsed, 2),
        "budgets": {
            "mc_permutations": args.mc_permutations,
            "surrogate_rank": SURROGATE_RANK,
            "surrogate_train": args.surrogate_train,
            "perm_test_n": N_PERM_TEST,
        },
        "moments": moment_index,
        "H1_tnshap": {
            "per_moment": h1_tests,
            "stouffer": stouffer([t["p"] for t in h1_tests]),
            "mean_observed_overlap": float(np.mean([t["observed"] for t in h1_tests])),
            "mean_null_overlap": float(np.mean([t["null_mean"] for t in h1_tests])),
        },
        "H1_mc_check": {
            "per_moment": h1_mc_tests,
            "stouffer": stouffer([t["p"] for t in h1_mc_tests]),
            "mean_observed_overlap": float(np.mean([t["observed"] for t in h1_mc_tests])),
        },
        "H2_tnshap_random_control": {
            "per_moment": h2_tests,
            "stouffer": stouffer([t["p"] for t in h2_tests]),
            "mean_observed_overlap": float(np.mean([t["observed"] for t in h2_tests])),
            "mean_null_overlap": float(np.mean([t["null_mean"] for t in h2_tests])),
        },
        "H2_mc_check": {
            "per_moment": h2_mc_tests,
            "stouffer": stouffer([t["p"] for t in h2_mc_tests]),
            "mean_observed_overlap": float(np.mean([t["observed"] for t in h2_mc_tests])),
        },
        "H4_baseline_stability": {
            "per_pair": h4_rows,
            "mean_rho": h4_mean,
            "threshold": 0.5,
            "stable": h4_mean > 0.5,
        },
        "surrogate_fidelity": surrogate_fidelity,
    }
    save_json("02_attribution", results, seed=args.seed)
    save_csv("02_attributions", attr_rows)
    print(
        f"H1 (tnshap) Stouffer p={results['H1_tnshap']['stouffer']['p']:.4g}, "
        f"H2 control p={results['H2_tnshap_random_control']['stouffer']['p']:.4g}, "
        f"H4 mean rho={h4_mean:.3f}"
    )


if __name__ == "__main__":
    main()
