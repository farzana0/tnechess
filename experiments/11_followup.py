"""Follow-up experiments F1-F4 (experiments/PREREG_FOLLOWUP.md).

F1: corrected within-position star-permutation null for the fork detection
    tests, re-analyzing the exact same positions as 08 (FEN-verified);
    B2 re-analyzed with an exact percentile statistic. Both nulls side by side.
F2: the fork triangle at third order.
F3: skewers — a value-reversed aligned triple; order-3 vs order-2.
F4: pin recovery across value functions and oracle depths.
"""

import csv
import math
from itertools import combinations

import chess
import numpy as np
from scipy import stats as sps

from common import Timer, make_parser, save_csv, save_json

from tenchess import values
from tenchess.tactics import (
    coalition_table,
    exact_sii_pairs,
    exact_sii_triples,
    generate_fork,
    generate_pin,
    generate_skewer,
    lookahead_value,
)

N_POSITIONS = 50
MAX_ATTEMPTS = 10_000
TOP_K = 3
N_SIM = 10_000


def gen_batch(gen, rng, n=N_POSITIONS):
    out = []
    for _ in range(MAX_ATTEMPTS):
        item = gen(rng)
        if item is not None:
            out.append(item)
            if len(out) >= n:
                break
    return out


def vfns(seed):
    return {
        "lookahead2": lambda b: lookahead_value(b, 2),
        "combined_static": values.combined,
        "random": lambda b: values.random_value(b, seed=seed),
        "lookahead1": lambda b: lookahead_value(b, 1),
        "lookahead3": lambda b: lookahead_value(b, 3),
    }


# ---------------------------------------------------------------- F1 nulls


def pair_analysis(board, center, partners, value_fn):
    """Ranks/percentiles of the true star pairs, plus star-null detection p0."""
    players, table = coalition_table(board, value_fn)
    n = len(players)
    sii = exact_sii_pairs(table, n)
    ranked = sorted(sii, key=lambda k: -abs(sii[k]))
    top = {tuple(sorted(p)) for p in ranked[:TOP_K]}
    idx = {sq: i for i, sq in enumerate(players)}
    rank_of = {tuple(sorted(p)): r for r, p in enumerate(ranked, start=1)}
    true_pairs = [tuple(sorted((idx[center], idx[t]))) for t in partners]
    detected = all(tp in top for tp in true_pairs)
    # exact star-permutation null: P(detection) over all stars (i, {j, k})
    hits = total = 0
    for i in range(n):
        rest = [j for j in range(n) if j != i]
        for j, k in combinations(rest, 2):
            total += 1
            if (tuple(sorted((i, j))) in top) and (tuple(sorted((i, k))) in top):
                hits += 1
    p0_star = hits / total
    n_pairs = len(sii)
    p0_old = (n_pairs - 2) / math.comb(n_pairs, TOP_K)
    return {
        "detected": detected,
        "true_ranks": sorted(rank_of[tp] for tp in true_pairs),
        "p0_star": p0_star,
        "p0_old": p0_old,
        "n_pairs": n_pairs,
        "players": players,
        "table": table,
        "idx": idx,
    }


def poisson_binomial_p(p0s, observed, rng):
    sims = (rng.random((N_SIM, len(p0s))) < np.array(p0s)).sum(axis=1)
    return (1.0 + float((sims >= observed).sum())) / (1.0 + N_SIM)


def triple_analysis(table, n, idx, triple_squares):
    """Exact percentile and above-median hit of a true triple."""
    sii3 = exact_sii_triples(table, n)
    true_t = tuple(sorted(idx[s] for s in triple_squares))
    vals = np.array([abs(v) for v in sii3.values()])
    tv = abs(sii3[true_t])
    pct = float((vals <= tv).mean())
    return {"hit": bool(tv > float(np.median(vals))), "percentile": pct,
            "n_triples": len(sii3)}


def percentile_null_p(n_triples_list, observed_mean, rng):
    """Null: the true triple gets a uniform rank among the position's triples."""
    sims = np.zeros(N_SIM)
    arr = np.array(n_triples_list)
    for s in range(N_SIM):
        ranks = rng.integers(1, arr + 1)
        sims[s] = float((ranks / arr).mean())
    return (1.0 + float((sims >= observed_mean).sum())) / (1.0 + N_SIM)


def pair_percentile(table, n, idx, pair_squares):
    sii = exact_sii_pairs(table, n)
    true_p = tuple(sorted(idx[s] for s in pair_squares))
    vals = np.array([abs(v) for v in sii.values()])
    tv = abs(sii[true_p])
    return {"hit": bool(tv > float(np.median(vals))), "percentile": float((vals <= tv).mean())}


def main() -> None:
    args = make_parser(__doc__).parse_args()
    rng = np.random.default_rng(args.seed)
    with Timer() as t_gen:
        forks = gen_batch(generate_fork, rng)
        pins = gen_batch(generate_pin, rng)
        skewers = gen_batch(generate_skewer, np.random.default_rng(args.seed))
    print(f"positions: {len(forks)} forks, {len(pins)} pins, {len(skewers)} skewers "
          f"({t_gen.elapsed:.0f}s)")

    # identity check vs the 08 record: same seed -> same positions
    old_rows = list(csv.DictReader(open("results/08_interaction_positions.csv")))
    old_fork_fens = [r["fen"] for r in old_rows
                     if r["track"] == "fork" and r["condition"] == "fork"
                     and r["value_fn"] == "lookahead2"]
    old_pin_fens = [r["fen"] for r in old_rows
                    if r["track"] == "pin" and r["condition"] == "pin"
                    and r["value_fn"] == "lookahead2"]
    assert [f["fork"].fen() for f in forks] == old_fork_fens, "fork positions differ from 08!"
    assert [p["pin"].fen() for p in pins] == old_pin_fens, "pin positions differ from 08!"
    print("F1 identity check passed: positions are exactly the 08 data")

    fns = vfns(args.seed)
    results = {"n_forks": len(forks), "n_pins": len(pins), "n_skewers": len(skewers)}
    rows = []

    with Timer() as t_all:
        # ---------- F1 (forks, both nulls) + F2 (fork triangle) ----------
        fork_cache = {}
        for vname in ("lookahead2", "combined_static", "random"):
            for cond in ("fork", "broken"):
                dets = []
                for f in forks:
                    board = f[cond]
                    targets = (f["targets"] if cond == "fork"
                               else (f["targets"][0], f["broken_target"]))
                    d = pair_analysis(board, f["knight"], targets, fns[vname])
                    dets.append(d)
                    fork_cache[(vname, cond, board.fen())] = d
                count = sum(d["detected"] for d in dets)
                p_old = poisson_binomial_p([d["p0_old"] for d in dets], count,
                                           np.random.default_rng(args.seed))
                p_star = poisson_binomial_p([d["p0_star"] for d in dets], count,
                                            np.random.default_rng(args.seed))
                results[f"F1_{vname}_{cond}"] = {
                    "detected": count, "n": len(dets), "rate": count / len(dets),
                    "p_old_null": p_old, "p_star_null": p_star,
                    "mean_p0_old": float(np.mean([d["p0_old"] for d in dets])),
                    "mean_p0_star": float(np.mean([d["p0_star"] for d in dets])),
                }
                # F2 on the cached tables
                trips = []
                for f in forks:
                    board = f[cond]
                    targets = (f["targets"] if cond == "fork"
                               else (f["targets"][0], f["broken_target"]))
                    d = fork_cache[(vname, cond, board.fen())]
                    tr = triple_analysis(d["table"], len(d["players"]), d["idx"],
                                         (f["knight"],) + tuple(targets))
                    trips.append(tr)
                    rows.append({"study": "F2", "value_fn": vname, "condition": cond,
                                 "fen": board.fen(), **tr})
                hits = sum(t["hit"] for t in trips)
                results[f"F2_{vname}_{cond}"] = {
                    "hits": hits, "n": len(trips), "rate": hits / len(trips),
                    "binom_p": sps.binomtest(hits, len(trips), 0.5,
                                             alternative="greater").pvalue,
                    "mean_percentile": float(np.mean([t["percentile"] for t in trips])),
                    "percentile_p": percentile_null_p(
                        [t["n_triples"] for t in trips],
                        float(np.mean([t["percentile"] for t in trips])),
                        np.random.default_rng(args.seed)),
                }

        # ---------- F1-B2 (pins, both stats) + F4 grid ----------
        for vname in ("combined_static", "random", "lookahead1", "lookahead2", "lookahead3"):
            for cond in ("pin", "broken"):
                trips = []
                for p in pins:
                    board = p[cond]
                    b_sq, m_sq, q_sq = p["triple"]
                    if cond == "broken":
                        q_sq = p["broken_queen"]
                    players, table = coalition_table(board, fns[vname])
                    idx = {sq: i for i, sq in enumerate(players)}
                    tr = triple_analysis(table, len(players), idx, (b_sq, m_sq, q_sq))
                    trips.append(tr)
                    rows.append({"study": "F4", "value_fn": vname, "condition": cond,
                                 "fen": board.fen(), **tr})
                hits = sum(t["hit"] for t in trips)
                results[f"F4_{vname}_{cond}"] = {
                    "hits": hits, "n": len(trips), "rate": hits / len(trips),
                    "binom_p": sps.binomtest(hits, len(trips), 0.5,
                                             alternative="greater").pvalue,
                    "mean_percentile": float(np.mean([t["percentile"] for t in trips])),
                    "percentile_p": percentile_null_p(
                        [t["n_triples"] for t in trips],
                        float(np.mean([t["percentile"] for t in trips])),
                        np.random.default_rng(args.seed)),
                }

        # ---------- F3 (skewers: order 3 vs order 2) ----------
        for vname in ("lookahead2", "combined_static", "random"):
            for cond in ("skewer", "broken"):
                trips, pair_br, pair_bq = [], [], []
                for s in skewers:
                    board = s[cond]
                    b_sq, q_sq, rk_sq = s["triple"]
                    if cond == "broken":
                        rk_sq = s["broken_rook"]
                    players, table = coalition_table(board, fns[vname])
                    idx = {sq: i for i, sq in enumerate(players)}
                    n = len(players)
                    tr = triple_analysis(table, n, idx, (b_sq, q_sq, rk_sq))
                    trips.append(tr)
                    pair_br.append(pair_percentile(table, n, idx, (b_sq, rk_sq)))
                    pair_bq.append(pair_percentile(table, n, idx, (b_sq, q_sq)))
                    rows.append({"study": "F3", "value_fn": vname, "condition": cond,
                                 "fen": board.fen(), **tr})
                hits = sum(t["hit"] for t in trips)
                results[f"F3_order3_{vname}_{cond}"] = {
                    "hits": hits, "n": len(trips), "rate": hits / max(len(trips), 1),
                    "binom_p": sps.binomtest(hits, len(trips), 0.5,
                                             alternative="greater").pvalue
                    if trips else 1.0,
                    "mean_percentile": float(np.mean([t["percentile"] for t in trips])),
                }
                results[f"F3_order2_bishop_rook_{vname}_{cond}"] = {
                    "rate": float(np.mean([x["hit"] for x in pair_br])),
                    "mean_percentile": float(np.mean([x["percentile"] for x in pair_br])),
                }
                results[f"F3_order2_bishop_queen_{vname}_{cond}"] = {
                    "rate": float(np.mean([x["hit"] for x in pair_bq])),
                    "mean_percentile": float(np.mean([x["percentile"] for x in pair_bq])),
                }

    # ---------- verdicts per PREREG_FOLLOWUP ----------
    f1_pred = {
        "B2_survives": (results["F4_lookahead2_pin"]["percentile_p"] < 0.05
                        and results["F4_lookahead2_pin"]["rate"]
                        - results["F4_lookahead2_broken"]["rate"] > 0.10),
        "random_joint_shrinks": results["F1_random_fork"]["p_star_null"] >= 0.05,
        "static_joint_shrinks": results["F1_combined_static_fork"]["p_star_null"] >= 0.05,
    }
    f2 = results["F2_lookahead2_fork"]
    f2b = results["F2_lookahead2_broken"]
    f2_verdict = {
        "supported": f2["binom_p"] < 0.05 and (f2["rate"] - f2b["rate"]) > 0.10,
        "fork_rate": f2["rate"], "broken_rate": f2b["rate"], "binom_p": f2["binom_p"],
    }
    f3 = results["F3_order3_lookahead2_skewer"]
    f3b = results["F3_order3_lookahead2_broken"]
    f3o2 = results["F3_order2_bishop_rook_lookahead2_skewer"]
    f3o2b = results["F3_order2_bishop_rook_lookahead2_broken"]
    f3_verdict = {
        "order3_supported": f3["binom_p"] < 0.05 and (f3["rate"] - f3b["rate"]) > 0.10,
        "order3": {"skewer_rate": f3["rate"], "broken_rate": f3b["rate"],
                   "binom_p": f3["binom_p"]},
        "order2_prediction_holds": (f3o2["rate"] - f3o2b["rate"]) <= 0.10,
        "order2_bishop_rook": {"skewer_rate": f3o2["rate"], "broken_rate": f3o2b["rate"]},
    }
    results["verdicts"] = {"F1_predictions": f1_pred, "F2": f2_verdict, "F3": f3_verdict}
    results["elapsed_s"] = round(t_all.elapsed, 1)
    save_json("11_followup", results, seed=args.seed)
    save_csv("11_followup_rows", rows)
    print("F1 predictions:", f1_pred)
    print("F2:", f2_verdict)
    print("F3:", f3_verdict)
    print("F4 grid:")
    for vname in ("combined_static", "random", "lookahead1", "lookahead2", "lookahead3"):
        a, b = results[f"F4_{vname}_pin"], results[f"F4_{vname}_broken"]
        print(f"  {vname:16s} pin={a['rate']:.2f} broken={b['rate']:.2f} "
              f"diff={a['rate'] - b['rate']:+.2f} pct_p={a['percentile_p']:.4g}")


if __name__ == "__main__":
    main()
