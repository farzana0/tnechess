"""Track B: do Shapley interaction indices recover forks (pairs) and pins
(triples)? Pre-registered analysis: experiments/PREREG_TRACK_B.md.

Constructs verified tactic positions with matched broken controls, computes
EXACT interaction indices from full coalition tables, and evaluates detection
against combinatorial nulls, plus the MC budget curve (B4).
"""

import math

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
    lookahead_value,
    mc_sii_pair,
)

N_POSITIONS = 50
MAX_ATTEMPTS = 10_000
TOP_K = 3
BUDGETS = [4, 8, 16, 32, 64, 128]
N_EST_SEEDS = 5


def gen_batch(gen, rng, n=N_POSITIONS):
    out = []
    for _ in range(MAX_ATTEMPTS):
        item = gen(rng)
        if item is not None:
            out.append(item)
            if len(out) >= n:
                break
    return out


def value_functions(seed):
    return {
        "lookahead2": lambda b: lookahead_value(b, 2),
        "combined_static": values.combined,
        "random": lambda b: values.random_value(b, seed=seed),
    }


def fork_detection(board, knight, targets, value_fn) -> dict:
    players, table = coalition_table(board, value_fn)
    n = len(players)
    sii = exact_sii_pairs(table, n)
    ranked = sorted(sii, key=lambda k: -abs(sii[k]))
    idx = {sq: i for i, sq in enumerate(players)}
    true_pairs = {
        tuple(sorted((idx[knight], idx[t]))) for t in targets if t in idx
    }
    top = {tuple(sorted(p)) for p in ranked[:TOP_K]}
    return {
        "n_players": n,
        "n_pairs": len(sii),
        "detected": true_pairs <= top,
        "true_pair_ranks": sorted(
            next(i for i, p in enumerate(ranked) if tuple(sorted(p)) == tp) + 1
            for tp in true_pairs
        ),
        "players": players,
        "sii": {f"{a}-{b}": v for (a, b), v in sii.items()},
        "table": table,
    }


def null_detection_p(n_pairs_list, observed_count, rng) -> dict:
    """P(random top-3 contains both true pairs), Poisson-binomial via sim."""
    p0 = [
        (npairs - 2) / math.comb(npairs, TOP_K) if npairs >= TOP_K else 0.0
        for npairs in n_pairs_list
    ]
    sims = (rng.random((10_000, len(p0))) < np.array(p0)).sum(axis=1)
    p = (1.0 + float((sims >= observed_count).sum())) / (1.0 + len(sims))
    return {"per_position_chance": float(np.mean(p0)), "p_one_sided": p}


def null_any_detection_p(n_pairs_list, observed_count, rng) -> float:
    """P(random top-3 contains >=1 of the 2 true pairs), simulated."""
    p0 = [
        1.0 - math.comb(npairs - 2, TOP_K) / math.comb(npairs, TOP_K)
        for npairs in n_pairs_list
    ]
    sims = (rng.random((10_000, len(p0))) < np.array(p0)).sum(axis=1)
    return (1.0 + float((sims >= observed_count).sum())) / (1.0 + len(sims))


def percentile_null_p(dets, observed_mean, rng) -> float:
    """Null: the 2 true pairs get uniform random distinct ranks."""
    sims = np.zeros(10_000)
    for k in range(10_000):
        acc = []
        for d in dets:
            ranks = 1 + rng.choice(d["n_pairs"], size=2, replace=False)
            acc.append(1.0 - (ranks.mean() - 1) / d["n_pairs"])
        sims[k] = np.mean(acc)
    return (1.0 + float((sims >= observed_mean).sum())) / (1.0 + len(sims))


def main() -> None:
    args = make_parser(__doc__).parse_args()
    rng = np.random.default_rng(args.seed)
    with Timer() as t_gen:
        forks = gen_batch(generate_fork, rng)
        pins = gen_batch(generate_pin, rng)
    vfns = value_functions(args.seed)

    results = {"n_forks": len(forks), "n_pins": len(pins),
               "generation_s": round(t_gen.elapsed, 1)}
    rows = []
    b4_tables = []  # (n_pairs list, true pairs, tables) for the budget curve
    example = None

    with Timer() as t_all:
        # ---- B1 / B3: forks, all value functions, fork vs broken ----
        for vname, vfn in vfns.items():
            for cond in ("fork", "broken"):
                dets, n_pairs_list = [], []
                for f in forks:
                    board = f[cond]
                    targets = (
                        f["targets"] if cond == "fork"
                        else (f["targets"][0], f["broken_target"])
                    )
                    det = fork_detection(board, f["knight"], targets, vfn)
                    dets.append(det)
                    n_pairs_list.append(det["n_pairs"])
                    rows.append(
                        {
                            "track": "fork", "condition": cond, "value_fn": vname,
                            "fen": board.fen(), "n_players": det["n_players"],
                            "detected": det["detected"],
                            "true_pair_ranks": ";".join(map(str, det["true_pair_ranks"])),
                        }
                    )
                    if vname == "lookahead2" and cond == "fork":
                        b4_tables.append(det)
                        if example is None:
                            example = {"fork": f, "det": det}
                count = sum(d["detected"] for d in dets)
                null = null_detection_p(
                    n_pairs_list, count, np.random.default_rng(args.seed)
                )
                any_count = sum(d["true_pair_ranks"][0] <= TOP_K for d in dets)
                any_null = null_any_detection_p(
                    n_pairs_list, any_count, np.random.default_rng(args.seed)
                )
                pctl = [
                    1.0 - (np.mean(d["true_pair_ranks"]) - 1) / d["n_pairs"]
                    for d in dets
                ]
                pctl_p = percentile_null_p(
                    dets, float(np.mean(pctl)), np.random.default_rng(args.seed)
                )
                results[f"B1_{vname}_{cond}"] = {
                    "detected": count,
                    "n": len(dets),
                    "rate": count / max(len(dets), 1),
                    **null,
                    "secondary_any_detected": any_count,
                    "secondary_any_rate": any_count / max(len(dets), 1),
                    "secondary_any_p": any_null,
                    "secondary_mean_percentile": float(np.mean(pctl)),
                    "secondary_percentile_p": pctl_p,
                }

        # ---- B2: pins, third-order interactions ----
        for vname in ("lookahead2", "combined_static", "random"):
            vfn = vfns[vname]
            for cond in ("pin", "broken"):
                hits = 0
                for p in pins:
                    board = p[cond]
                    b_sq, m_sq, q_sq = p["triple"]
                    if cond == "broken":
                        q_sq = p["broken_queen"]
                    players, table = coalition_table(board, vfn)
                    idx = {sq: i for i, sq in enumerate(players)}
                    sii3 = exact_sii_triples(table, len(players))
                    true_t = tuple(sorted((idx[b_sq], idx[m_sq], idx[q_sq])))
                    vals = np.array([abs(v) for v in sii3.values()])
                    hit = abs(sii3[true_t]) > float(np.median(vals))
                    hits += hit
                    rows.append(
                        {
                            "track": "pin", "condition": cond, "value_fn": vname,
                            "fen": board.fen(), "n_players": len(players),
                            "detected": bool(hit), "true_pair_ranks": "",
                        }
                    )
                test = sps.binomtest(hits, len(pins), 0.5, alternative="greater")
                results[f"B2_{vname}_{cond}"] = {
                    "hits": hits, "n": len(pins), "rate": hits / max(len(pins), 1),
                    "p_one_sided": test.pvalue,
                }

        # ---- B4: budget curve on the lookahead fork tables ----
        curve = []
        for m in BUDGETS:
            rates, biases = [], []
            for est_seed in range(N_EST_SEEDS):
                det_count = 0
                for det in b4_tables:
                    n = det["n_players"]
                    table = det["table"]
                    est = {}
                    r2 = np.random.default_rng([args.seed, est_seed, m, n])
                    for a in range(n):
                        for b in range(a + 1, n):
                            est[(a, b)] = mc_sii_pair(table, n, a, b, m, r2)
                    ranked = sorted(est, key=lambda k: -abs(est[k]))
                    # recover the true pairs from their exact ranks
                    tp = det["true_pair_ranks"]
                    exact_ranked = sorted(det["sii"], key=lambda k: -abs(det["sii"][k]))
                    truth = {
                        tuple(sorted(map(int, exact_ranked[r - 1].split("-"))))
                        for r in tp
                    }
                    det_count += truth <= set(ranked[:TOP_K])
                    if est_seed == 0 and m == BUDGETS[-1]:
                        exact_vals = det["sii"]
                        biases.extend(
                            est[(a, b)] - exact_vals[f"{a}-{b}"]
                            for a in range(n) for b in range(a + 1, n)
                        )
                rates.append(det_count / max(len(b4_tables), 1))
            entry = {"budget": m, "mean_rate": float(np.mean(rates)),
                     "sd_rate": float(np.std(rates))}
            if biases:
                entry["mean_abs_bias_at_max_budget"] = float(np.mean(np.abs(biases)))
            curve.append(entry)
        results["B4_budget_curve"] = curve

    # verdicts per pre-registration
    b1 = results["B1_lookahead2_fork"]
    b1c = results["B1_lookahead2_broken"]
    results["B1_verdict"] = {
        "supported": b1["p_one_sided"] < 0.05 and b1["rate"] > b1c["rate"],
        "fork_rate": b1["rate"], "broken_rate": b1c["rate"], "p": b1["p_one_sided"],
    }
    b2 = results["B2_lookahead2_pin"]
    b2c = results["B2_lookahead2_broken"]
    results["B2_verdict"] = {
        "supported": b2["p_one_sided"] < 0.05 and (b2["rate"] - b2c["rate"]) > 0.10,
        "pin_rate": b2["rate"], "broken_rate": b2c["rate"], "p": b2["p_one_sided"],
    }
    b3 = results["B1_random_fork"]
    results["B3_verdict"] = {
        "control_behaves": b3["p_one_sided"] >= 0.05,
        "rate": b3["rate"], "p": b3["p_one_sided"],
    }
    results["elapsed_s"] = round(t_all.elapsed, 1)

    # example boards for the figure (exact SII matrices, fork vs broken)
    if example is not None:
        f = example["fork"]
        det_b = fork_detection(
            f["broken"], f["knight"], (f["targets"][0], f["broken_target"]),
            vfns["lookahead2"],
        )
        results["example"] = {
            "fork_fen": f["fork"].fen(),
            "broken_fen": f["broken"].fen(),
            "knight": chess.square_name(f["knight"]),
            "targets": [chess.square_name(t) for t in f["targets"]],
            "fork_players": [chess.square_name(s) for s in example["det"]["players"]],
            "fork_sii": example["det"]["sii"],
            "broken_players": [chess.square_name(s) for s in det_b["players"]],
            "broken_sii": det_b["sii"],
        }

    save_json("08_interactions", results, seed=args.seed)
    save_csv("08_interaction_positions", rows)
    print(
        f"B1 {results['B1_verdict']}\nB2 {results['B2_verdict']}\n"
        f"B3 {results['B3_verdict']}\nB4 {results['B4_budget_curve']}"
    )


if __name__ == "__main__":
    main()
