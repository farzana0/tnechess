"""Track A: tensor ranks of perfect play (self-generated KRvK/KQvK DTM tables).

Pre-registered analysis: experiments/PREREG_TRACK_A.md. Generates the
tablebases by retrograde induction, validates them with greedy playouts, then
measures TT/Tucker compressibility of the DTM tensors against a
label-shuffled control with identical marginals.
"""

import numpy as np
import tensorly as tl
from tensorly.decomposition import tensor_train, tucker

from common import Timer, make_parser, save_csv, save_json

from tenchess.decomposition import effective_rank
from tenchess.tablebase import Tablebase, factored_view, validate_playouts

TT_RANKS = [2, 4, 8, 16, 32]
TUCKER_RANKS = [4, 8, 16, 32]


def masked_rel_error(rec: np.ndarray, truth: np.ndarray, mask: np.ndarray) -> float:
    num = float(np.linalg.norm((rec - truth)[mask]))
    den = float(np.linalg.norm(truth[mask]))
    return num / den


def tt_bond_caps(dims: list[int], r: int) -> list[int]:
    caps = [1]
    for i in range(1, len(dims)):
        left = int(np.prod(dims[:i]))
        right = int(np.prod(dims[i:]))
        caps.append(min(r, left, right))
    caps.append(1)
    return caps


def tt_params(factors) -> int:
    return int(sum(np.prod(f.shape) for f in factors))


def analyze_piece(kind: str, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    with Timer() as t_build:
        tb = Tablebase(kind)
    playouts = validate_playouts(tb, n_positions=200, seed=seed)
    assert playouts["ok"], f"tablebase validation FAILED: {playouts}"

    v64 = tb.wtm_dtm_tensor()
    win = v64 > 0
    values = v64[win]
    fills = {"zero": 0.0, "mean": float(values.mean())}

    # shuffled control: permute DTM values among winning entries
    v64_shuf = v64.copy()
    v64_shuf[win] = rng.permutation(values)

    rows = []
    out = {
        "built_s": round(t_build.elapsed, 1),
        "max_mate_in_moves": tb.max_moves(),
        "n_win_positions": int(win.sum()),
        "playout_validation": playouts,
        "fill_values": fills,
    }

    for fill_name, fill in fills.items():
        for label, base in (("real", v64), ("shuffled", v64_shuf)):
            filled = np.where(win, base, fill)
            v8 = factored_view(filled)
            t8 = tl.tensor(v8)
            for r in TT_RANKS:
                ranks = tt_bond_caps(list(v8.shape), r)
                fac = tensor_train(t8, rank=ranks)
                rec = np.asarray(tl.tt_to_tensor(fac)).reshape(64, 64, 64)
                nparams = tt_params(fac.factors)
                rows.append(
                    {
                        "piece": kind,
                        "method": "tt",
                        "fill": fill_name,
                        "which": label,
                        "rank": r,
                        "n_params": nparams,
                        "compression": v8.size / nparams,
                        "rel_error_win_entries": masked_rel_error(
                            rec, np.where(win, base, fill), win
                        ),
                    }
                )
            t64 = tl.tensor(filled)
            for r in TUCKER_RANKS:
                core, factors = tucker(
                    t64, rank=[r, r, r], init="random", random_state=seed, n_iter_max=100
                )
                rec = np.asarray(tl.tucker_to_tensor((core, factors)))
                nparams = int(r**3 + 3 * 64 * r)
                rows.append(
                    {
                        "piece": kind,
                        "method": "tucker",
                        "fill": fill_name,
                        "which": label,
                        "rank": r,
                        "n_params": nparams,
                        "compression": filled.size / nparams,
                        "rel_error_win_entries": masked_rel_error(rec, filled, win),
                    }
                )

    # A1 verdict on the pre-registered slice: TT, mean fill
    a1 = {"supported": False, "witness": None}
    for row in rows:
        if row["method"] != "tt" or row["fill"] != "mean" or row["which"] != "real":
            continue
        if row["compression"] > 10 and row["rel_error_win_entries"] < 0.05:
            twin = next(
                s
                for s in rows
                if s["method"] == "tt"
                and s["fill"] == "mean"
                and s["which"] == "shuffled"
                and s["rank"] == row["rank"]
            )
            if twin["rel_error_win_entries"] > 2 * row["rel_error_win_entries"]:
                a1 = {
                    "supported": True,
                    "witness": {
                        "rank": row["rank"],
                        "compression": row["compression"],
                        "real_error": row["rel_error_win_entries"],
                        "shuffled_error": twin["rel_error_win_entries"],
                    },
                }
                break
    out["A1"] = a1

    # A2: effective rank of the (wk, p) x (bk) matricization, deep vs shallow
    med = float(np.median(values))
    a2 = {}
    for name, subset in (("shallow", win & (v64 <= med)), ("deep", win & (v64 > med))):
        sub_mean = float(v64[subset].mean())
        filled = np.where(subset, v64, sub_mean)
        mat = filled.transpose(0, 2, 1).reshape(64 * 64, 64)
        a2[name] = {
            "effective_rank": effective_rank(mat - mat.mean()),
            "n_positions": int(subset.sum()),
            "median_dtm_split": med,
        }
    lo = min(a2["shallow"]["effective_rank"], a2["deep"]["effective_rank"])
    hi = max(a2["shallow"]["effective_rank"], a2["deep"]["effective_rank"])
    a2["relative_difference"] = (hi - lo) / lo
    a2["supported"] = a2["relative_difference"] > 0.25
    out["A2"] = a2
    return out, rows, v64, win


def main() -> None:
    args = make_parser(__doc__).parse_args()
    results = {}
    all_rows = []
    with Timer() as timer:
        for kind in ("R", "Q"):
            out, rows, v64, win = analyze_piece(kind, args.seed)
            results["KRvK" if kind == "R" else "KQvK"] = out
            all_rows.extend(rows)
            # save leading Tucker factors of the real mean-filled tensor for
            # exploratory heatmaps (rendered by 08_track_figures.py)
            fill = out["fill_values"]["mean"]
            filled = np.where(win, v64, fill)
            core, factors = tucker(
                tl.tensor(filled), rank=[4, 4, 4], init="random",
                random_state=args.seed, n_iter_max=100,
            )
            np.savetxt(
                f"results/07_tucker_factors_{kind}_wk.csv", factors[0], delimiter=","
            )
            np.savetxt(
                f"results/07_tucker_factors_{kind}_bk.csv", factors[1], delimiter=","
            )
    save_json(
        "07_tablebase",
        {"elapsed_s": round(timer.elapsed, 1), **results},
        seed=args.seed,
    )
    save_csv("07_rank_curves", all_rows)
    for name, out in results.items():
        print(
            f"{name}: max mate-in {out['max_mate_in_moves']}, "
            f"A1 supported={out['A1']['supported']} {out['A1']['witness']}, "
            f"A2 diff={out['A2']['relative_difference']:.2%} supported={out['A2']['supported']}"
        )


if __name__ == "__main__":
    main()
