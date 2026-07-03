"""Regenerate every blog figure from results/ (pure function of saved results).

Reads only files under results/; never recomputes experiments. Colors follow a
single validated palette: categorical slots (blue, aqua, yellow, green),
diverging blue-gray-red for signed attributions, recessive grid/ink chrome.
"""

import csv
import json
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

from common import FIGURES, RESULTS, make_parser

# palette (light mode)
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
SECONDARY = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
BASELINE = "#c3c2b7"
CAT = ["#2a78d6", "#1baf7a", "#eda100", "#008300"]  # fixed slot order
DIV_NEG, DIV_MID, DIV_POS = "#2a78d6", "#f0efec", "#e34948"

DIVERGING = LinearSegmentedColormap.from_list("div", [DIV_NEG, DIV_MID, DIV_POS])

GLYPHS = {
    "P": "♙", "N": "♘", "B": "♗", "R": "♖", "Q": "♕", "K": "♔",
    "p": "♟", "n": "♞", "b": "♝", "r": "♜", "q": "♛", "k": "♚",
}

SHOWCASE = ["opera_1858@30", "immortal_1851@34", "evergreen_1852@40"]


def style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(BASELINE)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def load_results():
    with open(RESULTS / "02_attribution.json") as fh:
        r02 = json.load(fh)
    with open(RESULTS / "04_cp.json") as fh:
        r04 = json.load(fh)
    rows = list(csv.DictReader(open(RESULTS / "02_attributions.csv")))
    sweep = list(csv.DictReader(open(RESULTS / "04_rank_sweep.csv")))
    temporal = list(csv.DictReader(open(RESULTS / "04_temporal_factors.csv")))
    return r02, r04, rows, sweep, temporal


def fen_board_letters(fen: str) -> dict[tuple[int, int], str]:
    """(row=rank0..7, col=file0..7) -> piece letter, from a FEN placement."""
    placement = fen.split()[0]
    out = {}
    for r8, rank_str in enumerate(placement.split("/")):
        rank = 7 - r8
        f = 0
        for ch in rank_str:
            if ch.isdigit():
                f += int(ch)
            else:
                out[(rank, f)] = ch
                f += 1
    return out


def square_to_rc(name: str) -> tuple[int, int]:
    return int(name[1]) - 1, ord(name[0]) - ord("a")


def fig_attribution_boards(r02, rows, seed):
    moments = {m["moment"]: m for m in r02["moments"]}
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 4.0))
    fig.patch.set_facecolor(SURFACE)
    phi_all = []
    grids = []
    for moment in SHOWCASE:
        grid = np.zeros((8, 8))
        for row in rows:
            if (
                row["moment"] == moment
                and row["method"] == "tnshap"
                and row["value_fn"] == "combined"
            ):
                r, c = square_to_rc(row["square"])
                grid[r, c] = float(row["phi"])
        grids.append(grid)
        phi_all.append(np.abs(grid).max())
    vmax = max(phi_all)
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
    for ax, moment, grid in zip(axes, SHOWCASE, grids):
        meta = moments[moment]
        im = ax.imshow(grid, cmap=DIVERGING, norm=norm, origin="lower")
        letters = fen_board_letters(meta["fen"])
        for (r, c), letter in letters.items():
            ax.text(
                c, r, GLYPHS[letter], ha="center", va="center",
                fontsize=13, color=INK,
            )
        for sq in meta["annotated"].split(","):
            r, c = square_to_rc(sq)
            ax.add_patch(
                plt.Rectangle(
                    (c - 0.5, r - 0.5), 1, 1, fill=False,
                    edgecolor=INK, linewidth=1.6,
                )
            )
        ax.set_xticks(range(8), list("abcdefgh"), fontsize=7, color=MUTED)
        ax.set_yticks(range(8), [str(i + 1) for i in range(8)], fontsize=7, color=MUTED)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_color(BASELINE)
        game, ply = moment.split("@")
        ax.set_title(
            f"{game.replace('_', ' ')} — before {meta['move']}",
            fontsize=9, color=INK,
        )
    cbar = fig.colorbar(im, ax=axes, shrink=0.75, pad=0.02)
    cbar.set_label("Shapley value φ (pawns, + favors White)", fontsize=8, color=SECONDARY)
    cbar.ax.tick_params(labelsize=7, colors=MUTED)
    cbar.outline.set_color(BASELINE)
    fig.suptitle(
        "TN-SHAP square attributions (combined heuristic, empty baseline); "
        "outlined squares = pre-registered tactic annotation",
        fontsize=10, color=INK, y=0.98,
    )
    fig.text(0.01, 0.01, f"seed {seed} · experiments/02 + 05", fontsize=7, color=MUTED)
    fig.savefig(FIGURES / "fig_attribution_boards.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def fig_overlap(r02, seed):
    h1 = r02["H1_tnshap"]["per_moment"]
    h2 = r02["H2_tnshap_random_control"]["per_moment"]
    labels = [t["moment"].replace("_", " ") for t in h1]
    y = np.arange(len(h1))[::-1]
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    fig.patch.set_facecolor(SURFACE)
    style(ax)
    for yi, t in zip(y, h1):
        ax.plot(
            [t["null_q025"], t["null_q975"]], [yi, yi],
            color=GRID, linewidth=5, solid_capstyle="round", zorder=1,
        )
    ax.scatter(
        [t["null_mean"] for t in h1], y, s=18, color=MUTED, zorder=2, label="null mean"
    )
    ax.scatter(
        [t["observed"] for t in h1], y, s=60, color=CAT[0], zorder=3,
        label="combined heuristic",
    )
    ax.scatter(
        [t["observed"] for t in h2], y + 0.28, s=60, color=CAT[2], zorder=3,
        edgecolor=INK, linewidth=0.6, label="random control",
    )
    ax.set_yticks(y, labels, fontsize=8, color=SECONDARY)
    ax.set_xlabel("top-k overlap with annotated tactic squares", fontsize=9, color=SECONDARY)
    ax.set_xlim(-0.03, 1.0)
    ax.legend(
        loc="lower right", fontsize=8, frameon=False, labelcolor=SECONDARY,
    )
    ax.set_title(
        "H1/H2: does attribution mass land on the annotated squares?\n"
        "gray band = central 95% of the random-draw null",
        fontsize=10, color=INK, loc="left",
    )
    fig.text(0.01, 0.01, f"seed {seed} · experiments/02 + 05", fontsize=7, color=MUTED)
    fig.savefig(FIGURES / "fig_h1_h2_overlap.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def fig_rank_sweep(sweep, seed):
    by_game = defaultdict(list)
    for row in sweep:
        by_game[row["game"]].append((int(row["rank"]), float(row["rel_error"])))
    fig, axes = plt.subplots(2, 3, figsize=(9, 5), sharex=True, sharey=True)
    fig.patch.set_facecolor(SURFACE)
    for ax, (game, pts) in zip(axes.flat, sorted(by_game.items())):
        style(ax)
        pts.sort()
        xs, ys = zip(*pts)
        ax.plot(xs, ys, color=CAT[0], linewidth=2, marker="o", markersize=4)
        ax.set_title(game.replace("_", " "), fontsize=9, color=INK)
        ax.set_ylim(0, None)
    for ax in axes[1]:
        ax.set_xlabel("CP rank", fontsize=9, color=SECONDARY)
    for ax in axes[:, 0]:
        ax.set_ylabel("rel. reconstruction error", fontsize=9, color=SECONDARY)
    fig.suptitle(
        "CP rank sweep of the game tensors G[T, 8, 8, 19]", fontsize=11, color=INK
    )
    fig.text(0.01, 0.01, f"seed {seed} · experiments/04 + 05", fontsize=7, color=MUTED)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_rank_sweep.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def fig_temporal(r04, temporal, seed):
    by_game = defaultdict(list)
    for row in temporal:
        by_game[row["game"]].append(row)
    peaks = {g: r04["per_game"][g]["peak_plies"] for g in r04["per_game"]}
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 5.6), sharey=False)
    fig.patch.set_facecolor(SURFACE)
    for ax, (game, rows_g) in zip(axes.flat, sorted(by_game.items())):
        style(ax)
        rows_g.sort(key=lambda r: int(r["ply"]))
        t = np.array([int(r["ply"]) for r in rows_g])
        mats = np.array([float(r["material"]) for r in rows_g])
        dmat = np.abs(np.diff(mats))
        # capture plies as shaded columns (alpha scaled by |dMat|)
        for i, d in enumerate(dmat):
            if d > 0:
                ax.axvspan(
                    i + 0.5, i + 1.5, color=GRID, alpha=min(0.25 + 0.15 * d, 0.9),
                    linewidth=0, zorder=0,
                )
        for rcomp in range(4):
            ys = np.array([float(r[f"factor_{rcomp}"]) for r in rows_g])
            ax.plot(t, ys, color=CAT[rcomp], linewidth=1.6, zorder=2)
        top = ax.get_ylim()[1]
        ax.scatter(
            peaks[game], [top] * len(peaks[game]), marker="v", s=28,
            color=INK, zorder=3, clip_on=False,
        )
        ax.set_title(game.replace("_", " "), fontsize=9, color=INK)
    for ax in axes[1]:
        ax.set_xlabel("ply", fontsize=9, color=SECONDARY)
    for ax in axes[:, 0]:
        ax.set_ylabel("temporal loading", fontsize=9, color=SECONDARY)
    handles = [
        plt.Line2D([0], [0], color=CAT[r], linewidth=2, label=f"component {r + 1}")
        for r in range(4)
    ]
    handles.append(
        plt.Line2D([0], [0], marker="v", color=INK, linestyle="", label="factor peak (H3)")
    )
    handles.append(
        plt.Rectangle((0, 0), 1, 1, color=GRID, alpha=0.7, label="|Δmaterial| > 0 ply")
    )
    fig.legend(
        handles=handles, loc="lower center", ncol=6, fontsize=8, frameon=False,
        labelcolor=SECONDARY,
    )
    fig.suptitle(
        "CP temporal factors (rank 4) vs material swings — H3 asks whether ▼ lands on shaded plies",
        fontsize=11, color=INK,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(FIGURES / "fig_temporal_factors.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def fig_h4(r02, seed):
    per_pair = r02["H4_baseline_stability"]["per_pair"]
    pairs = ["empty-modal", "empty-permute", "modal-permute"]
    moments = sorted({r["moment"] for r in per_pair})
    y = np.arange(len(moments))[::-1]
    fig, ax = plt.subplots(figsize=(6.6, 5.2))
    fig.patch.set_facecolor(SURFACE)
    style(ax)
    offsets = {p: dy for p, dy in zip(pairs, (-0.22, 0.0, 0.22))}
    for pi, pair in enumerate(pairs):
        xs = []
        ys = []
        for r in per_pair:
            if r["pair"] == pair:
                xs.append(r["rho"])
                ys.append(y[moments.index(r["moment"])] + offsets[pair])
        ax.scatter(
            xs, ys, s=42, color=CAT[pi], edgecolor=INK, linewidth=0.4, label=pair
        )
    ax.axvline(0.5, color=SECONDARY, linewidth=1.2, linestyle="--")
    ax.text(0.505, y.max() + 0.6, "pre-registered threshold 0.5", fontsize=8, color=SECONDARY)
    mean_rho = r02["H4_baseline_stability"]["mean_rho"]
    ax.axvline(mean_rho, color=INK, linewidth=1.2)
    ax.text(mean_rho + 0.005, -0.9, f"mean ρ = {mean_rho:.2f}", fontsize=8, color=INK)
    ax.set_yticks(y, [m.replace("_", " ") for m in moments], fontsize=8, color=SECONDARY)
    ax.set_xlabel("Spearman ρ of |φ| between masking baselines", fontsize=9, color=SECONDARY)
    ax.legend(loc="lower left", fontsize=8, frameon=False, labelcolor=SECONDARY)
    ax.set_title(
        "H4: attribution stability across masking baselines (MC Shapley, combined)",
        fontsize=10, color=INK, loc="left",
    )
    fig.text(0.01, 0.01, f"seed {seed} · experiments/02 + 05", fontsize=7, color=MUTED)
    fig.savefig(FIGURES / "fig_h4_stability.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def fig_fidelity(r02, seed):
    fid = r02["surrogate_fidelity"]
    moments = sorted({f["moment"] for f in fid})
    y = np.arange(len(moments))[::-1]
    fig, ax = plt.subplots(figsize=(6.6, 5.2))
    fig.patch.set_facecolor(SURFACE)
    style(ax)
    for vname, color, dy in (("combined", CAT[0], 0.0), ("random", CAT[2], 0.28)):
        xs, ys = [], []
        for f in fid:
            if f["value_fn"] == vname:
                xs.append(max(f["holdout_r2"], -0.25))  # clip extreme negatives
                ys.append(y[moments.index(f["moment"])] + dy)
        ax.scatter(
            xs, ys, s=52, color=color, edgecolor=INK, linewidth=0.5,
            label=f"{vname} value fn",
        )
    ax.axvline(0.0, color=BASELINE, linewidth=1)
    ax.set_xlim(-0.3, 1.05)
    ax.set_yticks(y, [m.replace("_", " ") for m in moments], fontsize=8, color=SECONDARY)
    ax.set_xlabel(
        "held-out R² of the rank-4 multilinear surrogate (clipped at −0.25)",
        fontsize=9, color=SECONDARY,
    )
    ax.legend(loc="center", bbox_to_anchor=(0.62, 0.5), fontsize=8, frameon=False, labelcolor=SECONDARY)
    ax.set_title(
        "Surrogate fidelity: the heuristic coalition game is nearly rank-4\n"
        "multilinear; the random control is unfittable (as it should be)",
        fontsize=10, color=INK, loc="left",
    )
    fig.text(0.01, 0.01, f"seed {seed} · experiments/02 + 05", fontsize=7, color=MUTED)
    fig.savefig(FIGURES / "fig_surrogate_fidelity.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = make_parser(__doc__).parse_args()
    FIGURES.mkdir(exist_ok=True)
    r02, r04, rows, sweep, temporal = load_results()
    fig_attribution_boards(r02, rows, r02["seed"])
    fig_overlap(r02, r02["seed"])
    fig_rank_sweep(sweep, args.seed)
    fig_temporal(r04, temporal, r04["seed"])
    fig_h4(r02, r02["seed"])
    fig_fidelity(r02, r02["seed"])
    print(f"wrote 6 figures to {FIGURES}")


if __name__ == "__main__":
    main()
