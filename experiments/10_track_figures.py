"""Figures for Tracks A/B/C, a pure function of results/ files.

Skips any figure whose results file is missing (e.g. 09 not run)."""

import csv
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from common import FIGURES, RESULTS, make_parser

SURFACE, INK, SECONDARY, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, BASELINE = "#e1e0d9", "#c3c2b7"
CAT = ["#2a78d6", "#1baf7a", "#eda100", "#008300"]
SEQ = LinearSegmentedColormap.from_list(
    "seq", ["#fcfcfb", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]
)


def style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(BASELINE)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def fig_track_a(seed):
    path = RESULTS / "07_rank_curves.csv"
    if not path.exists():
        return
    rows = list(csv.DictReader(open(path)))
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    fig.patch.set_facecolor(SURFACE)
    for ax, piece, title in zip(axes, ("R", "Q"), ("KRvK (mate in ≤16)", "KQvK (mate in ≤10)")):
        style(ax)
        for which, color, ls in (("real", CAT[0], "-"), ("shuffled", MUTED, "--")):
            pts = sorted(
                (int(r["rank"]), float(r["rel_error_win_entries"]))
                for r in rows
                if r["piece"] == piece and r["method"] == "tt"
                and r["fill"] == "mean" and r["which"] == which
            )
            xs, ys = zip(*pts)
            ax.plot(xs, ys, color=color, linestyle=ls, linewidth=2, marker="o",
                    markersize=4, label=f"{which} DTM tensor")
        ax.axhline(0.05, color=SECONDARY, linewidth=1, linestyle=":")
        ax.text(2.1, 0.055, "pre-registered 5% bar", fontsize=7.5, color=SECONDARY)
        ax.set_xscale("log", base=2)
        ax.set_xticks([2, 4, 8, 16, 32], ["2", "4", "8", "16", "32"])
        ax.set_xlabel("TT bond dimension", fontsize=9, color=SECONDARY)
        ax.set_title(title, fontsize=10, color=INK)
        ax.set_ylim(0, 0.36)
    axes[0].set_ylabel("rel. error on winning entries", fontsize=9, color=SECONDARY)
    axes[0].legend(fontsize=8, frameon=False, labelcolor=SECONDARY, loc="center right")
    fig.suptitle(
        "Track A: perfect play compresses far better than its label-shuffled control — "
        "but never below the pre-registered 5% bar",
        fontsize=10.5, color=INK,
    )
    fig.text(0.01, 0.01, f"seed {seed} · experiments/07 + 10", fontsize=7, color=MUTED)
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    fig.savefig(FIGURES / "fig_tablebase_ranks.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def _sii_matrix(players, sii):
    n = len(players)
    m = np.zeros((n, n))
    for key, v in sii.items():
        a, b = map(int, key.split("-"))
        m[a, b] = m[b, a] = abs(v)
    return m


def fig_track_b(seed):
    path = RESULTS / "08_interactions.json"
    if not path.exists():
        return
    r = json.load(open(path))
    ex = r.get("example")
    if not ex:
        return
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.4))
    fig.patch.set_facecolor(SURFACE)
    mats, labels = [], []
    for key in ("fork", "broken"):
        players = ex[f"{key}_players"]
        m = _sii_matrix(players, ex[f"{key}_sii"])
        mats.append(m)
        labels.append(players)
    vmax = max(m.max() for m in mats)
    for ax, m, players, title in zip(
        axes, mats, labels,
        (f"fork: N{ex['knight']} attacks {ex['targets'][0]} and {ex['targets'][1]}",
         "broken control (one target displaced)"),
    ):
        im = ax.imshow(m, cmap=SEQ, vmin=0, vmax=vmax)
        ax.set_xticks(range(len(players)), players, fontsize=8, color=SECONDARY)
        ax.set_yticks(range(len(players)), players, fontsize=8, color=SECONDARY)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_color(BASELINE)
        ax.set_title(title, fontsize=9.5, color=INK)
        # outline the true pairs
        kn = ex["knight"]
        if kn in players:
            ki = players.index(kn)
            for t in ex["targets"]:
                if t in players:
                    ti = players.index(t)
                    for (a, b) in ((ki, ti), (ti, ki)):
                        ax.add_patch(
                            plt.Rectangle((b - 0.5, a - 0.5), 1, 1, fill=False,
                                          edgecolor=INK, linewidth=1.6)
                        )
    cbar = fig.colorbar(im, ax=axes, shrink=0.8, pad=0.02)
    cbar.set_label("|Shapley interaction index| (pawns)", fontsize=8, color=SECONDARY)
    cbar.ax.tick_params(labelsize=7, colors=MUTED)
    cbar.outline.set_color(BASELINE)
    fig.suptitle(
        "Track B: exact pairwise interactions on one constructed fork vs its broken control "
        "(2-ply oracle; outlined = true fork pairs)",
        fontsize=10.5, color=INK,
    )
    fig.text(0.01, 0.01, f"seed {seed} · experiments/08 + 10", fontsize=7, color=MUTED)
    fig.savefig(FIGURES / "fig_interaction_fork.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # budget curve (B4)
    curve = r.get("B4_budget_curve", [])
    if curve:
        fig, ax = plt.subplots(figsize=(5.4, 3.4))
        fig.patch.set_facecolor(SURFACE)
        style(ax)
        xs = [c["budget"] for c in curve]
        ys = [c["mean_rate"] for c in curve]
        sd = [c["sd_rate"] for c in curve]
        ax.errorbar(xs, ys, yerr=sd, color=CAT[0], linewidth=2, marker="o",
                    markersize=5, capsize=3)
        ax.set_xscale("log", base=2)
        ax.set_xlabel("MC coalition samples per pair", fontsize=9, color=SECONDARY)
        ax.set_ylabel("B1 detection rate", fontsize=9, color=SECONDARY)
        ax.set_ylim(0, 0.4)
        ax.set_title(
            "Track B4: fork detection vs sampling budget\n(flat — the exact index "
            "already fails B1, so budget is not the bottleneck)",
            fontsize=9.5, color=INK, loc="left",
        )
        fig.text(0.01, 0.01, f"seed {seed} · experiments/08 + 10", fontsize=7, color=MUTED)
        fig.savefig(FIGURES / "fig_interaction_budget.png", dpi=160, bbox_inches="tight")
        plt.close(fig)


def fig_track_c(seed):
    path = RESULTS / "09_activations.json"
    if not path.exists():
        return
    r = json.load(open(path))
    layers = r["layers"]
    short = [ln.replace("chess_cnn.", "") for ln in layers]
    v = r["verdicts"]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8))
    fig.patch.set_facecolor(SURFACE)
    ax = axes[0]
    style(ax)
    x = np.arange(len(layers))
    ax.plot(x, v["C2_effective_rank_trained"], color=CAT[0], linewidth=2,
            marker="o", markersize=5, label="trained Maia-2")
    ax.plot(x, v["C2_effective_rank_random"], color=CAT[2], linewidth=2,
            marker="s", markersize=5, label="random init")
    ax.set_xticks(x, short, fontsize=8, color=SECONDARY)
    ax.set_ylabel("effective rank (participation ratio)", fontsize=9, color=SECONDARY)
    ax.legend(fontsize=8, frameon=False, labelcolor=SECONDARY)
    ax.set_title("C2: effective rank of activations vs depth", fontsize=10, color=INK, loc="left")

    ax = axes[1]
    style(ax)
    concepts = ["material", "mobility", "king_safety", "combined", "piece_count"]
    width = 0.38
    xs = np.arange(len(concepts))
    best_t = [
        max(r["per_layer"]["trained"][ln][c]["alignment"] for ln in layers)
        for c in concepts
    ]
    best_r = [
        max(r["per_layer"]["random_init"][ln][c]["alignment"] for ln in layers)
        for c in concepts
    ]
    ax.bar(xs - width / 2, best_t, width, color=CAT[0], label="trained")
    ax.bar(xs + width / 2, best_r, width, color=CAT[2], label="random init",
           edgecolor=INK, linewidth=0.4)
    ax.set_xticks(xs, concepts, fontsize=8, color=SECONDARY, rotation=15)
    ax.set_ylabel("best |r| with a Tucker factor", fontsize=9, color=SECONDARY)
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8, frameon=False, labelcolor=SECONDARY)
    ax.set_title("C1: concept alignment, best over depths", fontsize=10, color=INK, loc="left")
    fig.suptitle(
        "Track C: unsupervised Tucker factors of Maia-2 activations vs a random-init control",
        fontsize=10.5, color=INK,
    )
    fig.text(0.01, 0.01, f"seed {seed} · experiments/09 + 10", fontsize=7, color=MUTED)
    fig.tight_layout(rect=(0, 0.02, 1, 0.93))
    fig.savefig(FIGURES / "fig_activations.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = make_parser(__doc__).parse_args()
    FIGURES.mkdir(exist_ok=True)
    fig_track_a(args.seed)
    fig_track_b(args.seed)
    fig_track_c(args.seed)
    made = [p.name for p in sorted(pathlib.Path(FIGURES).glob("fig_*.png"))]
    print(f"figures present: {made}")


if __name__ == "__main__":
    main()
