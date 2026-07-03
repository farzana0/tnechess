"""Track C: unsupervised tensor decomposition of Maia-2 activations, with a
random-initialized control net. Pre-registered: experiments/PREREG_TRACK_C.md.
"""

import random

import chess
import numpy as np
import tensorly as tl
import torch
from tensorly.decomposition import tucker

from common import Timer, make_parser, save_csv, save_json

from tenchess import values
from tenchess.data_io import load_games
from tenchess.decomposition import effective_rank

N_POSITIONS = 2000
LAYERS = ["chess_cnn.bn1", "chess_cnn.layers.1", "chess_cnn.layers.3", "chess_cnn.bn_last"]
TUCKER_RANKS = (8, 4, 4, 8)
N_PERM = 1000
BATCH = 64

CONCEPTS = {
    "material": values.material,
    "mobility": values.mobility,
    "king_safety": values.king_safety,
    "combined": values.combined,
    "piece_count": lambda b: float(len(b.piece_map())),
}


def build_dataset(seed: int) -> list[chess.Board]:
    boards = []
    for g in load_games().values():
        boards.extend(g["boards"])
    rng = random.Random(seed)
    bins = {0: [], 1: [], 2: [], 3: []}

    def bin_of(b):
        n = len(b.piece_map())
        return 0 if n <= 8 else 1 if n <= 16 else 2 if n <= 24 else 3

    for b in boards:
        bins[bin_of(b)].append(b)
    while sum(len(v) for v in bins.values()) < N_POSITIONS:
        b = chess.Board()
        for _ in range(rng.randint(4, 150)):
            moves = list(b.legal_moves)
            if not moves or b.is_game_over():
                break
            b.push(rng.choice(moves))
        bins[bin_of(b)].append(b.copy())
    # take evenly from bins, round-robin
    out = []
    order = sorted(bins, key=lambda k: -len(bins[k]))
    i = 0
    while len(out) < N_POSITIONS:
        k = order[i % 4]
        if bins[k]:
            out.append(bins[k].pop())
        i += 1
    return out


def load_models():
    from maia2 import model as m2

    trained = m2.from_pretrained("rapid", "cpu", save_root="data/raw/maia2_models")
    trained.eval()
    # identically configured, freshly initialized control (default init)
    torch.manual_seed(0)
    cfg = m2.parse_args("data/raw/maia2_models/config.yaml")
    control = m2.MAIA2Model(
        len(m2.get_all_possible_moves()), m2.create_elo_dict(), cfg
    )
    control.eval()
    # sanity: the two nets must now disagree
    assert not torch.allclose(
        next(trained.parameters()), next(control.parameters())
    )
    return trained, control


def collect_activations(model, boards, layer_names) -> dict[str, np.ndarray]:
    from maia2.utils import board_to_tensor, create_elo_dict

    elo_dict = create_elo_dict()
    mid = len(elo_dict) // 2
    acts = {ln: [] for ln in layer_names}
    hooks = []
    modules = dict(model.named_modules())

    def make_hook(name):
        def hook(_m, _inp, out):
            acts[name].append(out.detach().to(torch.float32).cpu().numpy())

        return hook

    for ln in layer_names:
        hooks.append(modules[ln].register_forward_hook(make_hook(ln)))
    with torch.no_grad():
        for i in range(0, len(boards), BATCH):
            chunk = boards[i : i + BATCH]
            x = torch.stack([board_to_tensor(b) for b in chunk])
            elos = torch.full((len(chunk),), mid, dtype=torch.long)
            model(x, elos, elos)
    for h in hooks:
        h.remove()
    return {ln: np.concatenate(v, axis=0) for ln, v in acts.items()}


def analyze(acts: dict, concepts: dict, seed: int) -> dict:
    out = {}
    rng = np.random.default_rng(seed)
    for ln, a in acts.items():
        a = a.transpose(0, 2, 3, 1)  # (N, 8, 8, C)
        a = a - a.mean(axis=0, keepdims=True)
        core, factors = tucker(
            tl.tensor(a), rank=list(TUCKER_RANKS), init="random",
            random_state=seed, n_iter_max=15,
        )
        pos_loadings = np.asarray(factors[0])  # (N, 8)
        layer_res = {"effective_rank": effective_rank(a.reshape(a.shape[0], -1))}
        for cname, cvec in concepts.items():
            cv = np.asarray(cvec)
            cors = [
                abs(float(np.corrcoef(cv, pos_loadings[:, k])[0, 1]))
                for k in range(pos_loadings.shape[1])
            ]
            obs = max(cors)
            null = np.zeros(N_PERM)
            for t in range(N_PERM):
                pv = rng.permutation(cv)
                null[t] = max(
                    abs(float(np.corrcoef(pv, pos_loadings[:, k])[0, 1]))
                    for k in range(pos_loadings.shape[1])
                )
            layer_res[cname] = {
                "alignment": obs,
                "perm_p": (1.0 + float((null >= obs).sum())) / (1.0 + N_PERM),
            }
        layer_res["spatial_factors"] = [
            np.outer(np.asarray(factors[1])[:, k], np.asarray(factors[2])[:, k]).tolist()
            for k in range(min(3, TUCKER_RANKS[1]))
        ]
        out[ln] = layer_res
    return out


def main() -> None:
    args = make_parser(__doc__).parse_args()
    with Timer() as timer:
        boards = build_dataset(args.seed)
        concepts = {
            name: np.array([fn(b) for b in boards]) for name, fn in CONCEPTS.items()
        }
        trained, control = load_models()
        results = {}
        for label, model in (("trained", trained), ("random_init", control)):
            with Timer() as t_fw:
                acts = collect_activations(model, boards, LAYERS)
            with Timer() as t_an:
                results[label] = analyze(acts, concepts, args.seed)
            results[label]["_forward_s"] = round(t_fw.elapsed, 1)
            results[label]["_analysis_s"] = round(t_an.elapsed, 1)
            del acts

    # verdicts
    c1_hits = []
    for ln in LAYERS:
        for cname in CONCEPTS:
            tr = results["trained"][ln][cname]
            rd = results["random_init"][ln][cname]
            if tr["perm_p"] < 0.05 and tr["alignment"] > rd["alignment"]:
                c1_hits.append(
                    {"layer": ln, "concept": cname,
                     "trained": tr["alignment"], "random": rd["alignment"],
                     "p": tr["perm_p"]}
                )
    eff_t = [results["trained"][ln]["effective_rank"] for ln in LAYERS]
    eff_r = [results["random_init"][ln]["effective_rank"] for ln in LAYERS]
    rel = [abs(t - r) / r for t, r in zip(eff_t, eff_r)]
    verdicts = {
        "C1_supported": len(c1_hits) > 0,
        "C1_hits": c1_hits,
        "C2_supported": max(rel) > 0.25,
        "C2_effective_rank_trained": eff_t,
        "C2_effective_rank_random": eff_r,
        "C2_max_relative_difference": max(rel),
    }

    rows = [
        {"net": label, "layer": ln, "concept": cname,
         "alignment": results[label][ln][cname]["alignment"],
         "perm_p": results[label][ln][cname]["perm_p"]}
        for label in results
        for ln in LAYERS
        for cname in CONCEPTS
    ]
    save_json(
        "09_activations",
        {"elapsed_s": round(timer.elapsed, 1), "n_positions": len(boards),
         "layers": LAYERS, "tucker_ranks": list(TUCKER_RANKS),
         "verdicts": verdicts, "per_layer": results},
        seed=args.seed,
    )
    save_csv("09_alignment", rows)
    print("C1:", verdicts["C1_supported"], f"({len(c1_hits)} hits)")
    print("C2:", verdicts["C2_supported"], "trained", eff_t, "random", eff_r)


if __name__ == "__main__":
    main()
