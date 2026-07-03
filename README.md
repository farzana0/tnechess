# tenchess

A small research prototype that represents chess games as tensors and asks one
question: **do tensor-network explainability tools (Shapley-style square
attribution through a low-rank surrogate, CP decomposition of the game tensor)
actually track anything chess-meaningful, or are they noise?**

This is exploratory research, not a product. Hypotheses, metrics, and thresholds
were fixed in [`experiments/PREREGISTRATION.md`](experiments/PREREGISTRATION.md)
before any experiment ran, and the results — including failures — are reported
as-is in [`RUN_REPORT.md`](RUN_REPORT.md) and [`blog/tenchess.md`](blog/tenchess.md).

## What is in here

- `src/tenchess/tensorize.py` — board tensor X ∈ R^{8×8×19}, a sparse affine
  move operator T_m with vec(X_{t+1}) = A_m vec(X_t) + b_m, game stack
  G ∈ R^{T×8×8×19}, move tensor M[t, from, to, promo].
- `src/tenchess/values.py` — cheap board → float value functions: material,
  mobility, king safety, a combined heuristic, a seeded random value function
  (negative control), and an optional Stockfish wrapper (skipped if not installed).
- `src/tenchess/attribution.py` — coalition masking with three baselines
  (empty-square, modal-board, permuted-piece), Monte-Carlo Shapley with standard
  errors, and a rank-r multilinear (CP) surrogate with exact Shapley values.
- `src/tenchess/decomposition.py` — CP decomposition of G and M via tensorly,
  rank sweeps, temporal-peak extraction.
- `data/games.py` — six famous pre-1900 games embedded as PGN (public domain);
  `data/annotations.yaml` — hand-annotated key moments, fixed before analysis.
- `experiments/01..05_*.py` — the experiments; every one takes `--seed`
  (default 0) and writes it into its outputs.

## Run everything

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
./run_all.sh
```

`run_all.sh` runs the test suite and then every experiment end-to-end on CPU;
the whole thing is designed to finish in minutes on a laptop. Results land in
`results/`, figures in `figures/`. Stockfish is optional: if
`shutil.which("stockfish")` finds nothing, the engine comparison is skipped and
noted in the output.

## Scope

The value functions are hand-tuned heuristics, the data is six games, the
surrogate is low-rank, and Shapley estimates are sampled. None of the numbers
here should be read as more than a first probe. See the Limitations section of
the blogpost before quoting anything.
