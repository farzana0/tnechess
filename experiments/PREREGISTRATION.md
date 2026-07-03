# Pre-registration — tenchess main experiments

Written 2026-07-02, after the tensor representation (Phase 1) and data +
annotations (Phase 2) were committed, and **before any attribution or
decomposition code was run on the bundled games**. This file is frozen: it
will not be edited after experiments start. Any analysis not listed here is
post-hoc and will be labeled "Exploratory (not pre-registered)" in the blogpost.

## Setup common to all hypotheses

- Data: the 6 bundled pre-1900 games (`data/games.py`) and the 15 annotated
  key moments (`data/annotations.yaml`, fixed pre-analysis).
- Attribution players: occupied non-king squares of the annotated position.
- Attribution method (primary): Shapley values of the coalition game
  v(S) = value(board with squares outside S masked), estimated two ways:
  (i) Monte-Carlo permutation sampling with standard errors, and
  (ii) exact Shapley values of a rank-4 multilinear (CP) surrogate fitted to
  sampled coalitions ("TN-SHAP-style"). The primary statistic uses (ii);
  (i) is reported alongside as a check.
- Primary value function: the combined heuristic (`values.combined`).
  Primary masking baseline: empty-square removal.
- Squares are ranked by |φ| (magnitude of attribution).
- All permutation tests use n = 1000 permutations, seed 0.
- Significance threshold: p < 0.05. Per-position p-values are aggregated
  across the 15 moments with Stouffer's Z (equal weights).

## H1 — attributions concentrate on tactic squares

For each annotated moment with k annotated squares, compute the top-k overlap:
|top-k squares by |φ|  ∩  annotated squares| / k.

Null: k squares drawn uniformly without replacement from the position's
players (1000 draws). Per-position one-sided p = fraction of null draws with
overlap ≥ observed.

**Support**: Stouffer-aggregated p < 0.05 across the 15 moments AND mean
observed overlap > mean null overlap.
**Null result**: anything else. We commit to reporting it as a failure of H1.

## H2 — negative control: random value function

Same pipeline with `values.random_value` (seeded, deterministic per board).

**Expected (control passes)**: Stouffer-aggregated H1-style p ≥ 0.05 (no
significant concentration on annotated squares), and mean overlap within the
central 95% of the null distribution.
**Control failure**: significant concentration under the random value function.
If this happens the H1 result cannot be trusted and we commit to saying so
prominently (and it blocks publication per the publish criterion).

## H3 — CP temporal factors align with material swings

For each game: CP decomposition (tensorly parafac, rank 4, seed 0, normalized
factors) of G ∈ R^{T×8×8×19}. For each of the 4 components, take the ply with
the largest absolute one-step change of the temporal factor ("peak"). Collect
the ≤ 4 distinct peak plies per game. Statistic: mean |Δmaterial| (material
balance change of the played move, `values.material`) at those plies.

Null: the same number of distinct plies drawn uniformly from 1..T-1
(1000 draws). One-sided per-game p = fraction of draws with mean |Δmaterial|
≥ observed; aggregate across the 6 games with Stouffer's Z.

**Support**: aggregated p < 0.05. **Null result**: anything else, reported as such.
Rank 4 is fixed here in advance; the rank sweep r ∈ {2..8} is reported as
context (reconstruction-error curves) but only r = 4 is used for the H3 test.

## H4 — stability across masking baselines

For each annotated moment, with the combined value function, compute MC-Shapley
attributions under the three baselines (empty, modal-board, permuted-piece) and
the Spearman rank correlation ρ of |φ| between each pair of baselines.

**Support**: mean ρ over the 3 pairs × 15 moments > 0.5.
**Instability finding**: mean ρ ≤ 0.5 — we commit to reporting this
prominently as a methodological warning, not hiding it.

## Budgets (fixed for the primary analyses)

- MC Shapley: 100 permutations per (position, value fn, baseline); SEs reported.
- Surrogate: rank 4, 1500 sampled coalitions, ALS ≤ 60 sweeps, ridge 1e-6;
  held-out R² on 200 fresh coalitions reported next to every surrogate result.
- Each experiment script must finish in ≈5 minutes on CPU.

## What counts as an overall null result

If H1 fails, or H2's control fails, the headline conclusion of the writeup is
"these attributions do not (or cannot be shown to) track chess-meaningful
structure at this budget" — and that is a publishable, honest outcome of this
prototype. Confirmed hypotheses will be stated with their numbers; failed ones
will be stated as failures, not softened.
