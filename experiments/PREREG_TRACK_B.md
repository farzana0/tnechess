# Pre-registration — Track B: tactics as ground truth for interaction indices

Written 2026-07-03, after the literature scan and before any interaction
estimation ran. Frozen once experiments start.

## Positions (constructed, machine-verified, never hand-labeled)

Seeded generators (`src/tenchess/tactics.py`), 50 positions per condition:

- **fork**: a white knight attacks two black pieces (rook/bishop/queen on
  knight-attack squares); the knight is not attacked, the targets do not
  defend each other, Black to move, not in check; 2–4 **inert** filler pawns:
  they attack nothing, nothing attacks or defends them, and they sit outside
  promotion range of the 2-ply horizon. (Inertness was added after debugging
  the generator on 5 positions showed near-promotion filler pawns produce
  ±5–8 pawn interactions that dwarf any tactic — recorded in DECISIONS.md;
  the registered 50-position runs happen only after this file is frozen.)
  All verified with python-chess attack predicates at generation time.
- **fork-broken**: matched control — same material, one forked piece
  displaced by one king-step off the knight's attack set (same predicates
  otherwise).
- **pin**: a white bishop pins a black knight against a black *queen* on one
  diagonal ray (nothing between; strictly increasing value behind). We use a
  RELATIVE pin (against the queen) rather than the absolute pin of the track
  spec because kings are never coalition players in this codebase (masking a
  king is undefined), so a king-anchored triple cannot carry an interaction
  index. Deviation recorded in DECISIONS.md. Verified geometrically with
  attack maps.
- **pin-broken**: the queen displaced one king-step off the ray.

Coalition players are the non-king pieces (6–8 per position). The full
coalition value table (2^n ≤ 256 evaluations) is computed exactly.

## Value functions

- Primary: **2-ply alpha-beta negamax with material leaf evaluation**
  (`tactics.lookahead_value`) — a static evaluator provably cannot represent
  a fork (the threat lives one move ahead), so the primary oracle includes
  minimal look-ahead. Chosen before running; Stockfish is unavailable.
- Reported alongside: the static combined heuristic (expected to fail — a
  structural point, stated in advance).
- Negative control: the seeded random value function.

## Estimands

Exact pairwise Shapley interaction index SII(i,j) and third-order SII(i,j,k)
computed from the full table (Grabisch–Roubens discrete-derivative weights).

## Hypotheses

- **B1 (forks)**: per fork position, "detected" = both true pairs
  (knight, target1), (knight, target2) rank in the top 3 of all pairs by
  |SII|. Support: the detection count across 50 positions beats the exact
  combinatorial null (top-3 chosen at random; Poisson-binomial simulated with
  10k draws, seed 0) at one-sided p < 0.05, AND the detection rate on
  fork-broken controls is lower than on forks.
- **B1-secondary** (DISCLOSED PILOT: declared after inspecting 8 pilot
  positions during generator debugging, before the registered 50-position
  run; treat with the corresponding discount). The pilot showed the two true
  pairs are not symmetric — Black saves the more valuable piece, so the
  interaction concentrates on (knight, cheaper target). Secondary statistics:
  (i) "any-pair" detection = at least one true pair in the top 3, same null
  construction (10k Poisson-binomial draws), p < 0.05; (ii) the mean rank
  percentile of the two true pairs across positions, permutation null with
  10k draws, p < 0.05.
- **B2 (pins)**: per pin position, "hit" = |SII3(pinner, pinned, queen)|
  exceeds the median |SII3| over all triples. Support: hit rate > 0.5 with
  one-sided binomial p < 0.05 across 50 positions, AND hit rate exceeds the
  pin-broken control rate by > 0.10.
- **B3 (negative control)**: with the random value function, the B1 detection
  count is within the null (p ≥ 0.05). If it is not, Track B results are
  untrustworthy and we say so.
- **B4 (budget curve, descriptive)**: unbiased MC estimator of SII
  (uniform-size subset sampling; SII = E[Δij(S)]) at budgets m ∈
  {4, 8, 16, 32, 64, 128} sampled subsets per pair × 5 estimator seeds,
  evaluated from the exact table; report B1 detection rate vs m. No
  threshold — this is a measurement, with estimator bias/SE reported.

## What counts as a null result

B1 or B2 failing their thresholds is reported as "interaction indices do not
recover this tactic at this oracle/budget", not softened. Runtime cap 60 min;
if generation cannot reach 50 verified positions per condition in 10k
attempts, the achieved count is used and reported.
