# Pre-registration — follow-up experiments (F1–F4)

Written 2026-07-03, after the Track A/B/C results and the B3 null diagnosis,
BEFORE any follow-up analysis ran. Frozen once experiments start. Total
runtime cap ~90 min; seed 0 throughout.

## F1 — corrected null for the detection tests (re-analysis, no new positions)

The original B1/B3 null drew the top-3 pair set independently of the pair
structure; the B3 control showed it is anti-conservative when the two true
pairs share a piece. Corrected null: a **within-position star permutation** —
relabel which "star" (center piece i plus two distinct partners j, k) is the
true tactic, uniformly over all stars of the position, keeping the observed
|SII| rank vector fixed. Per position the null detection probability is
computed exactly by enumerating all n·C(n−1,2) stars; positions are
aggregated with a 10k-draw Poisson-binomial simulation (seed 0).

The fork and pin positions are regenerated with the identical seed and
generator stream as `08_interactions.py`; the run asserts every FEN matches
`results/08_interaction_positions.csv` before proceeding (same data, no new
positions). Both nulls are reported side by side for every value function ×
condition cell of B1, and for B2 the original above-median binomial is
reported next to a percentile version (true triple's exact percentile among
all triples, aggregated against a 10k uniform-percentile null).

**Registered predictions**: (i) B2 survives the corrected analysis
(aggregate p < 0.05 on pins and the pin-vs-broken contrast persists);
(ii) the marginal B1 positives under the old null — the random-value joint
p = 0.009 and the static-combined joint p = 0.033 — shrink to p ≥ 0.05 under
the star null.

## F2 — the fork triangle at third order (headline follow-up)

On the same fork/broken tables (lookahead2 primary; static and random also
reported): hit = |SII3(knight, target1, target2)| above the position's median
|SII3| over all triples.

**Support**: hit rate on forks > 0.5 with one-sided binomial p < 0.05 AND
fork rate − broken rate > 0.10 (identical criterion form to B2). This
directly tests "a fork is a third-order object" — the diagnosis the pairwise
failure suggested.

## F3 — skewers: a third tactic class at a known order

New generator (`generate_skewer`): a white bishop attacks a black **queen**
on a diagonal with a black **rook** behind on the same ray (value-reversed
pin; the bishop x-rays the rook through the queen; nothing between; inert
fillers, Black to move, bishop unattacked — same predicate discipline as the
fork/pin generators). Broken control: the rook one king-step off the ray.
50 positions or as many as 10k attempts yield.

**Registered predictions**: (i) order-3 recovers it — |SII3(bishop, queen,
rook)| above-median hit rate > 0.5, binomial p < 0.05, and exceeds the broken
rate by > 0.10; (ii) order-2 does **not** — the (bishop, rook) pair's
above-median rate exceeds the broken rate by ≤ 0.10. Both outcomes reported
regardless. (A plausible failure mode for (ii), noted in advance: in
coalitions without the queen the bishop attacks the rook directly, which
could leak the tactic into second order.)

## F4 — pin robustness grid

Pin recovery (B2 criterion) across value functions {combined_static, random,
lookahead depth 1, depth 2, depth 3}. Depth-2/static/random reuse the F1
recomputation; depths 1 and 3 are new. Runtime guard: if depth 3 projects
past 30 min, it drops to the first 25 pin pairs with a note. Descriptive —
the full (rate_pin, rate_broken, difference) grid is reported; no single
pass/fail threshold beyond noting which cells meet the B2 criterion.

## Nulls, seeds, reporting

All simulations seed 0, n = 10,000. Every cell lands in
`results/11_followup.json` + CSVs; verdicts go to RUN_REPORT.md. Failed
predictions are reported as failures.
