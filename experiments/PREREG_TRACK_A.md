# Pre-registration — Track A: tensor ranks of perfect play (tablebases)

Written 2026-07-03 after the literature scan (`RELATED_WORK.md`), before any
tablebase decomposition ran. Frozen once experiments start.

## Object

Self-generated DTM (distance-to-mate, in plies) tables for KRvK and, if the
generator finishes fast, KQvK — white to move, computed by retrograde
backward induction over all (wk, bk, piece) configurations, **validated** by
(i) known maxima (KRvK: mate in ≤ 16 moves; KQvK: ≤ 10 moves) and (ii) 200
seeded random winning positions played out greedily by DTM (White minimizes,
Black maximizes): every playout must mate in exactly the tabulated number of
plies. If validation fails, nothing downstream runs.

Two tensorizations, both reported:
(a) V64: 64×64×64 with square axes (wk, bk, piece);
(b) V8: 8^6 with factored coordinates (wk_f, wk_r, bk_f, bk_r, p_f, p_r).

Illegal/draw entries handled two ways, both reported: zero-fill and mean-fill
(mean of legal DTM values); **relative error is always computed on legal
entries only**.

## A1 — perfect play is low-rank; shuffled perfect play is not

Method: tensor-train (tensorly `tensor_train`) and Tucker decompositions,
sweeping ranks; compression ratio = #tensor entries / #parameters of the
decomposition.

Criterion (on the mean-filled V8 TT sweep, DTM values):
- **Support**: there exists a TT rank setting with compression ratio > 10×
  and legal-entry relative error < 5%, AND at that same rank setting the
  label-shuffled control (legal DTM values permuted among legal positions,
  seed 0 — identical marginals) has relative error > 2× the real tensor's.
- **Null result**: anything else, reported as such. If the real tensor does
  not reach <5% at >10×, A1 fails regardless of the control.

## A2 — boundary vs deep-win spectra differ

Matricize mean-filled V64 as (wk, piece) × (bk) — attacker/defender split —
restricted to two position subsets: the "deep" half (DTM above the legal
median) and the "shallow" half (DTM at or below median). Statistic: effective
rank (participation ratio of squared singular values) of each restricted
matricization (non-subset entries set to the subset mean).

- **Support**: the two effective ranks differ by more than 25% (relative to
  the smaller).
- **Null result**: anything else.

## Fixed parameters

TT rank sweep: uniform bond dimension r ∈ {2, 4, 8, 16, 32} for V8 (adapted
caps where dimensions bound the rank); Tucker ranks (r, r, r) with
r ∈ {4, 8, 16, 32} for V64. Seed 0 everywhere; one shuffle draw. Runtime cap
45 min total; if KQvK threatens the cap it is dropped with a note. WDL
(3-valued) fallback only if DTM decompositions blow up numerically; any such
switch is reported.

## Interpretation of factors

Heatmap plots of leading factors are **exploratory** regardless of outcome;
no hypothesis is attached to them.
