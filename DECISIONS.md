# Decisions log

Judgment calls, with rationale. Mirrored in RUN_REPORT.md.

1. **Python environment.** The cluster's system Python 3.10 lacks `ensurepip`
   and the available conda base is Python 3.7. Created `.venv` with
   `python3 -m venv --without-pip` and bootstrapped pip via `get-pip.py`.
   Dependencies pinned in `pyproject.toml` to the exact versions installed.
2. **Stockfish absent** on this machine (`shutil.which("stockfish")` → None).
   All engine-dependent comparisons are skipped and marked as such in outputs.
3. **Kings are never maskable.** Removing a king produces positions where most
   chess semantics (legality, check) break down. Attribution players are the
   occupied non-king squares. This follows chess-saliency practice (e.g. SARFA).
4. **"Mean-board" baseline implemented as modal-board.** Value functions take
   discrete boards, so a fractional mean tensor is not evaluable by them. The
   mean-board analog used: each masked square is filled with the *modal content*
   (most frequent piece-or-empty) of that square across all snapshots of the
   same game. Named `modal` in code.
5. **Permuted-piece baseline** draws one random permutation of the masked
   squares' contents per Shapley sample (seeded), i.e. a reference board per
   sample, keeping material constant.
6. **Fullmove number is not encoded** in the board tensor (no strategic
   content); roundtrip tests compare all board state except the fullmove counter.
7. **Move operator is affine, not linear**: side-to-move flip and en-passant /
   halfmove-clock updates need a constant term, so T_m is (A sparse, b dense)
   with vec(X') = A vec(X) + b. A and b are built from the move plus the local
   context needed to determine the transformation (moving piece type, capture
   flag, castling/ep flags) — documented in the docstring.
8. **Attribution ranking uses |φ|** (magnitude): a square can matter by
   helping either side; the annotations mark involvement, not sign.
9. **Results and figures are committed.** They are small (KB-scale) and make
   the blogpost verifiable; `run_all.sh` regenerates all of them from scratch.
   Bit-exactness across BLAS builds is not guaranteed; statistical conclusions
   are seed-fixed and stable.
10. **Pre-registered H1/H3 aggregation reported as-is despite a specification
    flaw.** Stouffer's Z over discrete permutation p-values lets zero-overlap
    moments (p = 1.0) dominate the aggregate. We discovered this only when the
    results came in. The registered analysis is reported unchanged (H1 and H3
    fail); a better aggregate (mean-overlap permutation test) is reported
    separately and clearly labeled exploratory in `experiments/06_exploratory.py`
    and the blogpost.
11. **No new online objects.** `gh` is not installed on this machine, no
    remote is configured for a public tenchess repo, so all commits stay local
    unless an already-authenticated remote exists (checked in Phase 8).
12. **Track B generator debugging before freeze.** A 5-position pilot showed
    non-inert filler pawns (near promotion, mutually capturable) generate
    ±5–8 pawn interactions that drown any tactic under the 2-ply oracle;
    fillers were made inert (attack nothing, unattacked, out of promotion
    range). An 8-position pilot then showed the two fork pairs are
    asymmetric (Black saves the more valuable piece). Both pilots are
    disclosed in PREREG_TRACK_B.md; the original both-pairs-top-3 criterion
    stays primary, the pilot-informed statistics are labeled secondary.
13. **Relative pins instead of absolute** in Track B: kings are never
    coalition players (decision 3), so a king-anchored triple has no
    interaction index; the pin is against the queen instead.
14. **Percentile statistic degenerate under ties.** F2's registered
    "percentile of the true triple" is uninformative when third-order indices
    are exactly zero for most triples (percentile 1.0 by <=-counting while
    the strict above-median hit is false). The strict hit statistic is the
    conservative one and carries the verdicts; the tie structure itself is
    reported as an exploratory diagnostic (results/11_tie_diagnostic.json).
