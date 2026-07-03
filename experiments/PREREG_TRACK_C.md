# Pre-registration — Track C: tensor decomposition of a chess net's activations

Written 2026-07-03 after choosing the path and BEFORE running any activation
analysis. Frozen once experiments start.

## Path chosen: Path 1 (real engine net)

**Maia-2 "rapid"** (Tang et al., NeurIPS 2024; `pip install maia2`,
23.3M params, CNN stem + residual tower + ELO-aware transformer), weights
auto-downloaded from the authors' Google Drive links to `data/raw/`
(gitignored); the fetch is reproduced by `experiments/09_activations.py`.
License: the maia2 repository (github.com/CSSLab/maia2) is research code
released by CSSLab; weights are used here for analysis only. Maia-2 is
trained on human games (move prediction), NOT on our Phase-3 heuristics, so
concept alignment is not circular by construction.

**Control**: an identically-configured MAIA2Model with fresh random
initialization (same architecture, no trained weights), run through the
identical pipeline. No trained-vs-random comparison, no claim.

## Setup (fixed)

- Dataset: 2,000 positions — all positions of the 6 bundled games plus
  seeded random legal-game positions, stratified into four piece-count bins
  (3–8, 9–16, 17–24, 25–32) as evenly as the sources allow. Seed 0.
- Inputs: maia2's own `board_to_tensor`; both ELO inputs fixed to the middle
  category.
- Activation taps (4 depths of the convolutional tower): `chess_cnn.bn1`,
  `chess_cnn.layers.1`, `chess_cnn.layers.3`, `chess_cnn.bn_last`, each an
  (N, C, 8, 8) tensor.
- Concepts (computed per position by Phase-3 code, independent of the net):
  material, mobility, king_safety, combined, piece_count.

## C1 — factor/concept alignment (trained > random)

Per depth: mean-center over positions, Tucker decomposition of (N, 8, 8, C)
with ranks (8, 4, 4, 8), seed 0. Alignment of a concept = max |Pearson r|
between the concept vector and the 8 position-mode factor columns.
Permutation null: 1,000 permutations of the concept vector (seed 0), null
statistic = max |r| over the trained net's 8 columns.

**Support**: at ≥1 depth, ≥1 concept has permutation p < 0.05 AND trained
alignment > the random net's alignment for that concept at the same depth.
**Null result**: anything else.

## C2 — effective rank vs depth differs from the random net

Per depth: effective rank (participation ratio of squared singular values) of
the (N) × (8·8·C) matricization, mean-centered.

**Support**: max over depths of |eff_trained − eff_random| / eff_random > 0.25.
**Null result**: anything else.

## C3 — exploratory only

Spatial factor heatmaps (trained vs random side by side); described, not
tested. Runtime cap 90 min total; if Tucker exceeds it, N drops to 1,000
with a note. If the pipeline breaks irrecoverably, the track is aborted and
RUN_REPORT.md says where.
