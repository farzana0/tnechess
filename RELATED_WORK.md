# Related work (web scan, 2026-07-02)

Scanned before pre-registering Tracks A–C. Searches: "tensor train" tablebase,
tensor decomposition endgame, MPS chess, Shapley interaction benchmark,
Faith-SHAP, chess tactics ground truth attribution, AlphaZero concepts, Leela
learned look-ahead, tensor-network NN compression, chess SHAP/saliency.

## Tensor compression of endgame tablebases (Track A)

We could not find prior work applying TT/Tucker/CP decomposition to chess
endgame tablebases. Searches for "tensor train tablebase", "tensor
decomposition endgame", and low-rank tablebase analysis returned tensor-train
compression of unrelated scientific data (e.g.
[TT compression of DEM simulation data](https://arxiv.org/pdf/2210.08399),
[TensorCodec](https://arxiv.org/pdf/2309.10310)) and the standard
domain-specific tablebase compression literature
([Chessprogramming wiki](https://www.chessprogramming.org/Endgame_Tablebases),
[Wikipedia](https://en.wikipedia.org/wiki/Endgame_tablebase)) — run-length /
block entropy coding, not multilinear factorization. **Verdict: apparently
unoccupied** (inconclusive as always with negative searches); the honest claim
is "we could not find prior work", not "none exists".

## Shapley interactions and their benchmarks (Track B)

- [Faith-Shap (Tsai, Yeh, Ravikumar, JMLR 2023)](https://jmlr.org/papers/v24/22-0202.html)
  defines the faithful Shapley interaction index via interaction extensions of
  the Shapley axioms.
- [shapiq (Muschalik et al., NeurIPS 2024 D&B)](https://proceedings.neurips.cc/paper_files/paper/2024/file/eb3a9313405e2d4175a5a3cfcd49999b-Paper-Datasets_and_Benchmarks_Track.pdf)
  ships ~100 benchmark games with precomputed ground-truth Shapley values and
  2nd-order interactions; evaluation is approximation quality (MSE, Prec@10)
  against exact enumeration — i.e. the "ground truth" is the *index itself*,
  not an external semantic label of which interactions are real.
- [KernelSHAP-IQ](https://arxiv.org/pdf/2405.10852) and
  [proxy-based approximation of interactions](https://arxiv.org/pdf/2605.22738)
  are estimator papers in the same vein.
- Closest to our main track:
  [Towards Piece-by-Piece Explanations for Chess Positions with SHAP (Spinnato, 2025)](https://arxiv.org/abs/2510.25775)
  computes **first-order** SHAP over pieces via ablation against an engine
  eval. No interaction indices, no pre-registered tactic ground truth, no
  tensor-network surrogate.
- [SARFA (Puri et al., ICLR 2020)](https://arxiv.org/abs/1912.12191) computes
  perturbation saliency (piece removal) for chess agents; evaluation is
  human-interpretability plus a chess-puzzle dataset, first-order only.
- [ChessQA (CSSLab)](https://github.com/CSSLab/chessqa-benchmark) provides
  motif labels (pin, fork, skewer…) as ground truth — but for LLM chess
  *understanding*, not for attribution methods.

**Verdict: partially done.** Piece-level first-order SHAP on chess exists
(Spinnato 2025; SARFA 2020). Using *constructed tactics as semantic ground
truth for interaction-order attribution* (fork = labeled pair, pin = labeled
triple) appears unoccupied: the shapiq-style benchmarks test estimator
convergence, not whether the index recovers known semantic interactions. Our
novelty claim in the blogpost is scoped accordingly.

## Concept probing in chess networks (Track C framing)

- [McGrath et al., "Acquisition of Chess Knowledge in AlphaZero" (PNAS 2022)](https://arxiv.org/abs/2111.09259):
  linear probes show a broad set of human chess concepts (material, mobility,
  king safety, …) become linearly decodable from AlphaZero's activations over
  training; includes when/where analyses and Kramnik's qualitative opening
  study. Supervised probing — the concepts are specified in advance.
- [Jenner et al., "Evidence of Learned Look-Ahead in a Chess-Playing Neural
  Network" (NeurIPS 2024)](https://arxiv.org/abs/2406.00877): causal
  interventions and attention analysis on Leela show internal representation
  of future optimal moves (probe predicts the move two plies ahead at 92% in
  forced lines); follow-ups
  ([2505.21552](https://arxiv.org/abs/2505.21552),
  [2508.21380](https://arxiv.org/pdf/2508.21380)) find the look-ahead is
  context-dependent and can be overridden by learned priors.
- The open variant Track C targets — **unsupervised** tensor decomposition of
  activations, judged against a random-init control — we could not find done
  for chess networks. Tensorization-for-interpretability is explicitly called
  "underexplored" in
  [arXiv 2505.20132](https://arxiv.org/html/2505.20132v1). **Verdict:
  apparently unoccupied for chess, but the supervised-probe literature is
  strong, so any claim must be about the unsupervised/control methodology.**

## Tensor-network compression of neural networks (framing)

[Novikov et al., "Tensorizing Neural Networks" (NeurIPS 2015)](http://papers.neurips.cc/paper/5787-tensorizing-neural-networks.pdf)
compressed dense layers with TT ("matrix product operator") factorizations up
to 200,000× per layer with small accuracy loss;
[Stoudenmire & Schwab](https://tensornetwork.org/ml/) started the MPS-for-ML
line, and reviews ([2209.09098](https://arxiv.org/pdf/2209.09098),
[2303.13635](https://arxiv.org/pdf/2303.13635)) survey the field. This
motivates asking how much multilinear structure chess objects themselves have
(Track A) rather than only using TT as a compression trick.

## Consequences for our claims

- Main track (first-order square attribution on games): **not novel as a
  method** — SARFA and Spinnato 2025 precede us; our contribution is the
  pre-registered tactic-ground-truth evaluation, the negative control, and the
  finding that heuristic coalition games are near-rank-4 multilinear.
- Track A: claim as "first tensor-rank analysis of a tablebase that we could
  find"; hedge accordingly.
- Track B: claim the *semantic ground-truth benchmark* angle, cite shapiq and
  Faith-Shap as the estimator-benchmark context, ChessQA for motif labels.
- Track C: claim only the unsupervised + random-init-control methodology;
  McGrath et al. own the concept-probing result.
