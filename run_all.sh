#!/usr/bin/env bash
# Contract script: tests + every experiment, end to end, from a fresh clone.
# Usage: ./run_all.sh [seed]   (default seed 0)
set -euo pipefail
cd "$(dirname "$0")"

SEED="${1:-0}"
PY="${PYTHON:-.venv/bin/python}"
if [ ! -x "$PY" ]; then PY=python3; fi

echo "== tenchess run_all (seed=$SEED, python=$PY) =="
export MPLBACKEND=Agg
export PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}"

echo "-- tests --"
"$PY" -m pytest -q

mkdir -p results figures

echo "-- 01 tensorize --"
"$PY" experiments/01_tensorize_game.py --seed "$SEED"
echo "-- 02 square attribution --"
"$PY" experiments/02_square_attribution.py --seed "$SEED"
echo "-- 03 move attribution --"
"$PY" experiments/03_move_attribution.py --seed "$SEED"
echo "-- 04 CP decomposition --"
"$PY" experiments/04_cp_decomposition_game.py --seed "$SEED"
echo "-- 05 figures --"
"$PY" experiments/05_generate_figures.py --seed "$SEED"
echo "-- 06 exploratory (post-hoc, labeled) --"
"$PY" experiments/06_exploratory.py --seed "$SEED"
echo "-- 07 Track A: tablebase ranks (~2 min) --"
"$PY" experiments/07_tablebase_ranks.py --seed "$SEED"
echo "-- 08 Track B: interaction indices (~4 min) --"
"$PY" experiments/08_interactions.py --seed "$SEED"
if "$PY" -c "import maia2, torch" 2>/dev/null; then
  echo "-- 09 Track C: Maia-2 activations (downloads ~280MB once; ~30 min) --"
  "$PY" experiments/09_activations.py --seed "$SEED"
else
  echo "-- 09 Track C skipped (pip install torch maia2 to enable) --"
fi
echo "-- 11 follow-ups: corrected nulls, fork triangle, skewers, pin grid (~15 min) --"
"$PY" experiments/11_followup.py --seed "$SEED"
echo "-- 10 track figures --"
"$PY" experiments/10_track_figures.py --seed "$SEED"

echo "== run_all complete =="
