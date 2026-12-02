#!/usr/bin/env bash
# Synthetic validation: numbers and figures of the paper (pure NumPy, ~2 min).
set -euo pipefail
cd "$(dirname "$0")/.."
python -m faithbet.test_accumulators
python make_figures.py --reps 2000 --out figures
cat figures/synthetic_numbers.txt
