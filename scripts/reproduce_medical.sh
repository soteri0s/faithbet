#!/usr/bin/env bash
# Medical experiment (open chest X-ray DenseNet via torchxrayvision, air baseline,
# intensity witness). Writes into results_rerun/.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=results_rerun; mkdir -p $OUT
python run_benchmark.py --task medical --rounds 300 --seeds 5 --ood-score plausibility \
    --json $OUT/results_medical_plausibility.json
