#!/usr/bin/env bash
# Vision experiments (ViT-B/16, Tiny-ImageNet, two-witness guard). One GPU
# recommended (1-3 hours on a mid-range GPU). Writes into results_rerun/.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=results_rerun; mkdir -p $OUT
V="--task vision --ood-score plausibility --guard-lm pair --vision-data imagenet --rounds 300 --seeds 3"

python run_vision_tiny.py $V --json $OUT/results_v_std_pair.json                                   # patch-zeroing
python run_vision_tiny.py $V --monotone --monotone-agg mean --json $OUT/results_v_mono_pair.json
python run_vision_tiny.py $V --mask infill --json $OUT/results_v_std_infill_pair.json              # blur-fill
python run_vision_tiny.py $V --mask infill --monotone --monotone-agg mean --json $OUT/results_v_mono_infill_pair.json
