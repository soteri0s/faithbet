#!/usr/bin/env bash
# Text experiments (BERT/SST-2 unless noted). About 35 min per 5-seed run on an
# Apple M3 (MPS); several hours on a 2-core CPU. Writes into results_rerun/.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=results_rerun; mkdir -p $OUT
COMMON="--task text --rounds 300 --ood-score plausibility --guard-lm pair"

# main text run (wealth/round table, verdict table, effect sizes, fixed-n baselines)
python run_benchmark.py $COMMON --mask infill --seeds 5 --json $OUT/results_text_infill_plaus_pair.json
# LIME and KernelSHAP
python run_benchmark.py $COMMON --mask infill --seeds 5 --lime-only --json $OUT/results_text_lime_shap.json
# [MASK] operator
python run_benchmark.py $COMMON --mask default --seeds 3 --json $OUT/results_text_mask_pair.json
# fluent adversarial operator
python run_benchmark.py $COMMON --mask adversarial --seeds 5 --json $OUT/results_adversarial_pair.json
# stricter (subset-size-averaged) null
python run_benchmark.py $COMMON --mask infill --seeds 3 --monotone --monotone-agg mean --json $OUT/results_t_mono_pair.json
# RoBERTa-large
python run_benchmark.py $COMMON --mask infill --seeds 5 \
    --text-model siebert/sentiment-roberta-large-english --json $OUT/results_roberta_pair.json
# guard on the comparison input (technical appendix)
python guard_comparison_input.py --seeds 0 1 2 3 4 --rounds 300 \
    --json $OUT/results_text_guard_comparison_input.json
# fixed-n baselines on the gap streams of the main run
python fixed_n_baselines.py $OUT/results_text_infill_plaus_pair.json
