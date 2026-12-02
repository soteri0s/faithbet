#!/usr/bin/env bash
# Planted explainers of known status (oracle / anti-oracle / OOD-pure) and the
# 2x2 diagnostic. Writes into results_rerun/.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=results_rerun; mkdir -p $OUT
B="--task text --rounds 300 --seeds 3 --semisynth"

# planted explainers: free-energy vs plausibility score under in-painting, and free energy under [MASK]
python run_benchmark.py $B --mask infill  --ood-score energy       --json $OUT/results_gt_energy_infill.json
python run_benchmark.py $B --mask infill  --ood-score plausibility --json $OUT/results_gt_plaus_infill.json
python run_benchmark.py $B --mask default --ood-score energy       --json $OUT/results_gt_energy.json
# planted oracle under the fluent adversarial operator
python run_benchmark.py $B --mask adversarial --ood-score plausibility --guard-lm pair \
    --json $OUT/results_adversarial_oracle.json

# 2x2 diagnostic (manifold vs effect): BERT and RoBERTa-large
python disentangle.py --task text --rounds 200 --json $OUT/results_disentangle_text.json
python disentangle.py --task text --rounds 200 \
    --text-model siebert/sentiment-roberta-large-english --json $OUT/results_disentangle_roberta.json
# self-tests of the diagnostic on synthetic data with known structure
python disentangle.py --synthetic manifold
python disentangle.py --synthetic effect
