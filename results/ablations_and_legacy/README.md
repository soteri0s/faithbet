# Ablations and earlier guard variants

These files are not used in the tables of the paper; they document the path
to the final guard.

| files | what they are |
|---|---|
| `*_pair_cleanpool.json` | two-witness guard with the clean-grown pool (`--pool-protocol clean`), the ablation mentioned in the paper. `results_roberta_pair_cleanpool.json` uses `textattack/roberta-base-SST-2`, not the RoBERTa-large model of the paper. |
| `*_gpt2guard.json` | guard with GPT-2 as its only scorer (`--guard-lm gpt2`, clean-grown pool) |
| `results_text_infill_plaus.json` | guard with the MLM score as its only witness (`--guard-lm bert`, clean-grown pool) |
| `results_v_std_tiny.json`, `results_v_mono_tiny.json` | vision with the intensity score as the only witness, before the structural (DINO) witness was added |
