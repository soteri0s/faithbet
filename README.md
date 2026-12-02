# FaithBet: anytime-valid, OOD-aware faithfulness testing for deep-network explanations

Code, result files and technical appendix for the paper

> **Anytime-Valid, OOD-Aware Faithfulness Testing for Deep-Network Explanations**
> Konstantinos Bouras, Loukas Papadoulas, Sotirios Chatzis. AAAI 2027.

The test asks whether hiding the units that an explanation highlights hurts a
classifier more than hiding a random set of equal size. It is a sequential bet:
the accumulated wealth controls false certification under any stopping rule.
A conformal test martingale on the same masked inputs (the *OOD guard*)
vetoes the verdict when masking leaves the data manifold.

- `paper/technical_appendix.pdf`: proofs and additional results.
- `results/`: the JSON files behind the tables of the paper.
- Everything below reproduces those files.

## Layout

| path | contents |
|------|----------|
| `faithbet/` | core estimators, pure NumPy: betting martingale (Theorem 1), conformal test martingale (Theorem 2), conformal p-value, e-BH; unit tests |
| `run_benchmark.py` | the benchmark runner: text (BERT / RoBERTa), vision (ViT-B/16), medical (chest X-ray DenseNet); all explainers, operators, guard scores and both guard variants |
| `run_vision_tiny.py` | same CLI as `run_benchmark.py`; pins the vision data to `zh-plus/tiny-imagenet` |
| `guard_comparison_input.py` | the guard run on the comparison inputs (technical appendix) and a cross-platform check of the salient-set guard |
| `disentangle.py` | the 2x2 diagnostic (manifold vs. effect) |
| `fixed_n_baselines.py` | sign test and Wilcoxon test on the per-round gap streams |
| `make_figures.py`, `synthetic.py` | synthetic validation: numbers and figures |
| `diag_imgscore.py` | diagnostic of the image intensity score |
| `scripts/` | one script per group of experiments |
| `results/` | result files used in the paper; `results/ablations_and_legacy/` holds ablations and earlier guard variants |

## Setup

```bash
pip install -r requirements.txt
python -m faithbet.test_accumulators      # guarantees of the estimators, no torch needed
```

No model is trained. Models and data are downloaded from the Hugging Face Hub
on first use: `textattack/bert-base-uncased-SST-2`, `bert-base-uncased`,
`gpt2`, `distilbert-base-uncased`, `siebert/sentiment-roberta-large-english`,
`roberta-base`, `google/vit-base-patch16-224`, `facebook/dino-vits16`,
SST-2 (`nyu-mll/glue`), `zh-plus/tiny-imagenet`, and the chest X-ray model of
`torchxrayvision`.

## The test in a few lines

```python
from faithbet.accumulators import BettingMartingale, ConformalTestMartingale, conformal_pvalue

wealth, guard = BettingMartingale(mu0=0.5), ConformalTestMartingale()
for t in range(T_max):
    U = ...            # bounded signal in [0,1]: psi(D(x,A) - D(x,B))
    wealth.update(U)
    guard.update(conformal_pvalue(score_of_masked_input, pool))
    pool.append(score_of_masked_input)
    if guard.flag(delta):
        verdict = "quarantined"; break
else:
    verdict = "faithful" if crossed_1_over_alpha else "inconclusive"
```

`run_benchmark.py` implements Algorithm 1 of the paper. A certification stands
only if the guard stays silent over the whole budget (`--verdict-rule silence`,
the default). Each JSON also stores the verdict under the earlier rule that
stops at the first crossing (`verdict_race`).

## Reproducing the paper

| result in the paper | command | result file |
|---|---|---|
| Synthetic validation (figure, numbers) | `bash scripts/reproduce_synthetic.sh` | `figures/synthetic_numbers.txt` |
| Planted explainers (oracle, anti-oracle, OOD-pure) | `bash scripts/reproduce_controls.sh` | not included, see below |
| 2x2 diagnostic | `bash scripts/reproduce_controls.sh` | `results_disentangle_roberta.json` (RoBERTa); BERT not included |
| Wealth and rounds, verdicts: text | `bash scripts/reproduce_text.sh` | `results_text_infill_plaus_pair.json`, `results_text_lime_shap.json` |
| Wealth and rounds, verdicts: vision | `bash scripts/reproduce_vision.sh` | `results_v_std_pair.json` |
| Wealth and rounds, verdicts: medical | `bash scripts/reproduce_medical.sh` | not included, see below |
| [MASK] operator | `bash scripts/reproduce_text.sh` | `results_text_mask_pair.json` |
| Blur-fill operator (vision) | `bash scripts/reproduce_vision.sh` | `results_v_std_infill_pair.json`, `results_v_mono_infill_pair.json` |
| RoBERTa-large | `bash scripts/reproduce_text.sh` | `results_roberta_pair.json` |
| Fluent adversarial operator | `bash scripts/reproduce_text.sh` (oracle row: `reproduce_controls.sh`) | `results_adversarial_pair.json`; oracle row not included |
| Stricter null (appendix) | text and vision scripts | `results_t_mono_pair.json`, `results_v_mono_pair.json` |
| Fixed-n baselines | `python fixed_n_baselines.py results/results_text_infill_plaus_pair.json` | printed |
| Effect sizes (appendix) | fields `aopc_gap`, `coeff_F`, `gap_stream` | `results_text_infill_plaus_pair.json`, `results_text_lime_shap.json` |
| Guard on the comparison input (appendix) | `python guard_comparison_input.py` | `results_text_guard_comparison_input.json` |

Fields of a result file, per explainer and seed: `e_value` (final wealth),
`rounds_to_significance` (first round with wealth at least 1/alpha), `tau_ood`
(first round at which the guard fires), `verdict`, `ood_quarantine_frac`
(fraction of rounds with the guard above 1/delta), `guard_components_final`
(the two witnesses at the end of the run), `aopc_gap`, `coeff_F`, and
`gap_stream` (per-round raw gaps).

### What is not included

The JSON files of four results were not preserved: the planted-explainer
table, the planted-oracle row of the adversarial table, the BERT half of the
2x2 diagnostic, and the medical column. The scripts above regenerate them.
These runs were produced with the earlier
pool variant of the guard (`--pool-protocol clean`, a pool that grows with
clean inputs); the scripts use the final online protocol
(`--pool-protocol tested`), so flag rates can differ slightly from the paper.
Add `--pool-protocol clean` to match the original configuration.

### Notes on reproducibility

- **Seeds.** One integer seed per run drives the comparison sets. The case
  sequence, the in-painting operator (the most likely word under the masked
  language model) and the salient-set guard stream are deterministic.
- **Platforms.** The text results in `results/` were computed on an Apple M3
  (MPS). On a CPU-only Linux machine the salient-set guard reproduces them to
  the reported precision (`salient_set_check` in
  `results_text_guard_comparison_input.json`). Gradient-based explainers can
  differ in the last digits across back-ends, which can move a crossing round
  by a few rounds.
- **Vision data.** Use `run_vision_tiny.py`: `run_benchmark.py --vision-data
  imagenet` tries Imagenette first and may silently change the dataset.
- **Two-witness level.** With two witnesses the guard thresholds the average
  of two martingales that live in different filtrations; its false-quarantine
  probability is bounded by 2*delta (union bound), as stated in the paper.
- **Synthetic numbers.** `make_figures.py` produces the figures and the
  numbers quoted in the paper from one seeded run (2,000 replications).
  `synthetic.py` prints the same numbers without plotting.

## Citation

```bibtex
@inproceedings{bouras2027faithbet,
  title     = {Anytime-Valid, {OOD}-Aware Faithfulness Testing for Deep-Network Explanations},
  author    = {Bouras, Konstantinos and Papadoulas, Loukas and Chatzis, Sotirios},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```
