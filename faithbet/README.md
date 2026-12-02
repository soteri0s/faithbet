# faithbet (core package)

Reference implementation of the paper's estimators. The accumulators are pure
NumPy and need no deep-learning stack.

| file | contents | deps |
|------|----------|------|
| `accumulators.py` | `BettingMartingale` (Theorem 1), `ConformalTestMartingale` (Theorem 2), `conformal_pvalue`, `ebh`, `azuma_halfwidth` | numpy |
| `metrics.py` | `aopc`, `aopc_vs_random` (classical point metric, for comparison) | numpy |
| `perturb.py` | paired perturbation and the bounded signal `U_t` | numpy |
| `test_accumulators.py` | checks of the guarantees, no torch needed | numpy |
| `explainers.py`, `models.py`, `run.py` | a small end-to-end *template* (`dummy` / `bert` / `vit` backends) | torch, transformers for `bert`/`vit` |

```bash
python -m faithbet.test_accumulators                    # verifies the guarantees
python -m faithbet.run --backend dummy --json out.json  # full pipeline, no torch
```

The results of the paper are **not** produced by the template in `run.py` but
by `run_benchmark.py` in the repository root (integrated gradients,
grad x input, LIME/KernelSHAP, the plausibility guard with two witnesses, the
chest X-ray model). See the top-level README.
