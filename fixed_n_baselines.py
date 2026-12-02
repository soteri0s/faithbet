# -*- coding: utf-8 -*-
"""Fixed-n baselines on the SAME per-round gap streams as the betting test.

Reads a results JSON that contains `gap_stream` per explainer per seed
(produced by run_benchmark.py) and computes, at the full fixed budget n=300:
  * exact one-sided sign test        H0: P(gap>0) <= 1/2
  * Wilcoxon signed-rank (normal approximation, tie/zero handling)
For the paper's fixed-n comparison: same decisions at n=300, but no early
stopping (betting stops at tau_W) and no validity under optional stopping.

Usage: python fixed_n_baselines.py results/results_text_infill_plaus_pair.json
"""
import json, sys
import numpy as np
from math import comb, erf, sqrt


def sign_test_p(gaps):
    g = np.asarray(gaps)
    g = g[g != 0.0]
    n, k = len(g), int((g > 0).sum())
    return sum(comb(n, j) for j in range(k, n + 1)) / 2.0 ** n


def wilcoxon_p(gaps):
    g = np.asarray(gaps, float)
    g = g[g != 0.0]
    n = len(g)
    r = np.abs(g).argsort().argsort() + 1.0          # ranks of |g| (ties rare: continuous)
    # midranks for exact ties
    a = np.abs(g)
    for v in np.unique(a):
        m = a == v
        if m.sum() > 1:
            r[m] = r[m].mean()
    Tp = float(r[g > 0].sum())
    mu = n * (n + 1) / 4.0
    var = n * (n + 1) * (2 * n + 1) / 24.0
    z = (Tp - mu - 0.5) / sqrt(var)
    return 0.5 * (1.0 - erf(z / sqrt(2.0)))          # one-sided


def main(path):
    d = json.load(open(path))
    r = d["results"][0]
    print(f"== D3 fixed-n baselines @ n=300 vs anytime-valid stopping "
          f"({path})")
    print(f"{'explainer':22s} {'sign p (med)':>13s} {'wilcoxon p (med)':>17s} "
          f"{'tau_W':>6s} {'verdict':>13s}")
    for e, v in r["explainers"].items():
        ps, pw = [], []
        for s in r["per_seed"]:
            gs = s["explainers"].get(e, {}).get("gap_stream")
            if not gs:
                continue
            ps.append(sign_test_p(gs))
            pw.append(wilcoxon_p(gs))
        if not ps:
            print(f"{e:22s}  -- no gap_stream (rerun with run_benchmark.py)")
            continue
        print(f"{e:22s} {np.median(ps):13.2e} {np.median(pw):17.2e} "
              f"{str(v['tau_W_median']):>6s} {v['verdict']:>13s}")
    print("\nReading: certified explainers should have tiny fixed-n p-values "
          "(same decision), but the betting test reached it at tau_W << 300 "
          "forward passes and stays valid if one peeks/extends; fixed-n does "
          "neither.")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else
         "../results_text_infill_plaus_pair.json")
