# -*- coding: utf-8 -*-
"""Guard on the comparison input (text, in-painting, two-witness guard).

The benchmark guards the salient-set input Pi_A(x_t). This script runs the
SAME two-witness guard (same scores, calibration pool, online pool protocol,
betting functions, threshold) on the comparison inputs Pi_B(x_t) of the main
text run, i.e. the random k-subsets that every explainer is compared against.

It reproduces the comparison sets of `run_benchmark.py --task text --mask
infill --guard-lm pair` exactly: the benchmark draws them from
numpy.random.default_rng(seed) in an order that does not depend on the
saliency values, so no explainer has to be recomputed (integrated gradients is
stubbed out for speed; its values are never used here).

As a cross-platform check it also recomputes the salient-set guard streams of
raw attention and grad x input (deterministic given the case sequence) and
records the witness values at the first firing round and at the end of the
run.

Equivalent, but about five times slower:
    python run_benchmark.py --task text --rounds 300 --seeds 5 \
        --ood-score plausibility --mask infill --guard-lm pair --guard-both

Usage:  python guard_comparison_input.py --seeds 0 1 2 3 4 --rounds 300 \
            --json results/results_text_guard_comparison_input.json
"""
from __future__ import annotations
import argparse
import json
import time

import numpy as np

import run_benchmark as rb
from run_benchmark import PairGuard, conformal_pvalue

EXPLAINERS = ["raw_attention", "rollout", "integrated_gradients",
              "grad_x_input", "prototype", "random"]


def new_guard(calib):
    c = np.asarray([list(map(float, r)) for r in calib])
    return PairGuard(), list(c[:, 0]), list(c[:, 1])


def step(guard, pool1, pool2, score, delta):
    """One round of the tested-pool online protocol; returns (fired, value)."""
    guard.update_pair(conformal_pvalue(float(score[0]), np.asarray(pool1)),
                      conformal_pvalue(float(score[1]), np.asarray(pool2)))
    pool1.append(float(score[0]))
    pool2.append(float(score[1]))
    return guard.flag(delta), float(guard.value)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--rounds", type=int, default=300)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--delta", type=float, default=0.05)
    ap.add_argument("--n-calib", type=int, default=200)
    ap.add_argument("--skip-salient", action="store_true",
                    help="skip the salient-set cross-check")
    ap.add_argument("--json", default="results_text_guard_comparison_input.json")
    a = ap.parse_args()

    # integrated gradients is not needed here: stub it (16 passes per case)
    rb._ig_text = lambda model, ids, *args, **kw: np.zeros(ids.shape[1])

    dev = rb.pick_device()
    rng0 = np.random.default_rng(0)            # as in run_benchmark.main()
    texts, make_case, calib, names, src = rb.text_case_provider(
        dev, a.n_calib, rng0, ig_steps=16, score_mode="plausibility",
        mask_mode="infill", guard_lm="pair")
    assert names == EXPLAINERS, names

    # the case sequence of the benchmark (same skip rule)
    cases = []
    for text in texts:
        if len(cases) >= a.rounds:
            break
        try:
            units, conf, energy, sal = make_case(text)
        except Exception:
            continue
        if len(units) <= 2 * a.k:
            continue
        cases.append((units, energy, sal))
    print("[cases] %d (data: %s)" % (len(cases), src))

    out = {"config": vars(a), "data_source": src, "device": dev,
           "salient_set_check": {}, "comparison_input": {}}

    # ---- cross-check: salient-set guard streams (seed-independent) ---------
    if not a.skip_salient:
        t0 = time.time()
        for e in ("raw_attention", "grad_x_input"):
            g, p1, p2 = new_guard(calib)
            tau, at_tau, n_fl = None, None, 0
            for t, (units, energy, sal) in enumerate(cases, 1):
                order = np.argsort(-np.asarray(sal[e]))
                A = [units[j] for j in order[:a.k]]
                fired, _ = step(g, p1, p2, energy(A), a.delta)
                n_fl += fired
                if fired and tau is None:
                    tau = t
                    at_tau = [round(g.a.value, 4), round(g.b.value, 4),
                              round(float(g.value), 4)]
            out["salient_set_check"][e] = {
                "tau_ood": tau, "witnesses_and_average_at_tau_ood": at_tau,
                "witnesses_final": [round(g.a.value, 4), round(g.b.value, 4)],
                "ood_quarantine_frac": round(n_fl / len(cases), 3)}
            print("[salient] %-14s tau_ood=%s at_tau=%s final=%s (%.0fs)" % (
                e, tau, at_tau, out["salient_set_check"][e]["witnesses_final"],
                time.time() - t0))
            json.dump(out, open(a.json, "w"), indent=2)

    # ---- guard on the comparison inputs ------------------------------------
    for s in a.seeds:
        t0 = time.time()
        rng = np.random.default_rng(s)         # as in run_benchmark.run_task()
        G = {e: new_guard(calib) for e in EXPLAINERS}
        st = {e: {"tau": None, "n": 0, "max": 0.0} for e in EXPLAINERS}
        for t, (units, energy, sal) in enumerate(cases, 1):
            rng.random(len(units))             # the random-attribution scores
            for e in EXPLAINERS:
                B = [units[j] for j in rng.choice(len(units), size=a.k,
                                                  replace=False)]
                g, p1, p2 = G[e]
                fired, val = step(g, p1, p2, energy(B), a.delta)
                st[e]["n"] += fired
                st[e]["max"] = max(st[e]["max"], val)
                if fired and st[e]["tau"] is None:
                    st[e]["tau"] = t
            if t % 50 == 0:
                print("  seed %d round %d/%d (%.0fs)" % (s, t, len(cases),
                                                        time.time() - t0))
        out["comparison_input"][str(s)] = {
            e: {"tau_ood_B": st[e]["tau"],
                "ood_quarantine_frac_B": round(st[e]["n"] / len(cases), 3),
                "guard_B_max": round(st[e]["max"], 4),
                "guard_B_final": round(float(G[e][0].value), 4),
                "guard_B_witnesses_final": [round(G[e][0].a.value, 4),
                                            round(G[e][0].b.value, 4)]}
            for e in EXPLAINERS}
        json.dump(out, open(a.json, "w"), indent=2)
        print("[seed %d] max over explainers of max_t Xi_B = %.3f; fired: %s (%.0fs)" % (
            s, max(st[e]["max"] for e in EXPLAINERS),
            [e for e in EXPLAINERS if st[e]["tau"] is not None], time.time() - t0))


if __name__ == "__main__":
    main()
