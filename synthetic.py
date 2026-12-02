# -*- coding: utf-8 -*-
"""Synthetic validation of the paper's two guarantees (pure NumPy).

Drop-in driver for the synthetic study described in the main paper:
  (a) faithfulness martingale: U_t ~ Bernoulli(mu); Type-I exceedance at
      mu = 0.5 and power/median detection at mu in {0.55, 0.60, 0.70};
  (b) OOD guard: conformal p-values Uniform(0,1) in-distribution vs
      Beta(0.4, 1) off-manifold; false-alarm rate and detection time;
  (c) betting-strategy comparison: tuning-free mixture vs fixed stakes.

All runs are seeded; reported numbers are stochastic reproductions of the
protocol (the paper's figures used this protocol with the same accumulators).

Usage:  python synthetic.py [--reps 2000] [--rounds 500] [--seed 0]
"""
from __future__ import annotations
import argparse
import numpy as np

from faithbet.accumulators import BettingMartingale, ConformalTestMartingale


def faithfulness_study(reps, rounds, alphas=(0.05, 0.10), mus=(0.5, 0.55, 0.60, 0.70),
                       seed=0):
    rng = np.random.default_rng(seed)
    print("== (a) faithfulness martingale (mixture of 40 stakes) ==")
    for mu in mus:
        hits = {a: 0 for a in alphas}
        taus = []
        for _ in range(reps):
            bm = BettingMartingale(mu0=0.5)
            fired = {a: False for a in alphas}
            tau = None
            for t in range(1, rounds + 1):
                bm.update(float(rng.random() < mu))
                for a in alphas:
                    if not fired[a] and bm.reject(a):
                        fired[a] = True
                        if a == 0.05 and tau is None:
                            tau = t
            for a in alphas:
                hits[a] += fired[a]
            if tau is not None:
                taus.append(tau)
        if mu == 0.5:
            for a in alphas:
                print(f"   mu=0.5: empirical exceedance {hits[a]/reps:.3f} "
                      f"at alpha={a} (bound {a})")
        else:
            med = int(np.median(taus)) if taus else None
            print(f"   mu={mu}: power {hits[0.05]/reps:.2f} by T={rounds} "
                  f"(alpha=0.05), median detection {med}")


def guard_study(reps, rounds, delta=0.05, seed=1):
    rng = np.random.default_rng(seed)
    print("== (b) conformal OOD guard (30 betting functions) ==")
    fa, det, taus = 0, 0, []
    for _ in range(reps):
        ctm_in, ctm_ood = ConformalTestMartingale(), ConformalTestMartingale()
        fired_in = fired_ood = False
        tau = None
        for t in range(1, rounds + 1):
            ctm_in.update(rng.uniform())
            ctm_ood.update(rng.beta(0.4, 1.0))
            fired_in = fired_in or ctm_in.flag(delta)
            if not fired_ood and ctm_ood.flag(delta):
                fired_ood, tau = True, t
        fa += fired_in
        det += fired_ood
        if tau is not None:
            taus.append(tau)
    print(f"   in-distribution false-alarm {fa/reps:.3f} (bound {delta}); "
          f"off-manifold detection {det/reps:.2f}, median round "
          f"{int(np.median(taus)) if taus else None}")


def strategy_study(reps, rounds, mu=0.6, alpha=0.05, seed=2):
    rng = np.random.default_rng(seed)
    print("== (c) betting strategy: mixture vs fixed stakes ==")
    for label, mk in [("mixture(40)", lambda: BettingMartingale(mu0=0.5)),
                      ("fixed 0.3", lambda: _fixed(0.3)),
                      ("fixed 1.5", lambda: _fixed(1.5))]:
        wins = 0
        for _ in range(reps):
            bm = mk()
            fired = False
            for t in range(rounds):
                bm.update(float(rng.random() < mu))
                if bm.reject(alpha):
                    fired = True
                    break
            wins += fired
        print(f"   {label:12s} power {wins/reps:.2f} by T={rounds} (mu={mu})")


def _fixed(lam):
    bm = BettingMartingale(mu0=0.5, n_bets=1)
    bm.lambdas = np.array([lam])
    bm._logw = np.zeros(1)
    return bm


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=2000)
    ap.add_argument("--rounds", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    faithfulness_study(a.reps, a.rounds, seed=a.seed)
    guard_study(a.reps, a.rounds, seed=a.seed + 1)
    strategy_study(a.reps, 400, seed=a.seed + 2)
