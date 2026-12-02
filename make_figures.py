# -*- coding: utf-8 -*-
"""Camera-ready figures and synthetic numbers (AAAI-27).

One seeded run produces BOTH the synthetic numbers quoted in the paper and the
figures, so text and plots cannot drift apart. The simulation protocol and the
random streams are those of synthetic.py (2,000 replications; seeds 0/1/2).

Outputs (in --out, default ./figures):
  fig_overview.pdf   method overview (single column)
  fig_synthetic.pdf  synthetic validation, four panels (two columns)
  fig_design.pdf     comparison of stakes (technical appendix, single column)
  synthetic_numbers.txt

All text is set at the size it has in print (7-8 pt) and fonts are embedded as
TrueType (pdf.fonttype 42); AAAI does not accept Type 3 fonts.

Usage:  python make_figures.py [--reps 2000] [--out figures]
"""
from __future__ import annotations
import argparse
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
# the faithbet package lives in the project root (two levels up from
# aaaibuild/camera_ready); also accept a copy next to this script
_p = HERE
for _ in range(4):
    if os.path.isdir(os.path.join(_p, "faithbet")) and _p not in sys.path:
        sys.path.insert(0, _p)
        break
    _p = os.path.dirname(_p)
from faithbet.accumulators import BettingMartingale, ConformalTestMartingale  # noqa: E402

plt.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "font.family": "STIXGeneral", "mathtext.fontset": "stix",
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.linewidth": 0.6, "lines.linewidth": 1.2,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
# colour-blind-safe; every series also differs by line style
C = {"a": "#0072B2", "b": "#D55E00", "c": "#009E73", "k": "#333333"}
LOG10 = np.log(10.0)


# --------------------------------------------------------------------------
# simulation (same streams as synthetic.py)
# --------------------------------------------------------------------------
def faithfulness_study(reps, rounds, mus=(0.5, 0.55, 0.60, 0.70), seed=0):
    rng = np.random.default_rng(seed)
    out = {}
    for mu in mus:
        maxlw = np.empty(reps)                 # running max of log-wealth
        for r in range(reps):
            bm = BettingMartingale(mu0=0.5)
            m = -np.inf
            for _ in range(rounds):
                bm.update(float(rng.random() < mu))
                lw = bm.log_wealth
                if lw > m:
                    m = lw
            maxlw[r] = m
        # first crossing of 1/alpha at alpha = 0.05 needs the path: redo cheaply
        out[mu] = {"maxlw": maxlw}
    # second pass with identical stream for crossing times
    rng = np.random.default_rng(seed)
    for mu in mus:
        tau = np.full(reps, np.inf)
        thr = np.log(1 / 0.05)
        for r in range(reps):
            bm = BettingMartingale(mu0=0.5)
            for t in range(1, rounds + 1):
                bm.update(float(rng.random() < mu))
                if tau[r] == np.inf and bm.log_wealth >= thr:
                    tau[r] = t
        out[mu]["tau"] = tau
    return out


def guard_study(reps, rounds, delta=0.05, seed=1, keep=8):
    rng = np.random.default_rng(seed)
    thr = np.log(1 / delta)
    tau_in = np.full(reps, np.inf)
    tau_ood = np.full(reps, np.inf)
    paths_in, paths_ood = [], []
    for r in range(reps):
        a, b = ConformalTestMartingale(), ConformalTestMartingale()
        pa, pb = [], []
        for t in range(1, rounds + 1):
            a.update(rng.uniform())
            b.update(rng.beta(0.4, 1.0))
            la, lb = a.log_value, b.log_value
            if tau_in[r] == np.inf and la >= thr:
                tau_in[r] = t
            if tau_ood[r] == np.inf and lb >= thr:
                tau_ood[r] = t
            if r < keep:
                pa.append(la)
                pb.append(lb)
        if r < keep:
            paths_in.append(pa)
            paths_ood.append(pb)
    return {"tau_in": tau_in, "tau_ood": tau_ood,
            "paths_in": np.array(paths_in), "paths_ood": np.array(paths_ood)}


def _fixed(lam):
    bm = BettingMartingale(mu0=0.5, n_bets=1)
    bm.lambdas = np.array([lam])
    bm._logw = np.zeros(1)
    return bm


def strategy_study(reps, rounds=400, mu=0.6, alpha=0.05, seed=2):
    rng = np.random.default_rng(seed)
    out = {}
    for label, mk in [("mixture", lambda: BettingMartingale(mu0=0.5)),
                      ("fixed 0.3", lambda: _fixed(0.3)),
                      ("fixed 1.5", lambda: _fixed(1.5))]:
        tau = np.full(reps, np.inf)
        for r in range(reps):
            bm = mk()
            for t in range(rounds):
                bm.update(float(rng.random() < mu))
                if bm.reject(alpha):
                    tau[r] = t + 1
                    break
        out[label] = tau
    return out


def cdf(tau, rounds):
    t = np.arange(1, rounds + 1)
    return t, (tau[None, :] <= t[:, None]).mean(1)


# --------------------------------------------------------------------------
# figures
# --------------------------------------------------------------------------
def fig_overview(path):
    fig = plt.figure(figsize=(3.3, 1.32))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 40)
    ax.axis("off")
    fs = 7.5

    def box(x, y, w, h, text, fc):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.2",
                                    fc=fc, ec="#444444", lw=0.6))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
                linespacing=1.15)

    def arrow(x0, y0, x1, y1):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>", lw=0.7, color="#444444",
                                    shrinkA=0, shrinkB=0, mutation_scale=6))

    top, bot, h = 24.5, 4.5, 11.5
    box(0.8, 14.2, 13.4, 11.5, "input $x_t$\nsaliency $s$", "#EEF1F8")
    box(18.6, top, 22.4, h, "hide top-$k$ $A_t$\nand random $B_t$", "#FBEFE6")
    box(45.2, top, 17.6, h, "signal\n$U_t\\in[0,1]$", "#FBEFE6")
    box(67.0, top, 14.4, h, "wealth\n$W_t$", "#FBEFE6")
    box(18.6, bot, 22.4, h, "score of masked\ninput $\\Pi_{A_t}(x_t)$", "#E8F3EC")
    box(45.2, bot, 17.6, h, "conformal\n$p$-value $\\pi_t$", "#E8F3EC")
    box(67.0, bot, 14.4, h, "guard\n$\\Xi_t$", "#E8F3EC")
    box(85.8, 12.2, 13.2, 15.5, "verdict", "#F1EAF7")
    arrow(14.8, 22.5, 18.0, top + h / 2 - 1)
    arrow(14.8, 17.5, 18.0, bot + h / 2 + 1)
    for y in (top + h / 2, bot + h / 2):
        arrow(41.6, y, 44.6, y)
        arrow(63.4, y, 66.4, y)
    arrow(82.0, top + h / 2, 85.2, 24.5)
    arrow(82.0, bot + h / 2, 85.2, 15.5)
    ax.text(50, 38.6, "faithfulness bet", ha="center", va="center", fontsize=fs,
            style="italic", color="#8A4B14")
    ax.text(50, 1.3, "OOD guard: conformal bet on the same masked inputs", ha="center", va="center",
            fontsize=fs, style="italic", color="#1F6B3A")
    fig.savefig(path)
    plt.close(fig)


def fig_synthetic(F, G, rounds, path):
    fig, axs = plt.subplots(1, 4, figsize=(7.0, 1.36))
    # (a) Type-I calibration
    ax = axs[0]
    alphas = np.logspace(np.log10(0.005), np.log10(0.5), 25)
    emp = [(F[0.5]["maxlw"] >= np.log(1 / a)).mean() for a in alphas]
    ax.loglog(alphas, alphas, ls="--", color=C["k"], lw=0.9)
    ax.loglog(alphas, emp, marker="o", ms=2.2, color=C["b"], lw=1.0)
    ax.text(0.0055, 0.22, r"bound $y=\alpha$", fontsize=7, color=C["k"], ha="left")
    ax.text(0.06, 0.012, "empirical", fontsize=7, color=C["b"], ha="left")
    ax.set_xlabel(r"level $\alpha$")
    ax.set_ylabel("Type-I error")
    ax.set_title("(a) Test: Type-I error", loc="left")
    # (b) power by round
    ax = axs[1]
    for mu, col, ls, xy in [(0.70, C["c"], "-", (120, 0.86)), (0.60, C["b"], "--", (255, 0.56)),
                            (0.55, C["a"], "-.", (300, 0.08))]:
        t, p = cdf(F[mu]["tau"], rounds)
        ax.plot(t, p, color=col, ls=ls)
        ax.text(xy[0], xy[1], rf"$\mu={mu:.2f}$", fontsize=7, color=col)
    ax.set_xlabel("round $t$")
    ax.set_ylabel("Pr(certified by $t$)")
    ax.set_ylim(0, 1.03)
    ax.set_title("(b) Test: power", loc="left")
    # (c) guard paths
    ax = axs[2]
    t = np.arange(1, G["paths_in"].shape[1] + 1)
    for p in G["paths_ood"]:
        ax.plot(t, p / LOG10, color=C["b"], lw=0.6, alpha=0.85)
    for p in G["paths_in"]:
        ax.plot(t, p / LOG10, color=C["a"], lw=0.6, alpha=0.85, ls="--")
    ax.axhline(np.log10(20), color=C["k"], lw=0.7, ls=":")
    ax.set_xlim(0, 100)
    ax.set_ylim(-9, 32)
    ax.text(3, 27.5, "off-manifold", fontsize=7, color=C["b"])
    ax.text(97, -7.6, "in-distribution", fontsize=7, color=C["a"], ha="right")
    ax.text(97, np.log10(20) + 0.9, r"$1/\delta$", ha="right", va="bottom", fontsize=7)
    ax.set_xlabel("round $t$")
    ax.set_ylabel(r"$\log_{10}\Xi_t$")
    ax.set_title("(c) Guard: paths", loc="left")
    # (d) detection vs false alarm
    ax = axs[3]
    t, p_ood = cdf(G["tau_ood"], rounds)
    _, p_in = cdf(G["tau_in"], rounds)
    ax.plot(t, p_ood, color=C["b"])
    ax.plot(t, p_in, color=C["a"], ls="--")
    ax.axhline(0.05, color=C["k"], lw=0.7, ls=":")
    ax.text(rounds * 0.9, 0.72, "detection\n(off-manifold)", fontsize=7, color=C["b"],
            ha="right", va="top", linespacing=1.0)
    ax.text(rounds * 0.9, 0.2, "false alarm\n(in-distribution)", fontsize=7, color=C["a"],
            ha="right", va="bottom", linespacing=1.0)
    ax.text(40, 0.06, r"$\delta$", ha="left", va="bottom", fontsize=7)
    ax.set_xscale("log")
    ax.set_xlim(1, rounds)
    ax.set_ylim(0, 1.03)
    ax.set_xlabel("round $t$")
    ax.set_ylabel("cumulative rate")
    ax.set_title("(d) Guard: detection", loc="left")
    fig.subplots_adjust(wspace=0.62)
    fig.savefig(path)
    plt.close(fig)


def fig_design(S, path, rounds=400):
    fig, axs = plt.subplots(1, 2, figsize=(3.3, 1.55))
    ax = axs[0]
    lam = np.linspace(0.02, 1.9, 200)
    for mu, col, ls, xy in [(0.70, C["c"], "-", (1.02, 0.083)), (0.60, C["b"], "--", (0.62, 0.026)),
                            (0.55, C["a"], "-.", (0.03, -0.052))]:
        g = mu * np.log(1 + lam / 2) + (1 - mu) * np.log(1 - lam / 2)
        ax.plot(lam, g, color=col, ls=ls)
        ax.text(xy[0], xy[1], rf"$\mu={mu:.2f}$", fontsize=7, color=col)
    ax.axhline(0, color=C["k"], lw=0.5)
    ax.set_ylim(-0.08, 0.1)
    ax.set_xlim(0, 2)
    ax.set_xlabel(r"fixed stake $\lambda$")
    ax.set_ylabel("log-growth per round")
    ax.set_title("(a) Growth vs. stake", loc="left")
    ax = axs[1]
    for key, col, ls, lab, xy in [("fixed 0.3", C["a"], "-.", r"fixed $\lambda=0.3$", (20, 0.93)),
                                  ("mixture", C["b"], "-", "mixture", (255, 0.55)),
                                  ("fixed 1.5", C["c"], "--", r"fixed $\lambda=1.5$", (150, 0.23))]:
        t, p = cdf(S[key], rounds)
        ax.plot(t, p, color=col, ls=ls)
        ax.text(xy[0], xy[1], lab, fontsize=7, color=col)
    ax.set_ylim(0, 1.03)
    ax.set_xlabel("round $t$")
    ax.set_ylabel("Pr(certified by $t$)")
    ax.set_title(r"(b) Power, $\mu=0.6$", loc="left")
    fig.subplots_adjust(wspace=0.55)
    fig.savefig(path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=2000)
    ap.add_argument("--rounds", type=int, default=500)
    ap.add_argument("--out", default=os.path.join(HERE, "figures"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    cache = os.path.join(a.out, f"synthetic_cache_{a.reps}_{a.rounds}.npz")
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        F, G, S = z["F"].item(), z["G"].item(), z["S"].item()
    else:
        F = faithfulness_study(a.reps, a.rounds)
        G = guard_study(a.reps, a.rounds)
        S = strategy_study(a.reps)
        np.savez(cache, F=np.array(F, dtype=object), G=np.array(G, dtype=object),
                 S=np.array(S, dtype=object))

    lines = [f"replications: {a.reps}; rounds: {a.rounds} (strategy study: 400)"]
    for al in (0.05, 0.10):
        lines.append(f"Type-I exceedance at alpha={al}: "
                     f"{(F[0.5]['maxlw'] >= np.log(1 / al)).mean():.3f}")
    for mu in (0.55, 0.60, 0.70):
        tau = F[mu]["tau"]
        det = tau[np.isfinite(tau)]
        lines.append(f"mu={mu}: power by T={a.rounds}: {np.isfinite(tau).mean():.2f}; "
                     f"median detection round (detected runs): {int(np.median(det))}")
    lines.append(f"guard false alarm (in-distribution, T={a.rounds}): "
                 f"{np.isfinite(G['tau_in']).mean():.3f}")
    lines.append(f"guard detection (off-manifold): {np.isfinite(G['tau_ood']).mean():.2f}; "
                 f"median round {int(np.median(G['tau_ood'][np.isfinite(G['tau_ood'])]))}")
    for k, v in S.items():
        lines.append(f"strategy {k}: power by T=400 at mu=0.6: {np.isfinite(v).mean():.2f}")
    txt = "\n".join(lines)
    print(txt)
    with open(os.path.join(a.out, "synthetic_numbers.txt"), "w") as fh:
        fh.write(txt + "\n")

    fig_overview(os.path.join(a.out, "fig_overview.pdf"))
    fig_synthetic(F, G, a.rounds, os.path.join(a.out, "fig_synthetic.pdf"))
    fig_design(S, os.path.join(a.out, "fig_design.pdf"))


if __name__ == "__main__":
    main()
