"""
End-to-end faithfulness harness.

    python -m faithbet.run --backend dummy   # numpy only, no torch needed
    python -m faithbet.run --backend bert    # needs torch+transformers+datasets

The 'dummy' backend exercises every estimator on a known linear model so you can
validate the pipeline; 'bert'/'vit' wire the same loop to real transformers.
"""
from __future__ import annotations
import argparse
import time
import numpy as np

from .accumulators import (BettingMartingale, ConformalTestMartingale,
                           conformal_pvalue, ebh, azuma_halfwidth)
from .perturb import paired_signal
from .metrics import aopc_vs_random


# ---------------------------------------------------------------------------
# DUMMY BACKEND: fixed linear model, known ground truth.
# ---------------------------------------------------------------------------
def run_dummy(d=20, rounds=400, k=4, alpha=0.05, delta=0.05, seed=0,
              json_out=None):
    t_start = time.time()
    rng = np.random.default_rng(seed)
    w = rng.normal(size=d)                       # fixed "model" weights

    def conf(vec):                               # confidence of predicted class
        logit = float(w @ vec)
        p = 1.0 / (1.0 + np.exp(-logit))
        return max(p, 1.0 - p)

    def perturb(vec, idx):
        v = vec.copy(); v[list(idx)] = 0.0; return v

    explainers = ["faithful", "noisy", "random"]
    bm = {name: BettingMartingale(mu0=0.5) for name in explainers}
    hit = {name: None for name in explainers}     # rounds-to-significance
    aopc_gap = {name: [] for name in explainers}   # fixed-budget baseline

    calib = list(np.linalg.norm(rng.normal(size=(500, d)), axis=1))  # online pool C_0
    ctm_in = ConformalTestMartingale()           # in-distribution masking
    ctm_ood = ConformalTestMartingale()          # aggressive off-manifold masking
    quarantined = 0

    for t in range(1, rounds + 1):
        x = rng.normal(size=d)
        ideal = np.abs(w * x)
        sal = {
            "faithful": ideal,
            "noisy": ideal + rng.normal(scale=0.5 * ideal.std() + 1e-9, size=d),
            "random": rng.random(d),
        }
        for name in explainers:
            u = paired_signal(conf, x, sal[name], k, perturb, rng,
                              comparison="random")
            bm[name].update(u)
            if hit[name] is None and bm[name].reject(alpha):
                hit[name] = t
            g, _, _ = aopc_vs_random(conf, x, sal[name], perturb, rng, max_k=k)
            aopc_gap[name].append(g)

        A = np.argsort(-ideal)[:k]
        masked_in = perturb(x, A)
        masked_ood = x.copy(); masked_ood[A] = 6.0
        s_in = float(np.linalg.norm(masked_in))
        ctm_in.update(conformal_pvalue(s_in, np.asarray(calib)))    # online C_{t-1}
        ctm_ood.update(conformal_pvalue(np.linalg.norm(masked_ood), np.asarray(calib)))
        calib.append(s_in)                                          # augment pool (Thm 2)
        if ctm_ood.flag(delta):
            quarantined += 1

    # ---- report ----
    print(f"\n=== faithbet dummy backend (d={d}, rounds={rounds}, k={k}) ===")
    print(f"{'explainer':<10}{'wealth':>12}{'p-value':>10}{'reject':>8}"
          f"{'rounds':>8}{'AOPC gap':>10}")
    evals = []
    for name in explainers:
        m = bm[name]; evals.append(m.wealth)
        ag = float(np.mean(aopc_gap[name]))
        print(f"{name:<10}{m.wealth:>12.2e}{m.pvalue():>10.4f}"
              f"{str(m.reject(alpha)):>8}{str(hit[name]):>8}{ag:>10.3f}")
    rej = ebh(evals, alpha)
    rejected = [explainers[i] for i in range(len(rej)) if rej[i]]
    print(f"e-BH (FDR<= {alpha}) rejects: {rejected}")
    print(f"Sample-efficiency: betting reaches significance for 'faithful' at "
          f"round {hit['faithful']} (vs fixed-budget AOPC: no calibrated stop).")
    print(f"OOD guard (delta={delta}): in-dist flag={ctm_in.flag(delta)} | "
          f"off-manifold flag={ctm_ood.flag(delta)} | "
          f"quarantined rounds={quarantined}/{rounds}")
    print(f"Azuma half-width (K={rounds}, c=1): {azuma_halfwidth(rounds,1.0):.3f}")
    elapsed = time.time() - t_start
    print(f"Wall-clock: {elapsed:.2f}s (CPU)")

    results = dict(
        wall_clock_s=round(elapsed, 3),
        config=dict(d=d, rounds=rounds, k=k, alpha=alpha, delta=delta, seed=seed),
        evalues=dict(zip(explainers, [float(e) for e in evals])),
        rounds_to_significance=hit,
        aopc_gap={n: float(np.mean(v)) for n, v in aopc_gap.items()},
        ebh_rejected=rejected,
        ood=dict(in_dist_flag=bool(ctm_in.flag(delta)),
                 off_manifold_flag=bool(ctm_ood.flag(delta)),
                 quarantined=quarantined),
    )
    if json_out:
        import json
        with open(json_out, "w") as f:
            json.dump(results, f, indent=2)
        print(f"[wrote {json_out}]")
    return results


# ---------------------------------------------------------------------------
# BERT BACKEND (template; requires torch + transformers + datasets).
# ---------------------------------------------------------------------------
def run_bert(rounds=200, k=3, alpha=0.05, delta=0.05, seed=0,
             model_name="textattack/bert-base-uncased-SST-2"):
    """Wires the same accumulators to a real BERT/SST-2 model.

    Key adapter: each round we fix one tokenized sentence and define the
    confidence over *index sets* (the maskable units are token positions). The
    paired signal then masks the top-k vs a random-k subset and feeds U_t to the
    betting martingale; an attention-based nonconformity feeds the OOD guard.
    """
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    from datasets import load_dataset
    from .models import bert_confidence_fn
    from . import explainers as EX

    t_start = time.time()
    rng = np.random.default_rng(seed)
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name).eval()
    ds = load_dataset("glue", "sst2")["validation"]

    # NOTE: "integrated_gradients" is intentionally absent: this template does
    # not implement IG (see _ig_text in run_benchmark.py). Adding it to `names` raises
    # NotImplementedError below.
    names = ["raw_attention", "rollout"]
    bm = {n: BettingMartingale(mu0=0.5) for n in names}
    ctm = ConformalTestMartingale()

    # calibration pool: nonconformity = -(clean max-softmax) over in-dist data
    calib = []
    for i in range(200):
        enc = tok(ds[i]["sentence"], return_tensors="pt", truncation=True)
        with torch.no_grad():
            calib.append(-model(**enc).logits.softmax(-1).max().item())
    calib = np.array(calib)

    for _ in range(rounds):
        ids = tok(ds[int(rng.integers(len(ds)))]["sentence"],
                  truncation=True)["input_ids"]
        d = len(ids)
        if d <= 2 * k:                            # need room for two disjoint sets
            continue
        # confidence as a function of the masked index set (units = positions)
        c_of_idx, target = bert_confidence_fn(tok, model, ids)
        conf = lambda x_idxset: c_of_idx(x_idxset)        # x IS the index set
        perturb = lambda x_idxset, idx: set(x_idxset) | set(idx)  # union of masks

        with torch.no_grad():
            attn = model(torch.tensor([ids]), output_attentions=True).attentions
        sal = {
            "raw_attention": EX.raw_attention(attn),
            "rollout": EX.attention_rollout(attn),
        }
        if "integrated_gradients" in names:
            # This template does not implement IG; the real implementation is
            # `_ig_text` in run_benchmark.py.
            # A random placeholder here would silently test noise, so we fail
            # loudly instead.
            raise NotImplementedError(
                "integrated_gradients is not wired in this template; use "
                "run_benchmark.py (_ig_text) "
                "or drop it from `names`.")
        for n in names:
            u = paired_signal(conf, set(), sal[n][:d], k, perturb, rng,
                              comparison="random")
            bm[n].update(u)

        A = np.argsort(-sal["raw_attention"][:d])[:k]
        ctm.update(conformal_pvalue(-c_of_idx(A), calib))

    evals = [bm[n].wealth for n in names]
    print("e-values:", {n: f"{e:.2e}" for n, e in zip(names, evals)})
    print("e-BH:", [names[i] for i, r in enumerate(ebh(evals, alpha)) if r])
    print("OOD martingale:", f"{ctm.value:.2e}", "flag:", ctm.flag(delta))
    print(f"Wall-clock: {time.time()-t_start:.1f}s "
          f"(device={'mps' if torch.backends.mps.is_available() else 'cpu'})")


# ---------------------------------------------------------------------------
# ViT BACKEND (template; requires torch + transformers + datasets).
# ---------------------------------------------------------------------------
def run_vit(rounds=200, k=8, alpha=0.05, delta=0.05, seed=0,
            model_name="google/vit-base-patch16-224"):
    """Same loop as BERT, with patches as maskable units.

    Units = 16x16 patches (196 for ViT-B/16). Masking = replace patch pixels
    with the dataset mean (or in-paint). Saliency: rollout / attention / IG over
    the patch embeddings. Nonconformity: feature-space distance to the nearest
    in-distribution exemplar in a calibration pool. Wire model + patch ops via
    faithbet.models.load_vit, then drive the accumulators exactly as in
    run_bert: per-explainer BettingMartingale, e-BH, ConformalTestMartingale.
    """
    raise NotImplementedError(
        "ViT runner is a documented template. Load the model with "
        "faithbet.models.load_vit, define conf(masked_patch_set) and a patch "
        "perturb(), compute rollout/attention/IG saliency over 196 patches, and "
        "reuse the BettingMartingale / ConformalTestMartingale loop from "
        "run_bert. See faithbet/README.md.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["dummy", "bert", "vit"], default="dummy")
    ap.add_argument("--rounds", type=int, default=400)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--d", type=int, default=20)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--delta", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", default=None, help="write results JSON to this path")
    a = ap.parse_args()
    if a.backend == "dummy":
        run_dummy(d=a.d, rounds=a.rounds, k=a.k, alpha=a.alpha,
                  delta=a.delta, seed=a.seed, json_out=a.json)
    elif a.backend == "bert":
        run_bert(rounds=a.rounds, k=a.k, alpha=a.alpha, delta=a.delta, seed=a.seed)
    else:
        run_vit(rounds=a.rounds, k=a.k, alpha=a.alpha, delta=a.delta, seed=a.seed)


if __name__ == "__main__":
    main()
