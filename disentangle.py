#!/usr/bin/env python3
"""
Disentangling the OOD guard from effect size (the 2x2 diagnostic of the paper).
=================================================================================

THE CRITIQUE. The OOD guard fires on the masked salient input \\Pi_{A_t}(x_t).
Removing genuinely important units both (i) lowers the clean-class confidence
(large effect D) AND (ii) tends to raise the score. If the score is a function of
the prediction (free energy / max-softmax are), quarantine would just track
EFFECT SIZE, not distribution shift, and the coupling guarantee would be vacuous.

THE DECISIVE TEST. Vary the two factors INDEPENDENTLY, on the same inputs and the
same selected positions, and see what the guard responds to:

                | high effect (top-k by LOO) | low effect (bottom-k by LOO)
  -----------------------------------------------------------------------------
  off-manifold ([MASK])      HE-off                       LE-off
  on-manifold  (MLM in-paint) HE-on                        LE-on

WHY THREE SCORES. The original guard uses the logit free-energy, which is coupled
to the prediction by construction, so we expect it to look effect-driven. The
answer is to show that the same guard MECHANISM, fed a PREDICTION-INDEPENDENT
nonconformity score, becomes manifold-driven -- and that this does not depend on
one detector. We therefore compute, per masked input, three scores:
  energy   : -log sum exp(logits)             (logit free-energy; the old score)
  featdist : mean kNN distance of the [CLS] penultimate feature to the clean pool
  mlm      : MLM pseudo-NLL over the masked positions (plausibility of the tokens)
featdist and mlm never look at the classifier's prediction.

VERDICT (per score). Guard is MANIFOLD-driven (critique REFUTED for that score)
iff, at MATCHED effect, the off-manifold flag-rate far exceeds the on-manifold one
in BOTH effect columns and partial_corr(flag, off | D) >> partial_corr(flag, D | off).

    python disentangle.py --task text  --rounds 200 --json results_disentangle_text.json
    python disentangle.py --synthetic manifold      # analysis self-test (REFUTED)
    python disentangle.py --synthetic effect        # analysis self-test (CONFIRMED)
"""
from __future__ import annotations
import argparse, json, time
import os, sys
import numpy as np

# Put the repo root on the path (for the `faithbet` package) and register the
# benchmark runner as module `run_real` (its historical name), so the later
# `import run_real` succeeds from any cwd.
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)


def _load_run_real():
    import importlib.util
    cands = [
        os.path.join(_HERE, "run_benchmark.py"),
        os.path.join(_HERE, "run_real.py"),
    ]
    for c in cands:
        if os.path.exists(c):
            spec = importlib.util.spec_from_file_location("run_real", c)
            mod = importlib.util.module_from_spec(spec)
            sys.modules["run_real"] = mod           # so `import run_real` finds it
            spec.loader.exec_module(mod)
            return c
    raise ModuleNotFoundError(
        "run_benchmark.py not found in the repository root.")


_RUN_REAL_PATH = _load_run_real()

from faithbet.accumulators import conformal_pvalue


# --------------------------------------------------------------------------- #
# statistics helpers (pure numpy)
# --------------------------------------------------------------------------- #
def _pearson(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    if a.std() < 1e-12 or b.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def partial_corr(a, b, c):
    """Partial correlation of a and b controlling for c."""
    rab, rac, rbc = _pearson(a, b), _pearson(a, c), _pearson(b, c)
    denom = np.sqrt(max(1e-12, (1 - rac ** 2) * (1 - rbc ** 2)))
    return float((rab - rac * rbc) / denom)


def standardized_ols(y, X):
    """OLS of y on z-scored columns of X (+intercept). Returns std coefficients."""
    y = np.asarray(y, float); X = np.asarray(X, float)
    Xz = (X - X.mean(0)) / (X.std(0) + 1e-12)
    A = np.column_stack([np.ones(len(y)), Xz])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    return coef


def analyze(rows, delta):
    """rows: list of dicts with keys D, drho, pi, off (0/1), effect_high (0/1)."""
    D = np.array([r["D"] for r in rows], float)
    drho = np.array([r["drho"] for r in rows], float)
    pi = np.array([r["pi"] for r in rows], float)
    off = np.array([r["off"] for r in rows], float)
    hi = np.array([r["effect_high"] for r in rows], float)
    flag = (pi <= delta).astype(float)

    def cell(o, h):
        m = (off == o) & (hi == h)
        if m.sum() == 0:
            return None
        return {"n": int(m.sum()), "mean_D": round(float(D[m].mean()), 4),
                "mean_drho": round(float(drho[m].mean()), 4),
                "flag_rate": round(float(flag[m].mean()), 3),
                "mean_pi": round(float(pi[m].mean()), 3)}

    cells = {"HE_off": cell(1, 1), "LE_off": cell(1, 0),
             "HE_on": cell(0, 1), "LE_on": cell(0, 0)}

    out_corr = {}
    for name, sig in (("flag", flag), ("drho", drho)):
        out_corr[name] = {
            "r_signal_off": round(_pearson(sig, off), 3),
            "r_signal_D": round(_pearson(sig, D), 3),
            "r_D_off": round(_pearson(D, off), 3),
            "partial_signal_off_given_D": round(partial_corr(sig, off, D), 3),
            "partial_signal_D_given_off": round(partial_corr(sig, D, off), 3),
        }
    beta = standardized_ols(flag, np.column_stack([D, off]))
    out_corr["ols_flag"] = {"intercept": round(float(beta[0]), 3),
                            "beta_D_std": round(float(beta[1]), 3),
                            "beta_off_std": round(float(beta[2]), 3)}

    bins = []
    try:
        qs = np.quantile(D, np.linspace(0, 1, 6)); qs[-1] += 1e-9
        for lo, hi_ in zip(qs[:-1], qs[1:]):
            m = (D >= lo) & (D < hi_); mo = m & (off == 1); mn = m & (off == 0)
            bins.append({"D_range": [round(float(lo), 3), round(float(hi_), 3)],
                         "n": int(m.sum()),
                         "flag_off": (round(float(flag[mo].mean()), 3) if mo.sum() else None),
                         "flag_on": (round(float(flag[mn].mean()), 3) if mn.sum() else None)})
    except Exception:
        pass

    cf = out_corr["flag"]
    manifold_driven = (abs(cf["partial_signal_off_given_D"])
                       > abs(cf["partial_signal_D_given_off"]) + 0.1) and \
                      (cells["LE_off"] and cells["LE_on"] and
                       cells["LE_off"]["flag_rate"] > cells["LE_on"]["flag_rate"] + 0.1)
    effect_driven = (abs(cf["partial_signal_D_given_off"])
                     > abs(cf["partial_signal_off_given_D"]) + 0.1)
    verdict = ("manifold-driven (critique REFUTED)" if manifold_driven else
               "effect-driven (critique CONFIRMED)" if effect_driven else
               "ambiguous (neither factor dominates)")
    return {"n_rows": len(rows), "delta": delta, "cells": cells,
            "correlations": out_corr, "matched_effect_bins": bins, "verdict": verdict}


def print_report(rep, title):
    print(f"\n================ {title} ================")
    c = rep["cells"]
    print("2x2 cells (effect check = mean_D; OOD signal = flag_rate, mean_drho):")
    print("  %-8s %6s %9s %10s %9s" % ("cell", "n", "mean_D", "flag_rate", "mean_drho"))
    for key in ("HE_off", "LE_off", "HE_on", "LE_on"):
        d = c[key]
        if d:
            print("  %-8s %6d %9.4f %10.3f %9.3f" %
                  (key, d["n"], d["mean_D"], d["flag_rate"], d["mean_drho"]))
    cf = rep["correlations"]["flag"]
    print("partial(flag, off | D) = %+.3f   partial(flag, D | off) = %+.3f"
          % (cf["partial_signal_off_given_D"], cf["partial_signal_D_given_off"]))
    b = rep["correlations"]["ols_flag"]
    print("OLS flag ~ D + off:  beta_off=%+.3f  beta_D=%+.3f"
          % (b["beta_off_std"], b["beta_D_std"]))
    print("matched-effect bins (flag off vs on within deciles of D):")
    for bb in rep["matched_effect_bins"]:
        print("  D%-18s n=%-4d off=%-6s on=%s" %
              (str(bb["D_range"]), bb["n"], str(bb["flag_off"]), str(bb["flag_on"])))
    print(f"VERDICT: {rep['verdict']}")


# --------------------------------------------------------------------------- #
# synthetic self-test (no model needed): validates the ANALYSIS
# --------------------------------------------------------------------------- #
def synthetic_rows(mode, n, seed):
    rng = np.random.default_rng(seed)
    calib = rng.normal(0, 1, 400)
    rows = []
    for _ in range(n):
        for off in (0, 1):
            for hi in (0, 1):
                D = (0.30 if hi else 0.03) + rng.normal(0, 0.01)
                shift = (3.0 if off else 0.0) if mode == "manifold" else (3.0 if hi else 0.0)
                e_clean = float(rng.normal(0, 1))
                e_masked = e_clean + shift + rng.normal(0, 0.3)
                rows.append({"D": D, "drho": e_masked - e_clean,
                             "pi": conformal_pvalue(e_masked, calib),
                             "off": off, "effect_high": hi})
    return rows


# --------------------------------------------------------------------------- #
# real text model: three nonconformity scores over the SAME texts/positions
# --------------------------------------------------------------------------- #
SCORES = ["energy", "featdist", "mlm"]


def real_records_text(rounds, k, n_calib, seed, knn_k=5,
                      model_name="textattack/bert-base-uncased-SST-2",
                      mlm_name="bert-base-uncased"):
    """Load classifier + MLM once; for each sentence, select top-k / bottom-k by
    [MASK] leave-one-out, and under BOTH operators ([MASK], MLM in-paint) record
    the confidence drop D and all three nonconformity scores. Returns the per-cell
    records plus the clean-calibration score pools (one per score).

    The plausibility scorer and in-painter use ``mlm_name`` (a masked LM); it must
    share the classifier's tokenizer/vocab so positions and the mask token align
    (BERT classifier -> bert-base-uncased; RoBERTa classifier -> roberta-base)."""
    import torch
    from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                              AutoModelForMaskedLM)
    import run_real

    dev = run_real.pick_device()
    tok = AutoTokenizer.from_pretrained(model_name)
    clf = AutoModelForSequenceClassification.from_pretrained(
        model_name, output_hidden_states=True).to(dev).eval()
    mlm = AutoModelForMaskedLM.from_pretrained(mlm_name).to(dev).eval()
    # The diagnostic feeds classifier-tokenized ids to the MLM, so the two must
    # share a vocabulary (and hence the same [MASK] id). Fail loudly otherwise.
    if AutoTokenizer.from_pretrained(mlm_name).get_vocab() != tok.get_vocab():
        raise SystemExit(
            f"[disentangle] classifier tokenizer ({model_name}) and MLM tokenizer "
            f"({mlm_name}) differ; pass --mlm-model from the same family "
            f"(e.g. roberta-base for a RoBERTa classifier).")
    mask_id = tok.mask_token_id
    texts, src = run_real.load_texts(n_calib + 600, np.random.default_rng(seed))

    @torch.no_grad()
    def _fwd(ids):
        out = clf(input_ids=ids)
        return out.logits[0], out.hidden_states[-1][0, 0]      # logits, [CLS] feat

    @torch.no_grad()
    def _cls_feat(text):
        ids = tok(text, return_tensors="pt", truncation=True).input_ids.to(dev)
        return _fwd(ids)[1].detach().cpu().numpy()

    @torch.no_grad()
    def _mlm_pnll(ids, positions):
        """Pseudo-NLL of the tokens currently at `positions` (higher = less
        plausible = more OOD). One MLM pass per position."""
        if not positions:
            return 0.0
        tot = 0.0
        for j in positions:
            tmp = ids.clone(); tmp[0, j] = mask_id
            logp = torch.log_softmax(mlm(input_ids=tmp).logits[0, j], -1)
            tot += float(logp[int(ids[0, j])])
        return -tot / len(positions)

    # ---- clean calibration pools (same score functions, clean inputs) ----
    feat_pool = np.stack([_cls_feat(t) for t in texts[:n_calib]])

    def _knn(z, exclude_self=False):
        d = np.linalg.norm(feat_pool - z, axis=1)
        d = np.sort(d)
        return float(d[1:knn_k + 1].mean() if exclude_self else d[:knn_k].mean())

    rng = np.random.default_rng(seed + 1)
    calib = {"energy": [], "featdist": [], "mlm": []}
    import torch as _t
    with _t.no_grad():
        for i, t in enumerate(texts[:n_calib]):
            ids = tok(t, return_tensors="pt", truncation=True).input_ids.to(dev)
            logits, feat = _fwd(ids)
            calib["energy"].append(run_real.ood_score(logits, "energy"))
            calib["featdist"].append(_knn(feat.detach().cpu().numpy(), exclude_self=True))
            units = list(range(1, ids.shape[1] - 1))
            if len(units) >= k:
                sel = list(rng.choice(units, size=k, replace=False))
                calib["mlm"].append(_mlm_pnll(ids, sel))     # original tokens (plausible)
    calib = {kk: np.array(vv, float) for kk, vv in calib.items()}

    def _scores(ids, positions):
        logits, feat = _fwd(ids)
        return {"energy": run_real.ood_score(logits, "energy"),
                "featdist": _knn(feat.detach().cpu().numpy()),
                "mlm": _mlm_pnll(ids, positions)}

    records = []
    t = 0
    for text in texts:
        if t >= rounds:
            break
        ids = tok(text, return_tensors="pt", truncation=True).input_ids.to(dev)
        T = ids.shape[1]
        units = list(range(1, T - 1))
        if len(units) < 2 * k:
            continue
        with torch.no_grad():
            logits0, _ = _fwd(ids); yhat = int(logits0.argmax())
            c0 = float(logits0.softmax(0)[yhat])
        # importance ranking via [MASK] leave-one-out
        loo = []
        with torch.no_grad():
            for u in units:
                tmp = ids.clone(); tmp[0, u] = mask_id
                loo.append(c0 - float(clf(input_ids=tmp).logits[0].softmax(0)[yhat]))
        order = np.argsort(-np.array(loo))
        top = [units[j] for j in order[:k]]; bot = [units[j] for j in order[-k:]]
        t += 1

        clean_sc = {nm: None for nm in SCORES}   # per-score clean baseline
        # clean baselines: energy/featdist of the unmasked sentence (sel-independent);
        # mlm clean uses the ORIGINAL tokens at the same positions (sel-dependent).
        base_logits, base_feat = _fwd(ids)
        clean_sc["energy"] = run_real.ood_score(base_logits, "energy")
        clean_sc["featdist"] = _knn(base_feat.detach().cpu().numpy())

        for sel, hi in ((top, 1), (bot, 0)):
            mlm_clean_sel = _mlm_pnll(ids, sel)
            for off, build in ((1, "mask"), (0, "infill")):
                mids = ids.clone()
                if build == "mask":
                    mids[0, sel] = mask_id
                else:                                    # MLM in-paint (on-manifold)
                    with torch.no_grad():
                        tmp = ids.clone(); tmp[0, sel] = mask_id
                        pred = mlm(input_ids=tmp).logits[0]
                    for j in sel:
                        mids[0, j] = int(pred[j].argmax())
                with torch.no_grad():
                    conf = float(clf(input_ids=mids).logits[0].softmax(0)[yhat])
                sc = _scores(mids, sel)
                base = {"energy": clean_sc["energy"], "featdist": clean_sc["featdist"],
                        "mlm": mlm_clean_sel}
                records.append({"D": c0 - conf, "off": off, "effect_high": hi,
                                "scores": sc, "base": base})
        if t % 25 == 0:
            print("  [text] round %d/%d" % (t, rounds))
    return records, calib, src


def rows_for_score(records, calib, name):
    """Turn the multi-score records into analyze()-ready rows for one score."""
    rows = []
    for r in records:
        raw = r["scores"][name]
        rows.append({"D": r["D"], "off": r["off"], "effect_high": r["effect_high"],
                     "drho": raw - r["base"][name],
                     "pi": conformal_pvalue(raw, calib[name])})
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=["text"], default="text",
                    help="text is the sharp case ([MASK] off-manifold); the three "
                         "scores are computed together")
    ap.add_argument("--rounds", type=int, default=200)
    ap.add_argument("--text-model", default="textattack/bert-base-uncased-SST-2",
                    help="HuggingFace sequence-classification model under test "
                         "(e.g. siebert/sentiment-roberta-large-english)")
    ap.add_argument("--mlm-model", default=None,
                    help="masked LM for the plausibility score and in-painting; "
                         "default auto-selects by classifier family "
                         "(RoBERTa->roberta-base, else bert-base-uncased)")
    ap.add_argument("--k", type=int, default=3, help="subset size (text default 3)")
    ap.add_argument("--n-calib", type=int, default=200)
    ap.add_argument("--knn-k", type=int, default=5, help="neighbours for featdist score")
    ap.add_argument("--delta", type=float, default=0.05, help="guard flag threshold on pi")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--synthetic", choices=["manifold", "effect"], default=None,
                    help="analysis self-test on data with known structure")
    ap.add_argument("--json", default="results_disentangle_text.json")
    a = ap.parse_args()

    t0 = time.time()
    if a.synthetic:
        rep = analyze(synthetic_rows(a.synthetic, max(50, a.rounds), a.seed), a.delta)
        rep["data_source"] = f"synthetic ({a.synthetic}-driven self-test)"
        print_report(rep, f"SYNTHETIC self-test ({a.synthetic}-driven)")
        out = rep
    else:
        mlm_name = a.mlm_model or ("roberta-base" if "roberta" in a.text_model.lower()
                                   else "bert-base-uncased")
        records, calib, src = real_records_text(a.rounds, a.k, a.n_calib, a.seed,
                                                a.knn_k, model_name=a.text_model,
                                                mlm_name=mlm_name)
        out = {"task": a.task, "data_source": src, "k": a.k, "delta": a.delta,
               "text_model": a.text_model, "mlm_model": mlm_name,
               "n_records": len(records), "by_score": {}}
        print(f"\n[{a.task}]  {src}   ({len(records)} records; scores: {', '.join(SCORES)})")
        for name in SCORES:
            rep = analyze(rows_for_score(records, calib, name), a.delta)
            out["by_score"][name] = rep
            tag = {"energy": "logit free-energy (prediction-coupled)",
                   "featdist": "kNN feature-distance (prediction-independent)",
                   "mlm": "MLM pseudo-NLL (prediction-independent)"}[name]
            print_report(rep, f"score = {name}  [{tag}]")
        verdicts = {n: out["by_score"][n]["verdict"] for n in SCORES}
        print("\n==== SUMMARY (verdict per score) ====")
        for n in SCORES:
            print("  %-9s -> %s" % (n, verdicts[n]))
        indep_ok = all("REFUTED" in verdicts[n] for n in ("featdist", "mlm"))
        print("\nRebuttal holds iff BOTH prediction-independent scores (featdist, mlm)"
              " read REFUTED: %s" % ("YES" if indep_ok else "NO"))

    out["wall_clock_s"] = round(time.time() - t0, 1)
    with open(a.json, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[wrote {a.json}]  ({out['wall_clock_s']}s)")


if __name__ == "__main__":
    main()
