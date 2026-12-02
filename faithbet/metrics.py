"""
Classical faithfulness baselines, for head-to-head comparison with the
anytime-valid test (paper: the decision-change comparison in the experiments).

  * aopc            -- Area Over the Perturbation Curve (cumulative deletion).
  * aopc_vs_random  -- AOPC gap between saliency order and a random order.
These are fixed-budget point scores with no calibrated error, which is exactly
the gap the betting test closes.
"""
from __future__ import annotations
import numpy as np


def aopc(confidence_fn, x, order, perturb, max_k=None):
    """AOPC over cumulative deletion in the given feature order.

    AOPC = mean_j [ c(x) - c(x with top-j features in `order` masked) ].
    Higher = the order front-loads causally important features.
    """
    order = list(order)
    K = len(order) if max_k is None else min(max_k, len(order))
    c0 = confidence_fn(x)
    drops, masked = [], []
    for j in range(1, K + 1):
        masked = order[:j]
        drops.append(c0 - confidence_fn(perturb(x, masked)))
    return float(np.mean(drops))


def aopc_vs_random(confidence_fn, x, saliency, perturb, rng, max_k=None):
    """Gap between saliency-ordered AOPC and a random-ordered AOPC.

    A faithful explanation should give a clearly positive gap; the well-known
    failure mode is that this point statistic often cannot separate good
    explanations from random ones without many repetitions and no error bar.
    """
    d = len(saliency)
    sal_order = np.argsort(-np.asarray(saliency))
    rnd_order = rng.permutation(d)
    a_sal = aopc(confidence_fn, x, sal_order, perturb, max_k)
    a_rnd = aopc(confidence_fn, x, rnd_order, perturb, max_k)
    return a_sal - a_rnd, a_sal, a_rnd
