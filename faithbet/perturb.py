"""
Paired perturbation and the bounded faithfulness signal U_t (paper: the
anytime-valid test section, Eq. 2).

A round draws a case, masks the top-k salient features (subset A) and a
comparison subset B (random or bottom-k), and reports a squashed difference of
confidence drops in [0, 1].  U_t > 1/2 <=> masking the salient set hurts more.
"""
from __future__ import annotations
import numpy as np


def top_k(saliency: np.ndarray, k: int) -> np.ndarray:
    return np.argsort(-np.asarray(saliency))[:k]


def bottom_k(saliency: np.ndarray, k: int) -> np.ndarray:
    return np.argsort(np.asarray(saliency))[:k]


def random_k(d: int, k: int, rng) -> np.ndarray:
    return rng.choice(d, size=k, replace=False)


def squash(z: float, scale: float = 1.0) -> float:
    """Continuous map R -> (0,1) that keeps salience magnitude (the paper's
    psi; scale = h)."""
    return float(0.5 * (1.0 + np.tanh(z / scale)))


def paired_signal(confidence_fn, x, saliency, k, perturb, rng,
                  comparison: str = "random", scale: float = 1.0,
                  hard: bool = False) -> float:
    """Compute one U_t.

    Args:
        confidence_fn: callable(input) -> model confidence c in [0,1].
        x:             one input (any type the confidence_fn / perturb accept).
        saliency:      (d,) saliency over the d maskable units of x.
        k:             subset size.
        perturb:       callable(x, idx_array) -> perturbed input.
        comparison:    'random' (random-attribution baseline) or 'bottom'.
        hard:          if True returns 1{dA>dB}; else squashed magnitude.
    """
    d = len(saliency)
    A = top_k(saliency, k)
    B = bottom_k(saliency, k) if comparison == "bottom" else random_k(d, k, rng)
    c0 = confidence_fn(x)
    dA = c0 - confidence_fn(perturb(x, A))
    dB = c0 - confidence_fn(perturb(x, B))
    if hard:
        return float(dA > dB)
    return squash(dA - dB, scale=scale)
