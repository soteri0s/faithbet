"""
Saliency explainers for transformers (requires torch).

Each explainer returns a 1-D saliency vector over the maskable units
(tokens for text, patches for vision). Imports are guarded so the rest of the
package (accumulators, dummy backend) works without torch installed.
"""
from __future__ import annotations
import numpy as np

try:
    import torch
    import torch.nn.functional as F
    _HAS_TORCH = True
except Exception:  # pragma: no cover
    _HAS_TORCH = False


def _require_torch():
    if not _HAS_TORCH:
        raise ImportError("This explainer needs PyTorch: pip install torch transformers")


def raw_attention(attentions, query: str = "cls") -> np.ndarray:
    """Mean over heads of the last-layer attention from the query position.

    attentions: tuple of (n_layers) tensors, each (batch, heads, T, T).
    """
    _require_torch()
    A = attentions[-1][0].mean(0)          # (T, T) head-averaged
    if query == "cls":
        sal = A[0]                          # attention FROM cls TO each token
    else:
        sal = A.mean(0)                     # mean attention received
    return sal.detach().cpu().numpy()


def attention_rollout(attentions) -> np.ndarray:
    """Attention rollout (Abnar & Zuidema, 2020): cumulative product of
    (A + I), row-normalized, across layers; saliency = row 0 (cls)."""
    _require_torch()
    result = None
    for layer in attentions:
        A = layer[0].mean(0)               # (T, T)
        A = A + torch.eye(A.size(-1), device=A.device)
        A = A / A.sum(dim=-1, keepdim=True)
        result = A if result is None else A @ result
    return result[0].detach().cpu().numpy()


def integrated_gradients(forward_logits, input_embeds, baseline_embeds,
                         target: int, steps: int = 32) -> np.ndarray:
    """Integrated Gradients over input embeddings; saliency = per-token L2 of
    the attribution. forward_logits: callable(embeds)->(batch,classes)."""
    _require_torch()
    total = torch.zeros_like(input_embeds)
    for a in torch.linspace(0, 1, steps):
        pt = (baseline_embeds + a * (input_embeds - baseline_embeds)).clone()
        pt.requires_grad_(True)
        logit = forward_logits(pt)[0, target]
        grad = torch.autograd.grad(logit, pt)[0]
        total = total + grad
    ig = (input_embeds - baseline_embeds) * total / steps
    return ig[0].norm(dim=-1).detach().cpu().numpy()
