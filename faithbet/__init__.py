"""faithbet: anytime-valid, OOD-aware faithfulness testing for attention models."""
from .accumulators import (BettingMartingale, ConformalTestMartingale,
                           conformal_pvalue, ebh, azuma_halfwidth)
from .perturb import paired_signal, top_k, bottom_k, random_k, squash
from .metrics import aopc, aopc_vs_random

__all__ = [
    "BettingMartingale", "ConformalTestMartingale", "conformal_pvalue", "ebh",
    "azuma_halfwidth",
    "paired_signal", "top_k", "bottom_k", "random_k", "squash",
    "aopc", "aopc_vs_random",
]
__version__ = "0.1.0"
