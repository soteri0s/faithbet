"""
Sequential accumulators (pure NumPy, no deep-learning dependency).

Implements the estimators proved in the paper (AAAI version):
  * BettingMartingale         -- Thm 1 (anytime-valid faithfulness test)
  * ConformalTestMartingale   -- Thm 2 (certified OOD detection) / Prop 2
                                 (coupled validity)
  * conformal_pvalue          -- the online conformal p-value (Eq. 5)
  * ebh                       -- e-BH FDR control across explainers
                                 (tooling; not in the paper's main text)
  * azuma_halfwidth           -- distribution-free CI half-width for the
                                 SaCo-style coefficient (tooling; ditto)

All wealth products are kept in log-space for numerical stability.
"""
from __future__ import annotations
import numpy as np


class BettingMartingale:
    """Tuning-free mixture-of-bets test supermartingale.

    Tests H0: E[U_t | F_{t-1}] <= mu0  with bounded signal U_t in [0, 1].
    Wealth W_t = mean_lambda prod_i (1 + lambda (U_i - mu0)),  lambda in (0, 1/mu0].
    Under H0, E[W_t] <= 1, so by Ville  P(sup_t W_t >= 1/alpha) <= alpha.
    """

    def __init__(self, mu0: float = 0.5, n_bets: int = 40):
        self.mu0 = float(mu0)
        # bet range keeps every factor >= 0:  1 + lambda*(U-mu0) >= 0 for U in [0,1]
        lam_max = 1.0 / max(self.mu0, 1.0 - self.mu0)
        self.lambdas = np.linspace(lam_max / n_bets, lam_max, n_bets)
        self._logw = np.zeros(n_bets)  # per-bet log wealth
        self.t = 0

    def update(self, u: float) -> float:
        u = float(u)
        if not (0.0 <= u <= 1.0):
            raise ValueError("signal U must lie in [0, 1]")
        factors = 1.0 + self.lambdas * (u - self.mu0)
        # Absorbing at zero: the extreme stake (lambda = 1/mu0) hits factor 0
        # when U is at the losing boundary; that component's wealth is then 0
        # forever (log -> -inf), which is the mathematically exact behaviour
        # (a resurrecting clip would be slightly anti-conservative).
        with np.errstate(divide="ignore"):
            self._logw += np.log(np.maximum(factors, 0.0))
        self.t += 1
        return self.wealth

    @property
    def log_wealth(self) -> float:
        m = self._logw.max()
        return float(m + np.log(np.mean(np.exp(self._logw - m))))

    @property
    def wealth(self) -> float:
        lw = self.log_wealth
        return float(np.exp(lw)) if lw < 700 else float("inf")

    def pvalue(self) -> float:
        """Anytime-valid p-value 1/W_t (clipped to 1)."""
        return float(min(1.0, np.exp(-self.log_wealth)))

    def reject(self, alpha: float) -> bool:
        return self.log_wealth >= np.log(1.0 / alpha)


class ConformalTestMartingale:
    """Mixture power-betting martingale on conformal p-values (grows under OOD).

    Betting functions g_eps(u) = eps * u^(eps-1), integral 1, mixed over eps.
    Under exchangeability (in-distribution) the conformal p-values are
    super-uniform (P(pi <= u) <= u), so M_t is a nonnegative supermartingale
    with E[M_t] <= 1 (an exact martingale only if smoothed/randomized conformal
    p-values are fed in); P(sup_t M_t >= 1/delta) <= delta by Ville.
    """

    def __init__(self, n_bets: int = 30):
        self.eps = np.linspace(0.1, 0.95, n_bets)
        self._logm = np.zeros(n_bets)
        self.t = 0

    def update(self, pi: float) -> float:
        pi = min(max(float(pi), 1e-12), 1.0)
        self._logm += np.log(self.eps) + (self.eps - 1.0) * np.log(pi)
        self.t += 1
        return self.value

    @property
    def log_value(self) -> float:
        m = self._logm.max()
        return float(m + np.log(np.mean(np.exp(self._logm - m))))

    @property
    def value(self) -> float:
        lv = self.log_value
        return float(np.exp(lv)) if lv < 700 else float("inf")

    def flag(self, delta: float) -> bool:
        return self.log_value >= np.log(1.0 / delta)


def conformal_pvalue(score: float, calib_scores: np.ndarray) -> float:
    """Split-conformal p-value. Higher nonconformity score -> smaller p-value.

    pi = (1 + #{calib >= score}) / (n + 1).  Uniform under exchangeability.
    """
    calib = np.asarray(calib_scores, float)
    return (1.0 + np.sum(calib >= score)) / (calib.size + 1.0)


def ebh(evalues, alpha: float) -> np.ndarray:
    """e-Benjamini-Hochberg: FDR control at level alpha, no independence needed.

    Reject the k* largest e-values where k* = max{k : e_(k) >= M/(alpha k)}.
    Returns a boolean mask aligned with the input order.
    """
    e = np.asarray(evalues, float)
    M = e.size
    order = np.argsort(-e)              # indices, descending e-value
    e_sorted = e[order]
    ks = np.arange(1, M + 1)
    ok = e_sorted >= (M / (alpha * ks))
    rej = np.zeros(M, bool)
    if ok.any():
        kstar = np.max(np.where(ok)[0]) + 1
        rej[order[:kstar]] = True
    return rej


def azuma_halfwidth(K: int, c: float, eta: float = 0.05) -> float:
    """Azuma-Hoeffding distribution-free CI half-width for a SaCo-style
    coefficient F = (1/K) sum d_i with d_i in [-c, c]:
    2c sqrt(2 log(2/eta) / K). (Tooling; not stated in the paper.)"""
    return 2.0 * c * np.sqrt(2.0 * np.log(2.0 / eta) / K)
