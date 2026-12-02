"""
Torch-free self-tests for the estimators. Run:  python -m faithbet.test_accumulators
Checks the guarantees empirically: Type-I control, power, OOD calibration,
and e-BH behaviour.
"""
import numpy as np
from .accumulators import (BettingMartingale, ConformalTestMartingale,
                           conformal_pvalue, ebh, azuma_halfwidth)


def _wealth_run(mu, T, rng):
    bm = BettingMartingale(mu0=0.5)
    for _ in range(T):
        bm.update(float(rng.random() < mu))
    return bm.wealth


def test_type_I_control():
    rng = np.random.default_rng(0)
    alpha = 0.1
    rejects = 0
    N = 1500
    for _ in range(N):
        bm = BettingMartingale(mu0=0.5)
        crossed = False
        for _ in range(300):
            bm.update(float(rng.random() < 0.5))   # null mu = 0.5
            if bm.reject(alpha):
                crossed = True
                break
        rejects += crossed
    rate = rejects / N
    assert rate <= alpha + 0.02, f"Type-I {rate} exceeds {alpha}"
    return rate


def test_power():
    rng = np.random.default_rng(1)
    wins = sum(_wealth_run(0.65, 300, rng) >= 20 for _ in range(300)) / 300
    assert wins > 0.8, f"power too low: {wins}"
    return wins


def test_conformal_calibration():
    rng = np.random.default_rng(2)
    delta = 0.1
    fp = 0
    N = 1000
    for _ in range(N):
        ctm = ConformalTestMartingale()
        flagged = False
        for _ in range(200):
            ctm.update(rng.random())               # uniform = in-distribution
            if ctm.flag(delta):
                flagged = True
                break
        fp += flagged
    rate = fp / N
    assert rate <= delta + 0.02, f"OOD false alarm {rate} exceeds {delta}"
    return rate


def test_conformal_detects_ood():
    rng = np.random.default_rng(3)
    ctm = ConformalTestMartingale()
    for _ in range(50):
        ctm.update(rng.beta(0.3, 1.0))             # skewed small = OOD
    assert ctm.flag(0.05), "failed to detect OOD"
    return ctm.value


def test_ebh():
    # one strong, one borderline, one null e-value
    e = [1e6, 30.0, 0.5]
    rej = ebh(e, 0.05)
    assert rej[0] and not rej[2], f"unexpected e-BH result {rej}"
    return rej.tolist()


if __name__ == "__main__":
    print("Type-I (alpha=0.10):       ", f"{test_type_I_control():.4f}  (<= ~0.12)")
    print("Power (mu=0.65):           ", f"{test_power():.3f}  (> 0.8)")
    print("OOD false alarm (d=0.10):  ", f"{test_conformal_calibration():.4f}  (<= ~0.12)")
    print("OOD detection value:       ", f"{test_conformal_detects_ood():.2e}  (>= 20)")
    print("e-BH on [1e6,30,0.5]:      ", test_ebh())
    print("Azuma half-width (K=400):  ", f"{azuma_halfwidth(400, 1.0):.3f}")
    print("\nALL TESTS PASSED")
