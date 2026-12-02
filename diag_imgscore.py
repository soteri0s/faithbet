#!/usr/bin/env python3
"""Diagnostic: what does the image plausibility score actually assign to clean vs
zero vs blur vs air patches on the REAL ViT/CIFAR inputs? Prints raw scores and
the clean-calibration distribution so we can see whether blur is (wrongly) scored
high. Fast: no IG, no seeds, a handful of images."""
import numpy as np, torch
import os, sys, importlib.util
import torchvision.transforms.functional as TF
from transformers import AutoImageProcessor, AutoModelForImageClassification

# Register the benchmark runner as module `run_real` (same shim as disentangle.py).
_HERE = os.path.dirname(os.path.abspath(__file__))


def _load_run_real():
    cands = [
        os.path.join(_HERE, "run_benchmark.py"),
        os.path.join(_HERE, "run_real.py"),
    ]
    for c in cands:
        if os.path.exists(c):
            spec = importlib.util.spec_from_file_location("run_real", c)
            mod = importlib.util.module_from_spec(spec)
            sys.modules["run_real"] = mod
            spec.loader.exec_module(mod)
            return mod
    raise ModuleNotFoundError(
        "run_benchmark.py not found in the repository root.")


R = _load_run_real()

dev = R.pick_device()
proc = AutoImageProcessor.from_pretrained("google/vit-base-patch16-224")
model = AutoModelForImageClassification.from_pretrained("google/vit-base-patch16-224").to(dev).eval()
imgs, src = R.load_images(80, np.random.default_rng(0))
G, PS = 14, 16

def pv_of(im):
    return proc(images=im.convert("RGB"), return_tensors="pt").pixel_values.to(dev)

# clean pixel distribution + calib pool of clean random-16-patch scores
pmu, psd = R.pixel_value_dist([pv_of(im) for im in imgs[:48]])
print(f"clean pixel dist: mu={pmu:.3f} sd={psd:.3f}")
rng = np.random.default_rng(1)
calib = np.array([R.patch_value_score(pv_of(im), list(rng.choice(G*G, 16, replace=False)),
                                      G, PS, pmu, psd) for im in imgs[:48]])
print(f"clean calib score: mean={calib.mean():.3f} median={np.median(calib):.3f} "
      f"p90={np.quantile(calib,0.9):.3f} max={calib.max():.3f}")

def score(pv, idx):
    return R.patch_value_score(pv, idx, G, PS, pmu, psd)

print("\nper-image scores on a fixed 16-patch set (idx 0..15):")
print("  %-6s %-8s %-8s %-8s %-8s" % ("img", "clean", "zero", "blur", "air"))
idx = list(range(16))
for im in imgs[48:54]:
    pv = pv_of(im)
    blur = TF.gaussian_blur(pv, 31, 8.0)
    z = pv.clone();    [z[:, :, (p//G)*PS:(p//G+1)*PS, (p%G)*PS:(p%G+1)*PS].zero_() for p in idx]
    b = pv.clone()
    a = pv.clone()
    for p in idx:
        sl = (slice(None), slice(None), slice((p//G)*PS,(p//G+1)*PS), slice((p%G)*PS,(p%G+1)*PS))
        b[sl] = blur[sl]
        a[sl] = pv.min()           # extreme value = "air"-like baseline
    print("  %-6s %-8.3f %-8.3f %-8.3f %-8.3f" % (
        "-", score(pv, idx), score(z, idx), score(b, idx), score(a, idx)))

print("\nReading: 'blur' should be <= 'clean' (and well below 'air'); a small delta "
      "vs clean means the score is NOT what flags blur -- the quarantine comes from\n"
      "the conformal martingale on a long stream. If 'blur' >> 'clean', the pixel\n"
      "score itself is the culprit.")
