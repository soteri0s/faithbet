#!/usr/bin/env python3
"""CLI wrapper around run_benchmark.py that PINS the ImageNet-domain vision source to
zh-plus/tiny-imagenet (skipping the Imagenette candidates).

Why: `--vision-data imagenet` in run_benchmark.py tries frgfm/imagenette first and only
falls back to tiny-imagenet. The paper's headline vision runs (Tables 1-2) landed
on tiny-imagenet via that fallback; on a fresh machine Imagenette may load
successfully and silently change the dataset. This wrapper reproduces the
tiny-imagenet path deterministically (same RNG draw order as the original run).

Usage: identical CLI to run_benchmark.py, e.g.
    python run_vision_tiny.py --task vision --ood-score plausibility \
        --vision-data imagenet --rounds 300 --seeds 3 --json out.json
"""
import importlib.util
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))

spec = importlib.util.spec_from_file_location(
    "run_real", os.path.join(_HERE, "run_benchmark.py"))
run_real = importlib.util.module_from_spec(spec)
sys.modules["run_real"] = run_real
spec.loader.exec_module(run_real)

_orig_load_images = run_real.load_images


def _tiny_load_images(n_needed, rng, source="cifar10"):
    if source == "imagenet":
        from datasets import load_dataset
        data = load_dataset("zh-plus/tiny-imagenet", split="valid")
        idx = rng.integers(0, len(data), size=n_needed)
        print("[vision] loaded ImageNet-domain images via zh-plus/tiny-imagenet "
              "(pinned by run_vision_tiny.py)")
        return ([data[int(i)]["image"].convert("RGB") for i in idx],
                "ImageNet (real, zh-plus/tiny-imagenet)")
    return _orig_load_images(n_needed, rng, source)


run_real.load_images = _tiny_load_images

if __name__ == "__main__":
    run_real.main()
