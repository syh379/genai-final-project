"""Noisy-duplicates control for the matched-2k runs.

Same duplicated real images as M2 (--target_per_class 250), plus Gaussian pixel noise whose std is
chosen so the mean distance to the nearest training image matches gamma2.0's set.

  python tools/make_dupnoise.py
"""
import json
import os

import numpy as np
import torch

OUT = "synthetic_sets_2k/dupnoise"
COUNTS = [184, 141, 20, 225, 0, 0, 221]

d = np.load("data/dermamnist_corrected_28.npz")
idx = np.array(json.load(open("configs/subset_2k_seed42.json"))["indices"])
real, y = d["train_images"][idx], d["train_labels"][idx, 0]
T = torch.from_numpy(real).float().div(255).flatten(1)


def d1(x):
    return torch.cdist(torch.from_numpy(x).float().div(255).flatten(1), T).min(1).values.mean().item()


pick = [np.resize(ci, len(ci) + n)[len(ci):] for c, n in enumerate(COUNTS) for ci in [np.flatnonzero(y == c)]]
base = real[np.concatenate(pick)].astype(np.float32)
labels = np.concatenate([np.full(n, c) for c, n in enumerate(COUNTS)])


def make(std):
    return np.clip(np.round(base + np.random.default_rng(0).normal(0, std, base.shape)), 0, 255).astype(np.uint8)


target = d1(np.load("synthetic_sets_2k/gamma2.0/images.npy"))
lo, hi = 0.0, 40.0
for _ in range(25):
    m = (lo + hi) / 2
    lo, hi = (m, hi) if d1(make(m)) < target else (lo, m)
std = (lo + hi) / 2
x = make(std)
print(f"noise std {std:.2f} (0-255): mean d1 {d1(x):.4f}, gamma2.0 {target:.4f}")

os.makedirs(OUT, exist_ok=True)
np.save(f"{OUT}/images.npy", x)
np.save(f"{OUT}/labels.npy", labels)
json.dump({"what": "C2-style duplicates of the 2k subset (same picks as --target_per_class 250) plus Gaussian "
                   "pixel noise, std chosen so the mean distance to the nearest training image matches gamma2.0's",
           "noise_std_0_255": round(std, 2), "mean_d1": round(d1(x), 4), "gamma2.0_mean_d1": round(target, 4),
           "seed": 0, "counts": COUNTS}, open(f"{OUT}/summary.json", "w"), indent=1)
