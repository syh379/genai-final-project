"""Unit check for the gap timestep sampler. Author: Varun Chandra.

Draws 1,000,000 timesteps through the exact function the training run uses and asserts:
  1. nothing lands in the excluded band [100, 350];
  2. every one of the 749 allowed values is hit;
  3. the counts are uniform over those values, by a chi-square goodness-of-fit test.

Exits non-zero if any check fails, so the launcher refuses to start on a bad sampler.
"""
import math
import sys

import numpy as np
import torch

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from gap_timesteps import (GAP_HI, GAP_LO, N_ALLOWED, NUM_TRAIN_TIMESTEPS,  # noqa: E402
                           gap_randint)

N = 1_000_000
torch.manual_seed(0)
t = gap_randint(0, NUM_TRAIN_TIMESTEPS, (N,)).numpy()
ok = True

print(f"drew {N:,} timesteps through gap_randint")
print(f"  range observed      : {t.min()} .. {t.max()}")

in_gap = int(((t >= GAP_LO) & (t <= GAP_HI)).sum())
print(f"  landing in [{GAP_LO}, {GAP_HI}] : {in_gap}", "OK" if in_gap == 0 else "FAIL")
ok &= in_gap == 0

counts = np.bincount(t, minlength=NUM_TRAIN_TIMESTEPS)
allowed = np.concatenate([np.arange(0, GAP_LO), np.arange(GAP_HI + 1, NUM_TRAIN_TIMESTEPS)])
missing = int((counts[allowed] == 0).sum())
print(f"  distinct allowed values hit : {len(allowed) - missing}/{N_ALLOWED}",
      "OK" if missing == 0 else "FAIL")
ok &= missing == 0

exp = N / N_ALLOWED
obs = counts[allowed].astype(float)
chi2 = float(((obs - exp) ** 2 / exp).sum())
dof = N_ALLOWED - 1
# Wilson-Hilferty normal approximation to chi-square, so no scipy dependency.
z = (((chi2 / dof) ** (1 / 3)) - (1 - 2 / (9 * dof))) / math.sqrt(2 / (9 * dof))
p = 0.5 * math.erfc(z / math.sqrt(2))
print(f"  expected count/value: {exp:.1f}   observed min {obs.min():.0f} "
      f"max {obs.max():.0f} mean {obs.mean():.1f}")
print(f"  chi-square GOF      : chi2={chi2:.1f} dof={dof} p={p:.4f}",
      "OK (uniform)" if p > 0.001 else "FAIL (not uniform)")
ok &= p > 0.001

halves = (int((t < GAP_LO).sum()), int((t > GAP_HI).sum()))
print(f"  split below/above gap: {halves[0]:,} / {halves[1]:,} "
      f"(expected {N * GAP_LO / N_ALLOWED:,.0f} / {N * (NUM_TRAIN_TIMESTEPS - GAP_HI - 1) / N_ALLOWED:,.0f})")

print("\nRESULT:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
