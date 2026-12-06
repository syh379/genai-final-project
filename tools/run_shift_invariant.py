"""Driver for memorization/shift_invariant.py.

Author: Varun Chandra (driver only).

The metric itself -- flips, shifted crops, min-over-versions, the d1/d2 rule -- is
hand-written in memorization/shift_invariant.py and is imported here unchanged. This file
only loads data, calls those functions, and writes the tables and figures.

On the "plain" baseline: the invariant metric compares 24x24 centre crops, because shifting
by up to 2 px costs a 2 px border. Two plain baselines are therefore reported.

  plain_full  full 28x28 L2, exactly what memorization/ratio.py computes. This is the
              number that must reproduce the project's existing ~90.1% at linear ep4000.
  plain_crop  the same 24x24 centre crop the invariant metric uses, with no flips and no
              shifts. This is the like-for-like control: the only difference from the
              invariant run is the transform family, not the field of view.

new/lost catches are reported against plain_full, since that is the metric the project's
published numbers use.
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "diffusion"))
from common import load_subset                      # noqa: E402
from memorization.shift_invariant import (          # noqa: E402
    center_crop, memorization_ratio, min_distances, save_new_catches, to_float)

p = argparse.ArgumentParser()
p.add_argument("--samples", required=True, help="samples_ep*.npz")
p.add_argument("--label", required=True)
p.add_argument("--epoch", type=int, required=True)
p.add_argument("--outdir", required=True)
p.add_argument("--subset", default=str(REPO / "configs/subset_2k_seed42.json"))
p.add_argument("--npz", default=str(REPO / "data/dermamnist_corrected_28.npz"))
p.add_argument("--s", type=int, default=2)
p.add_argument("--batch", type=int, default=50)
p.add_argument("--device", default="cuda")
a = p.parse_args()

out = Path(a.outdir); out.mkdir(parents=True, exist_ok=True)
train_u8, _ = load_subset(a.npz, a.subset)
gen_u8 = np.load(a.samples)["images"]
train, gen = to_float(train_u8), to_float(gen_u8)

t0 = time.time()
# plain_full: ratio.py's own computation, full 28x28
tf = train.flatten(1).to(a.device)
gf = gen.flatten(1).to(a.device)
plain_full = memorization_ratio(torch.cdist(gf, tf).cpu())
# plain_crop: same 24x24 window as the invariant metric, no transforms
tc = center_crop(train, a.s).flatten(1).to(a.device)
gc = center_crop(gen, a.s).flatten(1).to(a.device)
plain_crop = memorization_ratio(torch.cdist(gc, tc).cpu())
# the invariant metric, from the hand-written module
dist, best = min_distances(gen, train, s=a.s, batch=a.batch, device=a.device)
inv = memorization_ratio(dist)
secs = time.time() - t0

new = int((inv["flags"] & ~plain_full["flags"]).sum())
lost = int((plain_full["flags"] & ~inv["flags"]).sum())
png = out / f"new_catches_ep{a.epoch}.png"
save_new_catches(gen_u8, train_u8, plain_full, inv, best, str(png), s=a.s)

row = dict(run=a.label, epoch=a.epoch, n=len(gen_u8),
           plain_full=round(plain_full["ratio"], 6), plain_crop=round(plain_crop["ratio"], 6),
           shift_flip_invariant=round(inv["ratio"], 6), new_catches=new, lost_catches=lost,
           seconds=round(secs, 1))
print("  " + "  ".join(f"{k}={v}" for k, v in row.items()))
f = out / "shift_invariant.csv"
first = not f.exists()
with open(f, "a", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(row.keys()))
    if first:
        w.writeheader()
    w.writerow(row)
