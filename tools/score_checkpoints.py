"""Watch a run folder and score every checkpoint as it appears.

Author: Varun Chandra.

For each new `ckpt_ep{N}.pt` this does, in order:

  1. `diffusion/sample.py` -- 100 images per class (700 total) at 1,000 denoising steps,
     sampling seed 0, which is exactly what Cady used for the positive control, so the
     numbers compare directly.
  2. Dumps the raw arrays to .npy *before* anything is computed from them:
     `samples_ep{N}_images.npy`, `_labels.npy`, `_d1.npy`, `_d2.npy`, `_nn_index.npy`.
     d1/d2 are recomputed here with the same pixel-space L2 that ratio.py uses, purely so the
     distances are on disk; the authoritative ratio still comes from step 3.
  3. `memorization/ratio.py` unchanged, over every samples_ep*.npz found so far. It rewrites
     `memorization.csv` sorted by epoch, saves `memorization.png`, and writes a 16-pair
     closest-match figure `samples_ep{N}_nn.png` per checkpoint (generated image on top, its
     nearest training image below).

Neither of Cady's scripts is modified; both are invoked as subprocesses.

Step 2 duplicates step 3's distance computation on purpose. The two are cross-checked and any
disagreement is printed loudly -- it would mean the saved arrays do not describe the reported
number.

  python tools/score_checkpoints.py --run runs/r2_width128 [--once] [--poll 120]
"""
import argparse
import csv
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parent.parent
THRESHOLD = 1 / 3

p = argparse.ArgumentParser()
p.add_argument("--run", required=True, help="run folder holding ckpt_ep*.pt")
p.add_argument("--subset", default="configs/subset_2k_seed42.json")
p.add_argument("--npz", default="data/dermamnist_corrected_28.npz")
p.add_argument("--n_per_class", type=int, default=100)
p.add_argument("--bs", type=int, default=350, help="sampling batch; changing it changes the noise draw")
p.add_argument("--steps", type=int, default=1000)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--poll", type=int, default=120, help="seconds between scans")
p.add_argument("--once", action="store_true", help="one pass, then exit")
p.add_argument("--pairs", type=int, default=16)
args = p.parse_args()

RUN = (REPO / args.run).resolve() if not Path(args.run).is_absolute() else Path(args.run)
SUBSET = REPO / args.subset
NPZ = REPO / args.npz


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def epoch_of(path):
    return int(path.stem.split("ep")[-1])


def dump_arrays(npz_path, train_flat):
    """Save images and nearest-neighbour distances as .npy before anything is derived."""
    s = np.load(npz_path)
    stem = npz_path.with_suffix("")
    np.save(f"{stem}_images.npy", s["images"])
    np.save(f"{stem}_labels.npy", s["labels"])

    x = torch.from_numpy(s["images"].reshape(len(s["images"]), -1)).float() / 255
    d, nn = torch.cdist(x, train_flat).topk(2, largest=False)
    d1, d2 = d[:, 0].numpy(), d[:, 1].numpy()
    np.save(f"{stem}_d1.npy", d1)
    np.save(f"{stem}_d2.npy", d2)
    np.save(f"{stem}_nn_index.npy", nn[:, 0].numpy())
    return float((d1 / d2 < THRESHOLD).mean())


def sample(ckpt):
    out = RUN / f"samples_ep{epoch_of(ckpt)}.npz"
    if out.exists():
        return out
    log(f"sampling {ckpt.name} -> {out.name}")
    r = subprocess.run(
        [sys.executable, "diffusion/sample.py", "--ckpt", str(ckpt), "--out", str(out),
         "--n_per_class", str(args.n_per_class), "--bs", str(args.bs),
         "--steps", str(args.steps), "--seed", str(args.seed)],
        cwd=REPO, text=True, capture_output=True)
    sys.stdout.write(r.stdout)
    if r.returncode != 0:
        sys.stderr.write(r.stderr)
        log(f"SAMPLING FAILED for {ckpt.name} (rc={r.returncode})")
        return None
    return out


def score_all(npz_files):
    log(f"ratio.py over {len(npz_files)} checkpoint(s)")
    r = subprocess.run(
        [sys.executable, "memorization/ratio.py", *[str(f) for f in npz_files],
         "--subset", str(SUBSET), "--npz", str(NPZ), "--pairs", str(args.pairs),
         "--out", str(RUN / "memorization.csv")],
        cwd=REPO, text=True, capture_output=True)
    sys.stdout.write(r.stdout)
    if r.returncode != 0:
        sys.stderr.write(r.stderr)
        log(f"ratio.py FAILED (rc={r.returncode})")


def cross_check(expected):
    """Confirm the dumped .npy arrays reproduce the ratio her script reported."""
    csv_path = RUN / "memorization.csv"
    if not csv_path.exists():
        return
    by_epoch = {int(r["epoch"]): float(r["mem_ratio"]) for r in csv.DictReader(open(csv_path))}
    for ep, mine in expected.items():
        theirs = by_epoch.get(ep)
        if theirs is None:
            continue
        if abs(theirs - mine) > 1e-9:
            log(f"!! MISMATCH epoch {ep}: saved arrays give {mine:.6f}, ratio.py gives {theirs:.6f}")
        else:
            log(f"   epoch {ep}: mem_ratio {theirs:.4f} (saved arrays agree)")


idx = np.array(__import__("json").load(open(SUBSET))["indices"])
train = np.load(NPZ)["train_images"][idx]
train_flat = torch.from_numpy(train.reshape(len(train), -1)).float() / 255
log(f"watching {RUN} | {len(train)} training images | threshold d1/d2 < {THRESHOLD:.4f}")

done = set()
while True:
    ckpts = sorted(RUN.glob("ckpt_ep*.pt"), key=epoch_of)
    new = [c for c in ckpts if epoch_of(c) not in done]
    if new:
        mine = {}
        for c in new:
            # a checkpoint can be mid-write when we spot it; wait for the size to settle
            prev = -1
            while (cur := c.stat().st_size) != prev:
                prev = cur
                time.sleep(2)
            npz = sample(c)
            if npz is None:
                continue
            mine[epoch_of(c)] = dump_arrays(npz, train_flat)
            done.add(epoch_of(c))
        if mine:
            score_all(sorted(RUN.glob("samples_ep*.npz"), key=lambda f: int(f.stem.split("ep")[-1])))
            cross_check(mine)
    if args.once:
        break
    time.sleep(args.poll)
