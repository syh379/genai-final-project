import argparse
import csv
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

NUM_CLASSES = 7

p = argparse.ArgumentParser()
p.add_argument("samples", nargs="+", help="samples_ep*.npz from diffusion/sample.py")
p.add_argument("--subset", required=True, help="subset json the DDPM was trained on")
p.add_argument("--npz", default="data/dermamnist_corrected_28.npz")
p.add_argument("--threshold", type=float, default=1 / 3)
p.add_argument("--pairs", type=int, default=16, help="nearest-neighbour pairs to save per file")
p.add_argument("--demean", action="store_true", help="remove per-image mean colour")
p.add_argument("--out", help="csv path; defaults to next to the first samples file")
args = p.parse_args()
tag = "_demean" if args.demean else ""


def feats(images):
    x = torch.from_numpy(images).float().div(255).flatten(1, 2)
    if args.demean:
        x = x - x.mean(1, keepdim=True)
    return x.flatten(1)


idx = np.array(json.load(open(args.subset))["indices"])
train = np.load(args.npz)["train_images"][idx]
train_flat = feats(train)

out = args.out or os.path.join(os.path.dirname(args.samples[0]), f"memorization{tag}.csv")
rows = []
for path in args.samples:
    s = np.load(path)
    x = feats(s["images"])
    d, nn = torch.cdist(x, train_flat).topk(2, largest=False)
    ratio = (d[:, 0] / d[:, 1]).numpy()
    mem = ratio < args.threshold
    labels = s["labels"]

    row = {
        "file": os.path.basename(path),
        "epoch": int(s["epoch"]) if "epoch" in s else -1,
        "n": len(x),
        "mem_ratio": mem.mean(),
        "copied_train_images": len(np.unique(nn[mem, 0].numpy())),
        "mean_d1": d[:, 0].mean().item(),
    }
    for c in range(NUM_CLASSES):
        row[f"mem_c{c}"] = mem[labels == c].mean() if (labels == c).any() else np.nan
    rows.append(row)
    print(f"{row['file']}: epoch {row['epoch']}  mem {row['mem_ratio']:.3f}  "
          f"copied {row['copied_train_images']}/{len(train)} train imgs  per-class "
          + " ".join(f"{row[f'mem_c{c}']:.2f}" for c in range(NUM_CLASSES)))

    order = np.argsort(ratio)[: args.pairs]
    pairs = [np.concatenate([s["images"][i], train[nn[i, 0]]], axis=0) for i in order]
    Image.fromarray(np.concatenate(pairs, axis=1)).resize(
        (len(order) * 28 * 3, 56 * 3), Image.NEAREST
    ).save(path.replace(".npz", f"_nn{tag}.png"))

rows.sort(key=lambda r: r["epoch"])
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)

if len(rows) > 1:
    fig, ax = plt.subplots(figsize=(6, 4))
    ep = [r["epoch"] for r in rows]
    ax.plot(ep, [r["mem_ratio"] for r in rows], "k-o", label="all")
    for c in range(NUM_CLASSES):
        ax.plot(ep, [r[f"mem_c{c}"] for r in rows], lw=0.8, alpha=0.7, label=f"class {c}")
    ax.set(xlabel="training epoch", ylabel=f"memorization ratio{tag} (d1/d2 < {args.threshold:.2f})", ylim=(0, 1))
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out.replace(".csv", ".png"), dpi=150)
print(f"saved {out}")
