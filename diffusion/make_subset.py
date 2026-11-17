import argparse
import json

import numpy as np

from common import NUM_CLASSES, save_grid

p = argparse.ArgumentParser()
p.add_argument("--npz", default="data/dermamnist_corrected_28.npz")
p.add_argument("--n", type=int, default=2000, help="total size, stratified by class")
p.add_argument("--per_class", type=int, help="fixed count per class instead of --n")
p.add_argument("--seed", type=int, default=42)
p.add_argument("--out", required=True)
args = p.parse_args()

d = np.load(args.npz)
labels = d["train_labels"][:, 0]
full = np.bincount(labels, minlength=NUM_CLASSES)

if args.per_class:
    counts = np.full(NUM_CLASSES, args.per_class)
else:
    exact = full / full.sum() * args.n
    counts = np.floor(exact).astype(int)
    for c in np.argsort(counts - exact)[: args.n - counts.sum()]:
        counts[c] += 1

rng = np.random.default_rng(args.seed)
indices = np.sort(np.concatenate([
    rng.choice(np.flatnonzero(labels == c), counts[c], replace=False) for c in range(NUM_CLASSES)
]))

json.dump({
    "npz": args.npz,
    "seed": args.seed,
    "size": len(indices),
    "class_counts": counts.tolist(),
    "full_train_counts": full.tolist(),
    "indices": indices.tolist(),
}, open(args.out, "w"), indent=1)

save_grid(d["train_images"][indices], labels[indices], args.out.replace(".json", "_real.png"))
print(f"{len(indices)} images, class counts {counts.tolist()} (full train {full.tolist()})")
