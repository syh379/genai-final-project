"""Write per-class sample grids for the class-conditional runs.

Author: Varun Chandra.

Only runs that carry a conditioning label can be split. The four DermaMNIST DDPM runs
sample 100 images per class per checkpoint, and the C3/C4 synthetic sets carry the class
they were generated for. The EDM CIFAR run is unconditional (--cond=0, labels stored as
-1), so it has no class to split on and is deliberately excluded -- assigning it classes
would mean running a classifier over it, which invents a label rather than reporting one.

One PNG per (run, checkpoint, class), a 10-wide grid at 3x nearest-neighbour zoom. Grids
rather than ~40,000 individual files: same content, inspectable at a glance, a few hundred
git objects instead of tens of thousands.

  python tools/split_samples_by_class.py
"""
import math
from pathlib import Path

import numpy as np
from PIL import Image

DERMA = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
BASE = Path("/data_new/vchandr2")
RUNS = [
    ("derma_linear_w128", BASE / "genai-final-project/runs/r2_width128"),
    ("derma_width64", BASE / "genai-final-project/runs/r2_width64"),
    ("derma_gap_w128", BASE / "genai-final-project-gap/runs/r2_width128_gap"),
    ("derma_cosine_w128", BASE / "genai-final-project-cosine/runs/r2_width128_cosine"),
]
SYNTH = BASE / "genai-final-project-c1/runs/synth"
OUT = BASE / "genai-final-project/results/samples_by_class"


def grid(imgs, cols=10, zoom=3):
    n, h, w, _ = imgs.shape
    rows = math.ceil(n / cols)
    canvas = np.zeros((rows * h, cols * w, 3), np.uint8)
    for i, im in enumerate(imgs):
        r, c = divmod(i, cols)
        canvas[r * h:(r + 1) * h, c * w:(c + 1) * w] = im
    return Image.fromarray(canvas).resize((cols * w * zoom, rows * h * zoom), Image.NEAREST)


made = 0
for name, d in RUNS:
    files = sorted(d.glob("samples_ep*.npz"), key=lambda p: int(p.stem.split("ep")[-1]))
    if not files:
        print(f"{name}: no samples, skipped")
        continue
    for f in files:
        s = np.load(f)
        imgs, labels, ep = s["images"], s["labels"], int(s["epoch"])
        for c in range(7):
            sel = imgs[labels == c]
            if not len(sel):
                continue
            p = OUT / name / f"ep{ep:05d}"
            p.mkdir(parents=True, exist_ok=True)
            grid(sel).save(p / f"class{c}_{DERMA[c]}.png")
            made += 1
    print(f"  {name}: {len(files)} checkpoints x 7 classes")

for sch in ("linear", "gap", "cosine"):
    im, lb = np.load(SYNTH / sch / "images.npy"), np.load(SYNTH / sch / "labels.npy")
    p = OUT / f"synthetic_{sch}"
    p.mkdir(parents=True, exist_ok=True)
    for c in range(7):
        sel = im[lb == c]
        if not len(sel):
            continue
        grid(sel[:200]).save(p / f"class{c}_{DERMA[c]}.png")
        made += 1
    print(f"  synthetic_{sch}: {np.bincount(lb, minlength=7).tolist()} (grids capped at 200/class)")

print(f"\n{made} per-class grids -> {OUT}")
