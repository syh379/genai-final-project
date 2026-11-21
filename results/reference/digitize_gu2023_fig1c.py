# Reads the |D| = 2k/5k/10k curves off Gu et al. (2023) Fig. 1(c), since the paper gives no numbers.
# 20k and 50k sit on zero the whole way and can't be separated from the axis, so they're written as 0.
import csv
import os

import numpy as np
from PIL import Image

HERE = os.path.dirname(__file__)
im = np.array(Image.open(os.path.join(HERE, "gu2023_fig1c.png")).convert("RGB")).astype(int)
colors = {"2k": (65, 11, 85), "5k": (62, 64, 129), "10k": (63, 117, 139)}

# axis calibration from the gridlines: 0.8k epochs = 143.25 px, 2% = 25.5 px
to_epoch = lambda x: (x - 161.75) / 143.25 * 800
to_pct = lambda y: (483.2 - y) / 25.5

epochs = np.arange(0, 4001, 100)
out = {}
for k, c in colors.items():
    mask = np.abs(im - np.array(c)).max(2) < 30
    mask[85:296, 170:378] = False  # legend
    xs, ys = [], []
    for x in range(163, 886):
        rows = np.where(mask[76:495, x])[0]
        if len(rows):
            xs.append(to_epoch(x))
            ys.append(to_pct(76 + rows.mean()))
    v = np.interp(epochs, xs, ys) - 0.03  # line half-width, read off the flat 50k curve
    v[epochs < min(xs)] = 0  # hidden under the other curves at zero
    out[k] = np.clip(v, 0, None)

with open(os.path.join(HERE, "gu2023_fig1c_digitized.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["epoch", "D_2k", "D_5k", "D_10k", "D_20k", "D_50k"])
    for i, e in enumerate(epochs):
        w.writerow([e] + [f"{out[k][i]:.2f}" for k in colors] + ["0.00", "0.00"])
