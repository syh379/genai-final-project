"""Memorization vs training epoch for every width-128 DDPM run on the 2k subset (700 samples per
checkpoint, memorized = d1/d2 < 1/3 in pixel space, as in Gu et al.).

  python tools/figures_memorization_curves.py

γ runs sample the linear checkpoints with extra noise in the band. Until their per-checkpoint
scores exist (runs/r2_width128_gamma{g}/memorization*.csv, see tools/score_gamma_curves.sh),
only their epoch-4000 point from the γ sweep is drawn.
"""
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE, AQUA, MAGENTA, VIOLET, INK = "#2a78d6", "#eb6834", "#1baf7a", "#d14b8f", "#6250d6", "#222"
OUT = "results/figures/memorization_curves_2k.png"

plt.rcParams.update({
    "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#999", "axes.grid": True, "grid.color": "#e5e5e5",
    "grid.linewidth": 0.6, "lines.linewidth": 2, "lines.markersize": 4.5,
    "legend.frameon": False,
})

RUNS = [  # label, folder, colour, line style, marker
    ("linear", "r2_width128", BLUE, "-", "o"),
    ("cosine", "r2_width128_cosine", ORANGE, "-", "o"),
    ("sigmoid", "r2_width128_sigmoid", MAGENTA, "-", "o"),
    ("compress0.5", "r2_width128_compress05", VIOLET, "-", "^"),
    ("gap (skip t 100–350)", "r2_width128_gap", AQUA, "-", "o"),
]
GAMMAS = [("linear, γ 1.5", "1.5", BLUE, "--", "s"), ("linear, γ 2.0", "2.0", BLUE, ":", "D")]


def load(path):
    rows = sorted(csv.DictReader(open(path)), key=lambda r: int(r["epoch"]))
    return [int(r["epoch"]) for r in rows], [100 * float(r["mem_ratio"]) for r in rows]


def sweep_point(path, g):
    for r in csv.DictReader(open(path)):
        if r["file"].startswith(f"g{g}"):
            return int(r["epoch"]), 100 * float(r["mem_ratio"])


fig, ax = plt.subplots(figsize=(7, 4.6))
for label, folder, c, ls, m in RUNS:
    ax.plot(*load(f"runs/{folder}/memorization.csv"), ls=ls, marker=m, color=c, label=label)
for label, g, c, ls, m in GAMMAS:
    curve = f"runs/r2_width128_gamma{g}/memorization.csv"
    if os.path.exists(curve):
        ax.plot(*load(curve), ls=ls, marker=m, color=c, mfc="white", mew=1.5, label=label)
    else:
        x, y = sweep_point("runs/gamma_sweep/memorization.csv", g)
        ax.plot(x, y, ls="none", marker=m, ms=7, color=c, mfc="white", mew=1.8, label=f"{label} (epoch 4000 only)")

gu = list(csv.DictReader(open("results/reference/gu2023_fig1c_digitized.csv")))
ax.plot([int(r["epoch"]) for r in gu], [float(r["D_2k"]) for r in gu], "--", color=INK, lw=1.2,
        label="Gu et al. 2023, EDM on CIFAR-10 2k")
ax.set(title="Memorization during training on the 2k DermaMNIST subset", xlabel="training epoch",
       ylabel="samples memorized (%)", xlim=(0, 4150), ylim=(0, 101))
ax.legend(loc="upper left", fontsize=8)
fig.tight_layout()
fig.savefig(OUT, dpi=200)
print(f"saved {OUT}")
