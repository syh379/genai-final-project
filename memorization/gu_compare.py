import csv

import matplotlib.pyplot as plt

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
plt.rcParams.update({
    "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#999", "axes.grid": True, "grid.color": "#e5e5e5", "grid.linewidth": 0.6,
    "lines.linewidth": 2, "lines.markersize": 5, "legend.frameon": False,
})


def load(path):
    rows = list(csv.DictReader(open(path)))
    return [int(r["epoch"]) for r in rows], [100 * float(r["mem_ratio"]) for r in rows]


gu = list(csv.DictReader(open("results/reference/gu2023_fig1c_digitized.csv")))
gu = [int(r["epoch"]) for r in gu], [float(r["D_2k"]) for r in gu]
cifar = load("runs/edm_cifar2k/memorization.csv")

fig, (a, b) = plt.subplots(1, 2, figsize=(9.5, 3.4))
a.plot(*gu, "--", color="#222", label="Gu et al. Fig. 1(c), seed 1024, 10k samples")
a.plot(*cifar, "-o", color=BLUE, label="ours, seed 42, 700 samples")
a.set(title="Same setup: EDM, CIFAR-10 2k, unconditional", xlabel="training epoch",
      ylabel="samples memorized (%)", ylim=(0, 16), xlim=(0, 4200))
a.legend(loc="upper left")

b.plot(*gu, "--", color="#222", label="Gu EDM, CIFAR-10, uncond.")
b.plot(*cifar, "-o", color=BLUE, label="EDM, CIFAR-10, uncond. (ours)")
b.plot(*load("results/linear_2k/memorization.csv"), "-o", color=ORANGE, label="DDPM width 64, Derma, cond.")
b.plot(*load("runs/r2_width128/memorization.csv"), "-o", color=AQUA, label="DDPM width 128, Derma, cond.")
b.set(title="All 2k runs (pixel L2)", xlabel="training epoch", ylim=(0, 100), xlim=(0, 4200))
b.legend(loc="upper left")

fig.tight_layout()
fig.savefig("results/figures/gu_vs_ours_2k.png", dpi=200)
print("saved results/figures/gu_vs_ours_2k.png")
