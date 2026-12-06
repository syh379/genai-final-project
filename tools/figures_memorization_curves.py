"""Memorization vs training epoch on the 2k subset (700 samples per checkpoint, memorized =
d1/d2 < 1/3 in pixel space, as in Gu et al.; the EDM replication uses Varun's 10k-sample rescore
with Gu's own scoring code). Left: the baselines from the midpoint. Right: every
noise-schedule change, all width-128 class-conditional DDPMs, with linear as the reference.

  python tools/figures_memorization_curves.py

γ runs are not separate models: they sample the linear checkpoints with the sampling noise scaled
by γ in the band (tools/score_gamma_curves.sh). "Dodson band" is σ (0.34, 1.595]; "our band" is
σ (0.59, 1.90], from memorization/danger_zone.py at τ 0.75.
"""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE, AQUA, MAGENTA, VIOLET, LILAC, INK = "#2a78d6", "#eb6834", "#1baf7a", "#d14b8f", "#6250d6", "#9a8ff0", "#222"
PALE_BLUE, GREY = "#86b6ef", "#8c8c8c"
OUT = "results/figures/memorization_curves_2k.png"

plt.rcParams.update({
    "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#999", "axes.grid": True, "grid.color": "#e5e5e5",
    "grid.linewidth": 0.6, "lines.linewidth": 2, "lines.markersize": 4.5,
    "legend.frameon": False,
})

RUNS = [  # label, folder, colour, line style, marker, hollow
    ("linear", "r2_width128", BLUE, "-", "o", False),
    ("cosine", "r2_width128_cosine", ORANGE, "-", "o", False),
    ("sigmoid", "r2_width128_sigmoid", MAGENTA, "-", "o", False),
    ("compress0.5, Dodson band (σ 0.34–1.595)", "r2_width128_compress05", VIOLET, "-", "^", False),
    ("compress0.25, Dodson band (σ 0.34–1.595)", "r2_width128_compress0.25", VIOLET, "--", "^", False),
    ("compress0.5, our band (σ 0.59–1.90)", "r2_width128_compress0.5_dz", LILAC, "-", "v", False),
    ("compress0.25, our band (σ 0.59–1.90)", "r2_width128_compress0.25_dz", LILAC, "--", "v", False),
    ("compress0.1, Dodson band (σ 0.34–1.595)", "r2_width128_compress0.1", VIOLET, ":", "^", False),
    ("compress0.1, our band (σ 0.59–1.90)", "r2_width128_compress0.1_dz", LILAC, ":", "v", False),
    ("linear sampled at γ 1.5", "r2_width128_gamma1.5", BLUE, "--", "s", True),
    ("linear sampled at γ 2.0", "r2_width128_gamma2.0", BLUE, ":", "D", True),
    ("gap (skip t 100–350)", "r2_width128_gap", AQUA, "-", "o", False),
]


def load(path, col="mem_ratio"):
    rows = sorted(csv.DictReader(open(path)), key=lambda r: int(r["epoch"]))
    return [int(r["epoch"]) for r in rows], [100 * float(r[col]) for r in rows]


def end_labels(ax, lines):
    # epoch-4000 values, nudged apart where curves end close together, with a short leader line
    ends = [l.get_ydata()[-1] for l in lines]
    ys, gap = list(ends), 3.4
    for i in range(1, len(ys)):
        ys[i] = min(ys[i], ys[i - 1] - gap)
    for i in range(len(ys) - 1, -1, -1):
        ys[i] = max(ys[i], 1.5 if i == len(ys) - 1 else ys[i + 1] + gap)
    for l, y0, y in zip(lines, ends, ys):
        ax.plot([4000, 4230], [y0, y], color=l.get_color(), lw=0.8, clip_on=False)
        ax.text(4250, y, f"{y0:.1f}%", va="center", fontsize=8, color="#222", clip_on=False)


def finish(ax, title):
    ax.set(title=title, xlabel="training epoch", xlim=(0, 4150), ylim=(0, 101))
    lines = sorted(ax.get_lines(), key=lambda l: -l.get_ydata()[-1])  # legend in the order the curves end
    ax.legend(lines, [l.get_label() for l in lines], loc="upper left", fontsize=8, handlelength=3.5)
    end_labels(ax, lines)


fig, (base, ax) = plt.subplots(1, 2, figsize=(13, 5), sharey=True, gridspec_kw={"width_ratios": [1, 1.25]})

gu = list(csv.DictReader(open("results/reference/gu2023_fig1c_digitized.csv")))
base.plot([int(r["epoch"]) for r in gu], [float(r["D_2k"]) for r in gu], "--", color=INK, lw=1.5,
          label="Gu et al. 2023: EDM, CIFAR-10, uncond.")
base.plot(*load("runs/edm_cifar2k/rescore10k.csv", "gu_10k"), marker="o", color=GREY,
          label="our EDM, CIFAR-10, uncond. (10k samples)")
base.plot(*load("results/linear_2k/memorization.csv"), marker="o", color=PALE_BLUE, label="DDPM width 64, Derma, cond.")
base.plot(*load("runs/r2_width128/memorization.csv"), marker="o", color=BLUE, label="DDPM width 128, Derma, cond. (= linear)")
base.set_ylabel("samples memorized (%)")
finish(base, "Baselines")

for label, folder, c, ls, m, hollow in RUNS:
    ax.plot(*load(f"runs/{folder}/memorization.csv"), ls=ls, marker=m, color=c, label=label,
            mfc="white" if hollow else c, mew=1.5)
finish(ax, "Noise-schedule changes (DDPM width 128, Derma, cond.)")

fig.suptitle("Memorization during training on 2k-image subsets")
fig.tight_layout(w_pad=4)
fig.savefig(OUT, dpi=200)
print(f"saved {OUT}")
