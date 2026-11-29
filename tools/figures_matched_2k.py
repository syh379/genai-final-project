"""Figures for the matched-2k classifier runs and the four noise schedules.

  python tools/figures_matched_2k.py
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, "diffusion")
from common import make_scheduler  # noqa: E402

BLUE, ORANGE, AQUA, MAGENTA, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#d14b8f", "#8c8c8c"
OUT = "results/figures"
SEEDS = [42, 43, 44, 45, 46]

plt.rcParams.update({
    "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#999", "axes.grid": True, "grid.color": "#e5e5e5",
    "grid.linewidth": 0.6, "lines.linewidth": 2, "lines.markersize": 5,
    "legend.frameon": False,
})


def runs(pattern):
    return [json.load(open(pattern.format(s) + "/results.json"))["test"] for s in SEEDS]


def copies(s):
    return 100 * np.load(f"synthetic_sets_2k/{s}/flag_color.npy").mean()


def utility():
    arms = [  # label, runs, % colour-invariant copies in the added set, colour, filled, x dodge
        ("+ gap samples, copies dropped", runs("runs/m4_2k/gap_seed{}"), 0.0, AQUA, False, 0),
        ("+ gap samples", runs("runs/m3_2k/gap_seed{}"), copies("gap"), AQUA, True, 0),
        ("+ sigmoid samples", runs("runs/m3_2k/sigmoid_seed{}"), copies("sigmoid"), MAGENTA, True, -1.5),
        ("+ linear samples", runs("runs/m3_2k/linear_seed{}"), copies("linear"), BLUE, True, 0),
        ("+ cosine samples", runs("runs/m3_2k/cosine_seed{}"), copies("cosine"), ORANGE, True, 1.5),
    ]
    real, dup = runs("runs/m1_2k/seed{}"), runs("runs/m2_2k_dup/seed{}")

    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), sharey=True)
    for ax, (key, title) in zip(axes, [("balanced_acc", "balanced accuracy"), ("macro_f1", "macro-F1")]):
        d = np.array([r[key] for r in dup])
        ax.axhspan(d.mean() - d.std(ddof=1), d.mean() + d.std(ddof=1), color=GREY, alpha=0.15, lw=0)
        ax.axhline(d.mean(), color=GREY, lw=1.2, label="+ duplicated real images (± sd)")
        ax.axhline(np.mean([r[key] for r in real]), color=GREY, lw=1.2, ls="--", label="2k real only")
        for label, rs, x, c, filled, dx in arms:
            v = np.array([r[key] for r in rs])
            ax.scatter(np.full(len(v), x + dx), v, s=10, color=c, alpha=0.35, lw=0, zorder=2)
            ax.errorbar(x + dx, v.mean(), yerr=v.std(ddof=1), fmt="o", ms=8, color=c, capsize=3,
                        mfc=c if filled else "white", mew=2, zorder=3, label=label)
        ax.set(title=title, xlabel="added images that are near-copies (colour-invariant, %)", xlim=(-8, 108))
    axes[0].set_ylabel("test score (5 seeds, mean ± sd)")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=4, fontsize=8)
    fig.suptitle("Classifier trained on the DDPM's own 2k images: fewer copies, more useful samples")
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(f"{OUT}/matched_2k_utility_vs_memorization.png", dpi=200)


def schedules():
    t = np.arange(1000)
    ab = {s: make_scheduler(s).alphas_cumprod.numpy() for s in ["linear", "cosine", "sigmoid"]}
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    ax.axvspan(100, 350, color=AQUA, alpha=0.15, lw=0)
    ax.annotate("gap: linear schedule,\nnever trained on\nt = 100–350", (225, 0.04), ha="center", va="bottom",
                fontsize=8, color="#126b4b")
    for seg in (slice(0, 100), slice(351, 1000)):
        ax.plot(t[seg], ab["linear"][seg], color=AQUA, lw=7, alpha=0.4, solid_capstyle="butt",
                label="gap (steps it trains on)" if seg.start == 0 else None)
    for s, c in [("linear", BLUE), ("cosine", ORANGE), ("sigmoid", MAGENTA)]:
        ax.plot(t, ab[s], color=c, label=s)
    ax.set(xlabel="timestep t", ylabel=r"cumulative $\bar\alpha_t$", xlim=(0, 999), ylim=(0, 1.02),
           title=r"$\bar\alpha_t$ for the four width-128 runs")
    ax.legend(loc="upper right", bbox_to_anchor=(1, 0.78))
    fig.tight_layout()
    fig.savefig(f"{OUT}/matched_2k_schedules_alphabar.png", dpi=200)


utility()
schedules()
print(f"wrote {OUT}/matched_2k_utility_vs_memorization.png and {OUT}/matched_2k_schedules_alphabar.png")
