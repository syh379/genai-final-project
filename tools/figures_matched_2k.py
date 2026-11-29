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

BLUE, ORANGE, AQUA, MAGENTA, VIOLET, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#d14b8f", "#6250d6", "#8c8c8c"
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
    arms = [  # label, set, colour, marker, filled, x dodge
        ("+ gap samples, copies dropped", "gap", AQUA, "o", False, 0),
        ("+ gap samples", "gap", AQUA, "o", True, 0),
        ("+ linear samples, γ 2.0", "gamma2.0", BLUE, "D", True, 0),
        ("+ linear samples, γ 1.5", "gamma1.5", BLUE, "s", True, 0),
        ("+ compress0.5 samples", "compress05", VIOLET, "^", True, -1.5),
        ("+ sigmoid samples", "sigmoid", MAGENTA, "o", True, -1),
        ("+ linear samples", "linear", BLUE, "o", True, 1.3),
        ("+ cosine samples", "cosine", ORANGE, "o", True, 4),
    ]
    real, dup, noisy = runs("runs/m1_2k/seed{}"), runs("runs/m2_2k_dup/seed{}"), runs("runs/m3_2k/dupnoise_seed{}")

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.8), sharey=True)
    for ax, (key, title) in zip(axes, [("balanced_acc", "balanced accuracy"), ("macro_f1", "macro-F1")]):
        d = np.array([r[key] for r in dup])
        ax.axhspan(d.mean() - d.std(ddof=1), d.mean() + d.std(ddof=1), color=GREY, alpha=0.15, lw=0)
        ax.axhline(d.mean(), color=GREY, lw=1.2, label="+ duplicated real images (± sd)")
        ax.axhline(np.mean([r[key] for r in noisy]), color=GREY, lw=1.2, ls=":",
                   label="+ duplicated real images with noise (matched to γ 2.0's distance)")
        ax.axhline(np.mean([r[key] for r in real]), color=GREY, lw=1.2, ls="--", label="2k real only")
        for label, name, c, m, filled, dx in arms:
            dropped = "dropped" in label
            v = np.array([r[key] for r in runs("runs/m4_2k/gap_seed{}" if dropped else f"runs/m3_2k/{name}_seed{{}}")])
            x = 0.0 if dropped else copies(name)
            ax.scatter(np.full(len(v), x + dx), v, s=10, color=c, alpha=0.35, lw=0, zorder=2)
            ax.errorbar(x + dx, v.mean(), yerr=v.std(ddof=1), fmt=m, ms=7, color=c, capsize=3,
                        mfc=c if filled else "white", mew=2, zorder=3, label=label)
        ax.set(title=title, xlabel="added images that are near-copies (colour-invariant, %)", xlim=(-8, 110))
    axes[0].set_ylabel("test score (5 seeds, mean ± sd)")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, fontsize=8)
    fig.suptitle("Classifier trained on the DDPM's own 2k images: gap helps, fewer copies alone (γ 2.0) doesn't")
    fig.tight_layout(rect=(0, 0.17, 1, 1))
    fig.savefig(f"{OUT}/matched_2k_utility_vs_memorization.png", dpi=200)


def schedules():
    lo, hi = 0.34, 1.595  # the noise band, sigma = sqrt((1 - abar) / abar)
    ab_hi, ab_lo = 1 / (1 + lo ** 2), 1 / (1 + hi ** 2)
    t = np.arange(1000)
    ab = {s: make_scheduler(s).alphas_cumprod.numpy() for s in ["linear", "cosine", "sigmoid"]}
    band = {s: np.flatnonzero((a > ab_lo) & (a < ab_hi)) for s, a in ab.items()}

    fig, (ax, lanes) = plt.subplots(2, 1, figsize=(7, 5.4), sharex=True,
                                    gridspec_kw={"height_ratios": [2.3, 1]})
    ax.axhspan(ab_lo, ab_hi, color=GREY, alpha=0.15, lw=0)
    ax.annotate(f"noise band  σ ∈ ({lo}, {hi}]", (995, (ab_lo + ab_hi) / 2), ha="right", va="center",
                fontsize=8, color="#555")
    for s, c in [("linear", BLUE), ("cosine", ORANGE), ("sigmoid", MAGENTA)]:
        ax.plot(t, ab[s], color=c, lw=1.2, alpha=0.6)
        b = band[s]
        ax.plot(t[b], ab[s][b], color=c, lw=3.5, solid_capstyle="butt", label=s)
    ax.set(ylabel=r"cumulative $\bar\alpha_t$", ylim=(0, 1.02),
           title="Where each schedule spends its timesteps inside the noise band")
    ax.legend(loc="lower left")

    rows = [("linear", BLUE, band["linear"], "251 steps"),
            ("cosine", ORANGE, band["cosine"], "438 steps"),
            ("sigmoid", MAGENTA, band["sigmoid"], "249 steps"),
            ("gap", AQUA, band["linear"], "251 steps sampled, 0 trained")]
    for i, (s, c, b, note) in enumerate(rows):
        y = len(rows) - 1 - i
        gap = s == "gap"
        lanes.barh(y, b[-1] - b[0] + 1, left=b[0], height=0.6, color="white" if gap else c,
                   edgecolor=c, hatch="////" if gap else None, lw=1.5)
        lanes.annotate(f"t {b[0]}–{b[-1]}: {note}", (b[-1] + 12, y), va="center", fontsize=8, color="#222")
    lanes.set(yticks=range(len(rows)), yticklabels=[r[0] for r in rows][::-1], ylim=(-0.6, len(rows) - 0.4),
              xlabel="timestep t", xlim=(0, 999))
    lanes.grid(axis="y", visible=False)
    lanes.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(f"{OUT}/matched_2k_schedules_noise_band.png", dpi=200)


utility()
schedules()
print(f"wrote {OUT}/matched_2k_utility_vs_memorization.png and {OUT}/matched_2k_schedules_noise_band.png")
