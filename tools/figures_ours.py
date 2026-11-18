"""Figures for the width-128 runs, in the style of Cady's memorization/figures.py.

Author: Varun Chandra.

Her figures.py hardcodes `results/<run>/` and her own run names, so it cannot be pointed at
our run folders unchanged. This reuses her rcParams, palette and plot idioms -- the
pixel/colour-invariant pairing, the per-class heatmap, the "same starting noise across
checkpoints" drift grid -- so the two sets read as one deck. Her compare.py IS run
unchanged for the headline four-way curve; see results/figures/ours_memorization_compare.png.

  python tools/figures_ours.py
"""
import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
BLUE, ORANGE, AQUA, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#8a7fb5"
OUT = "results/figures"
REPO = "/data_new/vchandr2"

RUNS = {
    "width64 linear (Cady)": f"{REPO}/genai-final-project/results/linear_2k",
    "width128 linear":       f"{REPO}/genai-final-project/runs/r2_width128",
    "width128 gap":          f"{REPO}/genai-final-project-gap/runs/r2_width128_gap",
    "width128 cosine":       f"{REPO}/genai-final-project-cosine/runs/r2_width128_cosine",
}
COLOR = {"width64 linear (Cady)": GREY, "width128 linear": BLUE,
         "width128 gap": AQUA, "width128 cosine": ORANGE}

plt.rcParams.update({
    "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#999", "axes.grid": True, "grid.color": "#e5e5e5",
    "grid.linewidth": 0.6, "lines.linewidth": 2, "lines.markersize": 5,
    "legend.frameon": False,
})


def read(d, tag=""):
    rows = list(csv.DictReader(open(f"{d}/memorization{tag}.csv")))
    return [int(r["epoch"]) for r in rows], rows


def pct(rows, key="mem_ratio"):
    return [100 * float(r[key]) for r in rows]


def capacity():
    """The headline: doubling width roughly doubles memorization."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for ax, (tag, title) in zip(axes, [("", "pixel L2"),
                                       ("_demean", "colour-invariant L2")]):
        for label in ["width64 linear (Cady)", "width128 linear"]:
            ep, rows = read(RUNS[label], tag)
            m = pct(rows)
            ax.plot(ep, m, "-o", color=COLOR[label], label=label)
            ax.annotate(f"{m[-1]:.0f}%", (ep[-1], m[-1]), xytext=(6, 0),
                        textcoords="offset points", va="center")
        ax.set(title=title, xlabel="training epoch", ylim=(0, 100), xlim=(0, 4600))
    axes[0].set_ylabel("samples memorized (%)")
    axes[0].legend(loc="upper left")
    fig.suptitle("2,000 images, 4,000 epochs: model capacity drives memorization")
    return fig


def schedules():
    """Schedule comparison at width 128, her pc70_schedules idiom on the real 2k runs."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for ax, (tag, title) in zip(axes, [("", "pixel L2"),
                                       ("_demean", "colour-invariant L2")]):
        for label in ["width128 linear", "width128 cosine", "width128 gap"]:
            ep, rows = read(RUNS[label], tag)
            m = pct(rows)
            ax.plot(ep, m, "-o", color=COLOR[label],
                    label=label.replace("width128 ", "").replace("gap", "linear, skip t=100-350"))
            ax.annotate(f"{m[-1]:.0f}%", (ep[-1], m[-1]), xytext=(6, 0),
                        textcoords="offset points", va="center")
        ax.set(title=title, xlabel="training epoch", ylim=(0, 100), xlim=(0, 4600))
    axes[0].set_ylabel("samples memorized (%)")
    axes[0].legend(loc="upper left")
    fig.suptitle("Width 128, 2,000 images: noise schedule comparison")
    return fig


def per_class(label, tag=""):
    d = RUNS[label]
    ep, rows = read(d, tag)
    keep = [i for i, e in enumerate(ep) if e >= 1000]
    m = np.array([[100 * float(rows[i][f"mem_c{c}"]) for i in keep] for c in range(7)])
    counts = json.load(open("configs/subset_2k_seed42.json"))["class_counts"]
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    ax.imshow(m, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    for (c, j), v in np.ndenumerate(m):
        ax.text(j, c, f"{v:.0f}", ha="center", va="center",
                color="white" if v > 50 else "#222", fontsize=8)
    ax.set_xticks(range(len(keep)), [ep[i] for i in keep])
    ax.set_yticks(range(7), [f"{n} ({k})" for n, k in zip(CLASSES, counts)])
    metric = "colour-invariant L2" if tag else "pixel L2"
    ax.set(xlabel="training epoch", title=f"{label}: % memorized per class ({metric})")
    ax.grid(False)
    return fig


def drift(label):
    """Her r2_samples idiom: one fixed noise seed per class, followed across checkpoints."""
    d = RUNS[label]
    epochs = [250, 1000, 2000, 3000, 4000]
    idx = json.load(open("configs/subset_2k_seed42.json"))["indices"]
    train = np.load("data/dermamnist_corrected_28.npz")["train_images"][idx]
    last = np.load(f"{d}/samples_ep4000.npz")["images"]
    t = torch.from_numpy(train.reshape(len(train), -1)).float()
    dd, nn = torch.cdist(torch.from_numpy(last.reshape(len(last), -1)).float(),
                         t).topk(2, largest=False)
    ratio = (dd[:, 0] / dd[:, 1]).numpy()
    # per class: the most copy-like sample at ep4000 (lowest d1/d2), so the row is the
    # clearest case rather than an arbitrary one
    cols = [c * 100 + int(np.argmin(ratio[c * 100:(c + 1) * 100])) for c in range(7)]

    imgs = [np.load(f"{d}/samples_ep{e}.npz")["images"][cols] for e in epochs]
    imgs.append(train[nn[cols, 0].numpy()])
    fig, axes = plt.subplots(len(imgs), 7, figsize=(6, 5.6))
    for r, row in enumerate(imgs):
        for c in range(7):
            ax = axes[r, c]
            ax.imshow(row[c])
            ax.set_xticks([]), ax.set_yticks([])
            ax.grid(False)
            ax.spines[:].set_visible(False)
            if r == 0:
                ax.set_title(CLASSES[c])
        axes[r, 0].set_ylabel("nearest train" if r == len(epochs) else f"ep {epochs[r]}",
                              rotation=0, ha="right", va="center")
    fig.suptitle(f"{label}: same starting noise across checkpoints")
    return fig


def agreement():
    """Our extra axis: does the C1 classifier agree the sample is its conditioned class?"""
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for label in ["width128 linear", "width128 gap", "width128 cosine"]:
        rows = list(csv.DictReader(open(f"{RUNS[label]}/memorization_with_c1.csv")))
        ep = [int(r["epoch"]) for r in rows]
        agr = [100 * float(r["c1_agreement"]) for r in rows]
        mem = [100 * float(r["mem_ratio_color"]) for r in rows]
        axes[0].plot(ep, agr, "-o", color=COLOR[label], label=label.replace("width128 ", ""))
        axes[1].plot(mem, agr, "-o", color=COLOR[label], label=label.replace("width128 ", ""))
    for ax, xl, ti in [(axes[0], "training epoch", "C1 agreement over training"),
                       (axes[1], "samples memorized (%), colour-invariant",
                        "agreement vs memorization")]:
        ax.axhline(100 * 0.5037, color="#666", ls="--", lw=1.2)
        ax.annotate("real test data (class-balanced)", (0.02, 100 * 0.5037 + 1.5),
                    xycoords=("axes fraction", "data"), fontsize=8, color="#666")
        ax.set(xlabel=xl, ylabel="classified as conditioned class (%)", title=ti, ylim=(0, 65))
    axes[0].legend(loc="lower right")
    fig.suptitle("Do generated samples look like their class to the real-data classifier?")
    return fig


os.makedirs(OUT, exist_ok=True)
jobs = [("ours_width_capacity", capacity), ("ours_schedules", schedules),
        ("ours_c1_agreement", agreement)]
for lab, short in [("width128 linear", "linear"), ("width128 gap", "gap"),
                   ("width128 cosine", "cosine")]:
    jobs.append((f"ours_per_class_{short}", lambda l=lab: per_class(l)))
    jobs.append((f"ours_per_class_{short}_demean", lambda l=lab: per_class(l, "_demean")))
    jobs.append((f"ours_drift_{short}", lambda l=lab: drift(l)))
for name, make in jobs:
    fig = make()
    fig.tight_layout()
    fig.savefig(f"{OUT}/{name}.png", dpi=200)
    plt.close(fig)
    print(f"saved {OUT}/{name}.png")
