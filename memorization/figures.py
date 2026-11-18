import csv
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import torch

CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
OUT = "results/figures"

plt.rcParams.update({
    "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#999", "axes.grid": True, "grid.color": "#e5e5e5", "grid.linewidth": 0.6,
    "lines.linewidth": 2, "lines.markersize": 5, "legend.frameon": False,
})


def read(run, tag=""):
    rows = list(csv.DictReader(open(f"results/{run}/memorization{tag}.csv")))
    return [int(r["epoch"]) for r in rows], rows


def r2_curves():
    fig, ax = plt.subplots(figsize=(5, 3.2))
    for tag, label, c in [("", "pixel L2", BLUE), ("_demean", "colour-invariant L2", ORANGE)]:
        ep, rows = read("linear_2k", tag)
        mem = [100 * float(r["mem_ratio"]) for r in rows]
        ax.plot(ep, mem, "-o", color=c, label=label)
        ax.annotate(f"{mem[-1]:.0f}%", (ep[-1], mem[-1]), xytext=(6, 0), textcoords="offset points", va="center")
    ax.set(xlabel="training epoch", ylabel="samples memorized (%)", ylim=(0, 100), xlim=(0, 4400),
           title="Linear DDPM, 2k images: memorization over training")
    ax.legend(loc="upper left")
    return fig


def r2_per_class():
    ep, rows = read("linear_2k")
    keep = [i for i, e in enumerate(ep) if e >= 1000]
    m = np.array([[100 * float(rows[i][f"mem_c{c}"]) for i in keep] for c in range(7)])
    counts = json.load(open("configs/subset_2k_seed42.json"))["class_counts"]
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    ax.imshow(m, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    for (c, j), v in np.ndenumerate(m):
        ax.text(j, c, f"{v:.0f}", ha="center", va="center", color="white" if v > 50 else "#222", fontsize=8)
    ax.set_xticks(range(len(keep)), [ep[i] for i in keep])
    ax.set_yticks(range(7), [f"{n} ({k})" for n, k in zip(CLASSES, counts)])
    ax.set(xlabel="training epoch", title="Linear DDPM, 2k images: % memorized per class (pixel L2)")
    ax.grid(False)
    return fig


def r2_samples():
    epochs = [250, 1000, 2000, 3000, 4000]
    idx = json.load(open("configs/subset_2k_seed42.json"))["indices"]
    train = np.load("data/dermamnist_corrected_28.npz")["train_images"][idx]
    last = np.load("results/linear_2k/samples_ep4000.npz")["images"]
    t = torch.from_numpy(train.reshape(len(train), -1)).float()
    d, nn = torch.cdist(torch.from_numpy(last.reshape(len(last), -1)).float(), t).topk(2, largest=False)
    copied = (d[:, 0] / d[:, 1] < 1 / 3).numpy()
    cols = [c * 100 + int(np.argmax(copied[c * 100:(c + 1) * 100])) for c in range(7)]

    imgs = [np.load(f"results/linear_2k/samples_ep{e}.npz")["images"][cols] for e in epochs]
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
        axes[r, 0].set_ylabel("nearest train" if r == len(epochs) else f"ep {epochs[r]}", rotation=0, ha="right", va="center")
    fig.suptitle("Same starting noise across checkpoints, drifting into a training copy")
    return fig


def schedules():
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
    runs = [("pos_control_70", "linear", BLUE), ("pc70_cosine", "cosine", ORANGE), ("pc70_gap", "linear, skip t=100–350", AQUA)]
    for ax, (tag, title) in zip(axes, [("", "pixel L2"), ("_demean", "colour-invariant L2")]):
        for run, label, c in runs:
            ep, rows = read(run, tag)
            ax.plot(ep, [100 * float(r["mem_ratio"]) for r in rows], "-o", color=c, label=label)
        ax.set(title=title, xlabel="training epoch", ylim=(0, 100))
    axes[0].set_ylabel("samples memorized (%)")
    axes[0].legend(loc="upper left")
    fig.suptitle("70-image positive control: noise schedule comparison")
    return fig


os.makedirs(OUT, exist_ok=True)
for name, make in [("r2_memorization", r2_curves), ("r2_per_class", r2_per_class),
                   ("r2_samples_over_training", r2_samples), ("pc70_schedules", schedules)]:
    fig = make()
    fig.tight_layout()
    fig.savefig(f"{OUT}/{name}.png", dpi=200)
    print(f"saved {OUT}/{name}.png")
