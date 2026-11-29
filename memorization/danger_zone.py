# the two quantities we want to measure to find our "ideal" noise band to avoid are shell coverage and posterior concentration

# when we are high in both values, we are in potential danger zone for memorization based on Dodson

# coverage: at a given noise level, how well does the training dataset cover the space occupied by noisy data?
# posterior concentration: given a noisy image, how strongly does the posterior distribution favor one particular training image over all the others?

import argparse
import csv
import json
import math
import os
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


def data_prep(img):
    # load the image from our training set, flatten it 
    return torch.from_numpy(img).float().div(127.5).sub(1).flatten(1)


def select_query_imgs(all_imgs, subset=None):
    # select a subset of query images
    query_idx = torch.randperm(len(all_imgs))[:subset]
    query_imgs = all_imgs[query_idx]
    return query_imgs


def posterior_concentration(training_imgs, query_imgs, noise_level):

    # generate noisy training images given a noise level using dodson's convention
    noised_query_imgs = query_imgs + torch.randn_like(query_imgs) * noise_level

    # for every noisy query image, calculate its distance to every clean training image, including itself
    distances = torch.cdist(noised_query_imgs, training_imgs) # this will become a grid of distances with dimension subset x len(training_imgs)

    # convert distances to posterior weights by taking the softmax over each row, the definition is in dodson equation 3
    softmax_distances = torch.softmax(-distances.square() / (2 * noise_level**2), dim=1)

    # for each noisy query, take the largest posterior weight and average the max weights across all queries (essentially we want to see how much the noisy img is strongly gravitated towards one image than the others)
    posterior_concentration = torch.mean(torch.max(softmax_distances, dim=1).values)

    return posterior_concentration


def shell_coverage(training_imgs, heldout_imgs, noise_level, thickness=5):
    # calculate the shell boundaries using dodson et al.'s lemma 4.5, thickness=5 is dodson's default
    # the probability of a gaussian noisy observation being within this shell is at least 1 - 2e^(-thickness)
    img_dimension = training_imgs.shape[-1]
    r_in = noise_level * math.sqrt(img_dimension - 2 * math.sqrt(thickness * img_dimension))
    r_out = noise_level * math.sqrt(img_dimension + 2 * math.sqrt(thickness * img_dimension) + 2 * thickness)

    # generate some noisy held out images
    noised_heldout_imgs = heldout_imgs + torch.randn_like(heldout_imgs) * noise_level

    distances = torch.cdist(noised_heldout_imgs, training_imgs) # this will become a grid of distances with dimension len(heldout_imgs) x len(training_imgs)

    # determine whether each query is covered in the shell defined above, get a boolean matrix
    distances_in_shell = (distances >= r_in) & (distances <= r_out)

    # for each heldout img, we only care if it falls in one of the shells, then average across all queries
    shell_coverage = torch.mean(torch.any(distances_in_shell, dim=1).float())

    return shell_coverage


def danger_zone(training_imgs, heldout_imgs, noise_levels):
    # the interesting idea is that since our DDPM is class conditional, it might be useful to investigate the danger zone for each subclass to see what to avoid!

    # select fixed subset for query images and heldout images
    query_subset = select_query_imgs(training_imgs)
    heldout_subset = select_query_imgs(heldout_imgs)

    # for each noise level, calculate posterior concentration and shell coverage and return two curves to see the range where they are both high
    posteriors = []
    coverages = []
    for noise in noise_levels:
        posteriors.append(posterior_concentration(training_imgs, query_subset, noise).item())
        coverages.append(shell_coverage(training_imgs, heldout_subset, noise).item())

    # plot the two curves
    return posteriors, coverages


### BELOW ARE PLOTTING AND EXPERIMENT RUNNING CODE

CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
OURS, DODSON = (0.34, 1.595), (0.55, 1.3)


def band(sigmas, posteriors, coverages, tau):
    m = np.minimum(posteriors, coverages)
    above = np.flatnonzero(m >= tau)
    if not len(above):
        return math.nan, math.nan
    i, j = above[0], above[-1]
    ls = np.log(sigmas)
    lo = sigmas[i] if i == 0 else math.exp(np.interp(tau, [m[i - 1], m[i]], ls[i - 1:i + 1]))
    hi = sigmas[j] if j == len(m) - 1 else math.exp(np.interp(tau, [m[j + 1], m[j]], [ls[j + 1], ls[j]]))
    return lo, hi


def plot(sigmas, results, bands, taus, path):
    fig, axes = plt.subplots(2, 4, figsize=(12, 5.6), sharex=True, sharey=True)
    tau = taus[len(taus) // 2]
    for ax, (group, r) in zip(axes.flat, results.items()):
        for key, color, label in [("posterior", "#2a78d6", "posterior concentration"),
                                  ("coverage", "#eb6834", "shell coverage")]:
            ax.fill_between(sigmas, r[key].mean(0) - r[key].std(0), r[key].mean(0) + r[key].std(0),
                            color=color, alpha=0.2, lw=0)
            ax.plot(sigmas, r[key].mean(0), color=color, lw=1.8, label=label)
        lo, hi = bands[group][tau]
        if not math.isnan(lo):
            ax.axvspan(lo, hi, color="#8c8c8c", alpha=0.2, lw=0)
        for x in OURS:
            ax.axvline(x, color="#555", lw=1, ls="--")
        ax.set(xscale="log", title=f"{group} (n={r['n_train']} train, {r['n_heldout']} held-out)", ylim=(0, 1.02))
        ax.title.set_fontsize(9)
    for ax in axes[1]:
        ax.set_xlabel("noise level σ")
    for ax in axes[:, 0]:
        ax.set_ylabel("mean over seeds")
    h, lab = axes[0, 0].get_legend_handles_labels()
    h.append(plt.Rectangle((0, 0), 1, 1, color="#8c8c8c", alpha=0.2))
    lab.append(f"both ≥ {tau}")
    h.append(plt.Line2D([], [], color="#555", lw=1, ls="--"))
    lab.append(f"current band {OURS}")
    fig.legend(h, lab, loc="lower center", ncol=4, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path, dpi=200)


def plot_bands(bands, results, taus, path):
    groups = list(bands)
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    shades = ["#c6dbf3", "#7fb0e8", "#2a78d6"][-len(taus):]
    for i, g in enumerate(groups):
        y = len(groups) - 1 - i
        for tau, color in zip(taus, shades):
            lo, hi = bands[g][tau]
            if not math.isnan(lo):
                ax.barh(y, hi - lo, left=lo, height=0.6, color=color, lw=0, zorder=2)
    for x in OURS:
        ax.axvline(x, color="#eb6834", lw=1.5, ls="--", zorder=3)
    for x in DODSON:
        ax.axvline(x, color="#555", lw=1, ls=":", zorder=3)
    ticks = [0.3, 0.5, 1, 2, 3, 5]
    ax.set(xscale="log", xticks=ticks, xticklabels=[str(t) for t in ticks], yticks=range(len(groups)),
           yticklabels=[f"{g} (n={results[g]['n_train']})" for g in groups][::-1],
           xlabel="noise level σ", title="Where posterior concentration and shell coverage are both high")
    ax.minorticks_off()
    h = [plt.Rectangle((0, 0), 1, 1, color=c) for c in shades]
    lab = [f"both ≥ {t}" for t in taus]
    h += [plt.Line2D([], [], color="#eb6834", lw=1.5, ls="--"), plt.Line2D([], [], color="#555", lw=1, ls=":")]
    lab += [f"current band {OURS}", f"Dodson CelebA {DODSON}"]
    ax.legend(h, lab, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, frameon=False, fontsize=8)
    ax.grid(axis="y", visible=False)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path, dpi=200)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--subset", default="configs/subset_2k_seed42.json")
    p.add_argument("--npz", default="data/dermamnist_corrected_28.npz")
    p.add_argument("--out", default="results/danger_zone")
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--sigma_min", type=float, default=0.05)
    p.add_argument("--sigma_max", type=float, default=10.0)
    p.add_argument("--n_sigma", type=int, default=80)
    p.add_argument("--taus", default="0.5,0.75,0.9")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    taus = [float(x) for x in args.taus.split(",")]
    sigmas = np.geomspace(args.sigma_min, args.sigma_max, args.n_sigma)

    d = np.load(args.npz)
    images, labels = d["train_images"], d["train_labels"][:, 0]
    idx = np.array(json.load(open(args.subset))["indices"])
    heldout_idx = np.setdiff1d(np.arange(len(images)), idx)
    groups = {"all": (idx, heldout_idx)}
    for c, name in enumerate(CLASSES):
        groups[name] = (idx[labels[idx] == c], heldout_idx[labels[heldout_idx] == c])

    results, bands = {}, {}
    for group, (tr_idx, ho_idx) in groups.items():
        training_imgs, heldout_imgs = data_prep(images[tr_idx]), data_prep(images[ho_idx])
        curves = []
        for seed in range(args.seeds):
            torch.manual_seed(seed)
            random.seed(seed)
            curves.append(danger_zone(training_imgs, heldout_imgs, sigmas))
        curves = np.array(curves)
        results[group] = {"posterior": curves[:, 0], "coverage": curves[:, 1],
                          "n_train": len(tr_idx), "n_heldout": len(ho_idx)}
        bands[group] = {tau: band(sigmas, curves[:, 0].mean(0), curves[:, 1].mean(0), tau) for tau in taus}
        print(f"{group:6} n_train {len(tr_idx):5} n_heldout {len(ho_idx):5}  " + "  ".join(
            f"tau {tau}: σ {lo:.3f}-{hi:.3f}" for tau, (lo, hi) in bands[group].items()), flush=True)

    with open(os.path.join(args.out, "curves.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group", "n_train", "n_heldout", "sigma", "posterior_mean", "posterior_std",
                    "coverage_mean", "coverage_std"])
        for group, r in results.items():
            for k, s in enumerate(sigmas):
                w.writerow([group, r["n_train"], r["n_heldout"], f"{s:.5f}",
                            f"{r['posterior'][:, k].mean():.5f}", f"{r['posterior'][:, k].std():.5f}",
                            f"{r['coverage'][:, k].mean():.5f}", f"{r['coverage'][:, k].std():.5f}"])

    with open(os.path.join(args.out, "bands.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group", "n_train", "tau", "sigma_lo", "sigma_hi"])
        for group, bs in bands.items():
            for tau, (lo, hi) in bs.items():
                w.writerow([group, results[group]["n_train"], tau, f"{lo:.4f}", f"{hi:.4f}"])

    plot(sigmas, results, bands, taus, os.path.join(args.out, "curves.png"))
    plot_bands(bands, results, taus, os.path.join(args.out, "bands.png"))
    print(f"saved {args.out}/curves.csv bands.csv curves.png bands.png")
