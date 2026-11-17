import argparse
import json
import os

import matplotlib.pyplot as plt
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("runs", nargs="+")
p.add_argument("--out", default="results/loss.png")
args = p.parse_args()

fig, ax = plt.subplots(figsize=(7, 4))
for run in args.runs:
    cfg = json.load(open(os.path.join(run, "config.json")))
    log = np.genfromtxt(os.path.join(run, "log.csv"), delimiter=",", names=True)
    _, keep = np.unique(log["epoch"][::-1], return_index=True)
    log = log[::-1][keep]
    k = min(50, len(log))
    smooth = np.convolve(log["loss"], np.ones(k) / k, mode="valid")
    ax.plot(log["step"], log["loss"], alpha=0.25)
    ax.plot(log["step"][k - 1:], smooth, color=ax.lines[-1].get_color(), label=os.path.basename(run.rstrip("/")))
    for e in map(int, cfg["ckpt_epochs"].split(",")):
        if e <= log["epoch"][-1]:
            ax.axvline(e * cfg["steps_per_epoch"], color="gray", lw=0.5, ls=":")

ax.set(xlabel="optimizer step", ylabel="training loss (epoch mean)", yscale="log")
top = ax.secondary_xaxis("top", functions=(lambda s: s / cfg["steps_per_epoch"], lambda e: e * cfg["steps_per_epoch"]))
top.set_xlabel("epoch")
ax.legend()
os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
fig.tight_layout()
fig.savefig(args.out, dpi=150)
print(f"saved {args.out}")
