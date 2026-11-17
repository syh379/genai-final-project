import argparse
import csv
import os

import matplotlib.pyplot as plt

p = argparse.ArgumentParser()
p.add_argument("runs", nargs="+", help="label=run_dir containing memorization[_demean].csv")
p.add_argument("--out", default="results/memorization_compare.png")
args = p.parse_args()

metrics = {"": "pixel L2", "_demean": "colour-invariant L2 (per-image mean removed)"}
fig, axes = plt.subplots(1, len(metrics), figsize=(11, 4), sharey=True)
for ax, (tag, title) in zip(axes, metrics.items()):
    print(title)
    for i, run in enumerate(args.runs):
        label, d = run.split("=", 1)
        rows = list(csv.DictReader(open(os.path.join(d, f"memorization{tag}.csv"))))
        ep = [int(r["epoch"]) for r in rows]
        mem = [float(r["mem_ratio"]) for r in rows]
        ax.plot(ep, mem, "-o", label=label)
        if i == 0:
            print(f"  {'run':<10}" + "".join(f"{'ep' + str(e):>9}" for e in ep))
        print(f"  {label:<10}" + "".join(f"{m:>9.3f}" for m in mem))
    ax.set(title=title, xlabel="training epoch", ylim=(0, 1))
axes[0].set_ylabel("memorization ratio (d1/d2 < 1/3)")
axes[0].legend()
os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
fig.tight_layout()
fig.savefig(args.out, dpi=150)
print(f"saved {args.out}")
