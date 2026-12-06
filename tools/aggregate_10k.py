"""Build the epoch x {Gu@10k, ours@10k, ours@700} table from the rescore outputs.

Author: Varun Chandra.

For each epoch directory under runs/edm_cifar2k/rescore10k/:
  * reads Gu's knn npz (written by his calc_knn) and computes his ratio, d1/d2 < 1/3;
  * recomputes d1/d2 ourselves on the SAME images with our ratio.py's arithmetic, pixel
    and demean, and writes both distance arrays to .npy;
  * pulls the existing 700-sample numbers from the untouched memorization*.csv.

Nothing in the 700-sample results is modified.
"""
import csv
import json
from pathlib import Path

import numpy as np
import torch

R = Path("/data_new/vchandr2/genai-final-project-edm/runs/edm_cifar2k")
REF_NPZ = Path("/data_new/vchandr2/genai-final-project-edm/data/cifar10_2k.npz")
THR = 1 / 3


def feats(x, demean):
    """Our ratio.py's arithmetic, verbatim."""
    t = torch.from_numpy(x).float().div(255).flatten(1, 2)
    if demean:
        t = t - t.mean(1, keepdim=True)
    return t.flatten(1)


train = np.load(REF_NPZ)["train_images"]
old_px = {int(r["epoch"]): float(r["mem_ratio"])
          for r in csv.DictReader(open(R / "memorization.csv"))}
old_dm = {int(r["epoch"]): float(r["mem_ratio"])
          for r in csv.DictReader(open(R / "memorization_demean.csv"))}

rows = []
for d in sorted((R / "rescore10k").glob("ep*"), key=lambda p: int(p.name[2:])):
    if not (d / "done.marker").exists():
        continue
    ep = int(d.name[2:])
    s = np.load(d / "samples.npz")
    imgs = s["images"]

    # Gu's own distances, from his calc_knn output
    g = np.load(d / "gu_knn.npz")
    gd = g["knn_distance"]
    gu_ratio = float((gd[:, 0] / gd[:, 1] < THR).mean())
    np.save(d / "gu_d1.npy", gd[:, 0]); np.save(d / "gu_d2.npy", gd[:, 1])

    # ours, same images
    ours = {}
    for demean, tag in ((False, "pixel"), (True, "demean")):
        dist, _ = torch.cdist(feats(imgs, demean), feats(train, demean)).topk(2, largest=False)
        d1, d2 = dist[:, 0].numpy(), dist[:, 1].numpy()
        np.save(d / f"ours_{tag}_d1.npy", d1); np.save(d / f"ours_{tag}_d2.npy", d2)
        ours[tag] = float((d1 / d2 < THR).mean())

    # nearest 700-sample epoch label (they differ by rounding: 101 vs 100 etc.)
    near = min(old_px, key=lambda e: abs(e - ep))
    rows.append(dict(epoch=ep, n=len(imgs), gu_10k=gu_ratio, ours_px_10k=ours["pixel"],
                     ours_dm_10k=ours["demean"], ours_px_700=old_px[near],
                     ours_dm_700=old_dm[near], label_700=near,
                     gu_mean_d1=float(gd[:, 0].mean()),
                     ours_mean_d1=float(np.load(d / "ours_pixel_d1.npy").mean())))

hdr = f"{'epoch':>6}{'Gu@10k':>9}{'ours px@10k':>13}{'ours dm@10k':>13}{'ours px@700':>13}{'ours dm@700':>13}"
print(hdr); print("-" * len(hdr))
for r in rows:
    print(f"{r['epoch']:>6}{r['gu_10k']:>9.4f}{r['ours_px_10k']:>13.4f}"
          f"{r['ours_dm_10k']:>13.4f}{r['ours_px_700']:>13.4f}{r['ours_dm_700']:>13.4f}")
print()
print(f"{'epoch':>6}{'Gu mean d1':>12}{'ours mean d1':>14}{'ratio':>8}")
for r in rows:
    print(f"{r['epoch']:>6}{r['gu_mean_d1']:>12.4f}{r['ours_mean_d1']:>14.4f}"
          f"{r['gu_mean_d1']/max(r['ours_mean_d1'],1e-9):>8.2f}")
json.dump(rows, open(R / "rescore10k_summary.json", "w"), indent=1)
with open(R / "rescore10k.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print(f"\nwrote {R}/rescore10k.csv and rescore10k_summary.json")
