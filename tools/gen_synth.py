"""Generate the synthetic set for C3/C4 and flag memorized images with both metrics.

Author: Varun Chandra.

Per-class counts are exactly what C2 added as duplicates -- each class filled to 1,000,
mel and nv untouched because they already exceed it:

    akiec 727   bcc 552   bkl 56   df 898   mel 0   nv 0   vasc 882   = 3,115 images

so C3 (real + synthetic) and C2 (real + duplicates) have identical training-set sizes and
identical per-class balance. The only difference is whether the added images are copies of
real ones or generated.

Sampling reproduces diffusion/sample.py exactly -- same make_model/make_scheduler from the
checkpoint's own config, same 1,000 denoising steps, same CPU generator seeded at 0, same
batch size 350 -- but with per-class counts instead of a uniform n_per_class, which her
script does not expose. Her file is not modified.

Images and labels go to .npy before anything is derived from them. Then each image is
scored against the same 2,000-image training subset under both metrics:

  pixel          x/255, flattened                      (Cady's original)
  colour-inv.    x/255, per-image per-channel mean removed, flattened   (her --demean)

`--verify RUN_DIR` checks this module's metric arithmetic against the aggregate numbers her
ratio.py wrote for an already-scored run, so the per-sample flags here are known to come
from the same computation as her published ratios.
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "diffusion"))
from common import NUM_CLASSES, make_model, make_scheduler, save_grid, to_uint8  # noqa: E402

THRESHOLD = 1 / 3
C2_COUNTS = [727, 552, 56, 898, 0, 0, 882]
NAMES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]


def feats(images, demean):
    """Byte-for-byte the arithmetic in Cady's ratio.py feats()."""
    x = torch.from_numpy(images).float().div(255).flatten(1, 2)
    if demean:
        x = x - x.mean(1, keepdim=True)
    return x.flatten(1)


def score(images, train, demean):
    d, nn = torch.cdist(feats(images, demean), feats(train, demean)).topk(2, largest=False)
    r = (d[:, 0] / d[:, 1]).numpy()
    return r, d[:, 0].numpy(), d[:, 1].numpy(), nn[:, 0].numpy()


p = argparse.ArgumentParser()
p.add_argument("--ckpt")
p.add_argument("--out")
p.add_argument("--counts", default=",".join(map(str, C2_COUNTS)))
p.add_argument("--subset", default=str(REPO / "configs/subset_2k_seed42.json"))
p.add_argument("--npz", default=str(REPO / "data/dermamnist_corrected_28.npz"))
p.add_argument("--bs", type=int, default=350)
p.add_argument("--steps", type=int, default=1000)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--gamma", type=float, default=1.0,
               help="scale the sampling noise std inside the sigma band (0.34, 1.595]; "
                    "1.0 is the ordinary sampler")
p.add_argument("--verify", help="run dir with memorization[_demean].csv to check metric code")
args = p.parse_args()

idx = np.array(json.load(open(args.subset))["indices"])
train = np.load(args.npz)["train_images"][idx]

# ---- metric self-check against her published aggregates -------------------------------
if args.verify:
    RUN = Path(args.verify)
    ok = True
    for demean, tag in ((False, ""), (True, "_demean")):
        ref = {int(r["epoch"]): float(r["mem_ratio"])
               for r in csv.DictReader(open(RUN / f"memorization{tag}.csv"))}
        for f in sorted(RUN.glob("samples_ep*.npz"), key=lambda q: int(q.stem.split("ep")[-1])):
            s = np.load(f)
            r, _, _, _ = score(s["images"], train, demean)
            mine, theirs = float((r < THRESHOLD).mean()), ref[int(s["epoch"])]
            if abs(mine - theirs) > 1e-9:
                print(f"  MISMATCH {tag or '_pixel'} ep{int(s['epoch'])}: "
                      f"mine {mine:.6f} hers {theirs:.6f}")
                ok = False
        print(f"  {tag or '_pixel':<8} all epochs match her ratio.py: {ok}")
    sys.exit(0 if ok else 1)

# ---- generate -------------------------------------------------------------------------
counts = [int(c) for c in args.counts.split(",")]
assert len(counts) == NUM_CLASSES
OUT = Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)

def _pick_device():
    """CUDA, else Apple MPS, else CPU.

    MPS matters because this script is handed to teammates on Macs. Note that MPS and CUDA
    do not agree bit-for-bit, and the differences compound over 1,000 denoising steps, so a
    set generated on MPS will NOT match the CUDA sets in synthetic_data/synthetic_sets/. Use it for its own
    downstream runs, not for comparison against ours.
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


device = _pick_device()
print(f"[gen_synth] device: {device}", flush=True)
ckpt = torch.load(args.ckpt, map_location=device)
cfg = ckpt["config"]
model = make_model(cfg["base"]).to(device).eval()
model.load_state_dict(ckpt["model"])
sched = make_scheduler(cfg["schedule"], gamma=args.gamma)
sched.set_timesteps(args.steps)
print(f"ckpt {args.ckpt}\n  epoch {ckpt['epoch']} base {cfg['base']} schedule {cfg['schedule']}")
print(f"  counts {dict(zip(NAMES, counts))}  total {sum(counts)}", flush=True)

labels = np.repeat(np.arange(NUM_CLASSES), counts)
gen = torch.Generator().manual_seed(args.seed)
out, t0 = [], time.time()
with torch.no_grad():
    for i, y in enumerate(torch.from_numpy(labels).split(args.bs)):
        y = y.to(device)
        x = torch.randn(len(y), 3, 32, 32, generator=gen).to(device)
        for t in sched.timesteps:
            x = sched.step(model(x, t.to(device), class_labels=y).sample, t, x,
                           generator=gen).prev_sample
        out.append(to_uint8(x))
        print(f"  batch {i + 1}: {sum(len(o) for o in out)}/{len(labels)} "
              f"({time.time() - t0:.0f}s)", flush=True)
images = np.concatenate(out)
seconds = time.time() - t0

# ---- raw arrays to disk BEFORE anything is derived from them --------------------------
np.save(OUT / "images.npy", images)
np.save(OUT / "labels.npy", labels)
print(f"saved images.npy {images.shape} and labels.npy in {seconds:.0f}s", flush=True)

# ---- flag with both metrics -----------------------------------------------------------
summary = {"ckpt": args.ckpt, "gamma": args.gamma, "epoch": int(ckpt["epoch"]), "base": cfg["base"],
           "schedule": cfg["schedule"], "steps": args.steps, "seed": args.seed,
           "bs": args.bs, "seconds": seconds, "counts": counts, "n": len(images)}
for demean, tag in ((False, "pixel"), (True, "color")):
    r, d1, d2, nn = score(images, train, demean)
    flag = r < THRESHOLD
    np.save(OUT / f"d1_{tag}.npy", d1)
    np.save(OUT / f"d2_{tag}.npy", d2)
    np.save(OUT / f"nn_index_{tag}.npy", nn)
    np.save(OUT / f"flag_{tag}.npy", flag)
    per = [int(flag[labels == c].sum()) for c in range(NUM_CLASSES)]
    summary[f"flagged_{tag}"] = int(flag.sum())
    summary[f"flagged_{tag}_per_class"] = per
    summary[f"ratio_{tag}"] = float(flag.mean())
    print(f"  {tag:<6} flagged {flag.sum():>5}/{len(flag)} = {flag.mean():.4f}   per class " +
          "  ".join(f"{NAMES[c]} {per[c]}" for c in range(NUM_CLASSES)), flush=True)

json.dump(summary, open(OUT / "summary.json", "w"), indent=1)
save_grid(images, labels, str(OUT / "grid.png"))
print(f"wrote {OUT}/summary.json and grid.png")
