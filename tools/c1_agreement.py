"""Classify every scored checkpoint's samples with the C1 classifier.

Author: Varun Chandra.

For each `samples_ep*.npz` in a run folder, the C1 seed-42 selected model (real-only
ResNet-18, DermaMNIST-C, 28x28) is run over the 700 generated images and we report the
fraction classified as the class they were *conditioned on* -- overall and per class. The
same classifier is run over real test images as the reference ceiling.

Predictions are written to .npy before any figure is derived from them.

Preprocessing is identical to C1's training transform (x/255, then (x-0.5)/0.5), which is
also identical to what the DDPM samples were produced in, so no rescaling mismatch can
creep in between the two halves of the pipeline.

Runs on CPU by default: 700 28x28 images through a ResNet-18 is trivial, and both GPUs are
busy with the gap and cosine runs.

A note on the output file. Cady's memorization/ratio.py owns `memorization.csv` and
rewrites it in full every time a new checkpoint is scored, so a column added there would be
silently dropped the next time a scorer fires. This writes `memorization_with_c1.csv`
instead -- same rows, with `c1_agreement` inserted directly after `mem_ratio`, plus
per-class agreement columns -- and leaves her file untouched.

  python tools/c1_agreement.py RUN_DIR [RUN_DIR ...]
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch

C1 = Path("/data_new/vchandr2/genai-final-project-c1")
sys.path.insert(0, str(C1 / "classification"))
from models_cifar_resnet import ResNet18  # noqa: E402

NUM_CLASSES = 7
NAMES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]

p = argparse.ArgumentParser()
p.add_argument("runs", nargs="+")
p.add_argument("--ckpt", default=str(C1 / "runs/c1_resnet18/seed42/best_model.pth"))
p.add_argument("--npz", default="/data_new/vchandr2/genai-final-project/data/dermamnist_corrected_28.npz")
p.add_argument("--n_real", type=int, default=700)
p.add_argument("--device", default="cpu")
args = p.parse_args()

dev = torch.device(args.device)
model = ResNet18(in_channels=3, num_classes=NUM_CLASSES).to(dev).eval()
sd = torch.load(args.ckpt, map_location=dev)
model.load_state_dict(sd["net"])
print(f"C1 classifier: {args.ckpt}")
print(f"  selected epoch {sd['epoch']}, val AUC {sd['val_auc']:.5f}, seed {sd['seed']}\n")


def prep(images_hwc):
    """Exactly C1's transform: ToTensor() then Normalize(mean=[.5], std=[.5])."""
    x = torch.from_numpy(images_hwc).permute(0, 3, 1, 2).float() / 255
    return (x - 0.5) / 0.5


@torch.no_grad()
def predict(images_hwc):
    x = prep(images_hwc).to(dev)
    out = [model(x[i:i + 256]) for i in range(0, len(x), 256)]
    logits = torch.cat(out)
    return logits.argmax(1).cpu().numpy(), logits.cpu().numpy()


def agreement(pred, intended):
    overall = float((pred == intended).mean())
    per = [float((pred[intended == c] == c).mean()) if (intended == c).any() else float("nan")
           for c in range(NUM_CLASSES)]
    return overall, per


# ---- real-data reference -------------------------------------------------------------
d = np.load(args.npz)
xte, yte = d["test_images"], d["test_labels"][:, 0]
rng = np.random.default_rng(0)
pick = rng.choice(len(xte), size=min(args.n_real, len(xte)), replace=False)
pred_real, _ = predict(xte[pick])
pred_all, _ = predict(xte)
real_overall, _ = agreement(pred_real, yte[pick])
_, real_per = agreement(pred_all, yte)          # per class over ALL test images of that class
real_balanced = float(np.nanmean(real_per))
print(f"REAL TEST REFERENCE  ({len(pick)} random test images, seed 0)")
print(f"  overall (natural class mix) : {real_overall:.4f}")
print(f"  balanced over classes       : {real_balanced:.4f}   <- comparable to the samples' "
      f"class-balanced overall")
print("  per class (all test images of each class): " +
      "  ".join(f"{NAMES[c]} {real_per[c]:.3f}" for c in range(NUM_CLASSES)))
print(f"  test images per class: {np.bincount(yte, minlength=NUM_CLASSES).tolist()}\n")

# ---- each run -------------------------------------------------------------------------
for run in args.runs:
    RUN = Path(run)
    files = sorted(RUN.glob("samples_ep*.npz"), key=lambda f: int(f.stem.split("ep")[-1]))
    if not files:
        print(f"{RUN}: no samples yet\n")
        continue
    mem, memc = {}, {}
    mcsv = RUN / "memorization.csv"
    if mcsv.exists():
        mem = {int(r["epoch"]): r for r in csv.DictReader(open(mcsv))}
    dcsv = RUN / "memorization_demean.csv"          # Cady's colour-invariant metric
    if dcsv.exists():
        memc = {int(r["epoch"]): r for r in csv.DictReader(open(dcsv))}

    rows = []
    print(f"=== {RUN.name} ===")
    print(f"{'epoch':>6} {'mem_px':>8} {'mem_col':>8} {'c1_agree':>9}")
    for f in files:
        s = np.load(f)
        ep = int(s["epoch"])
        pred, logits = predict(s["images"])
        # raw arrays to disk BEFORE anything is derived from them
        stem = f.with_suffix("")
        np.save(f"{stem}_c1_pred.npy", pred)
        np.save(f"{stem}_c1_logits.npy", logits)
        ov, per = agreement(pred, s["labels"])
        m = mem.get(ep, {})
        rows.append({"file": f.name, "epoch": ep, "n": len(pred),
                     "mem_ratio": m.get("mem_ratio", ""),
                     "mem_ratio_color": memc.get(ep, {}).get("mem_ratio", ""),
                     "c1_agreement": f"{ov:.6f}",
                     "copied_train_images": m.get("copied_train_images", ""),
                     "mean_d1": m.get("mean_d1", ""),
                     **{f"mem_c{c}": m.get(f"mem_c{c}", "") for c in range(NUM_CLASSES)},
                     **{f"memcol_c{c}": memc.get(ep, {}).get(f"mem_c{c}", "")
                        for c in range(NUM_CLASSES)},
                     **{f"agr_c{c}": f"{per[c]:.6f}" for c in range(NUM_CLASSES)}})
        f2 = lambda v: f"{float(v):.4f}" if v else "    -   "
        print(f"{ep:>6} {f2(m.get('mem_ratio','')):>8} "
              f"{f2(memc.get(ep, {}).get('mem_ratio','')):>8} {ov:>9.4f}")

    out = RUN / "memorization_with_c1.csv"
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out}\n")
