"""C1: real-only ResNet-18 baseline on DermaMNIST-C at 28x28.

Author: Varun Chandra.

Replicates the benchmark recipe from Abhishek, Jain & Hamarneh, "Investigating the Quality
of DermaMNIST and Fitzpatrick17k Dermatological Image Datasets", Nature Scientific Data
(2025), doi:10.1038/s41597-025-04382-5, as implemented in
kakumarabhishek/Corrected-Skin-Image-Datasets @ DermaMNIST/DermaMNIST_Training/.

Recipe, read off their train_and_eval_pytorch_corrected.py and run_28.sh and confirmed
against the paper's Methods:

  architecture   CIFAR-style ResNet-18 (3x3 stride-1 stem, no max-pool), trained FROM
                 SCRATCH -- their 28x28 path never loads pretrained weights
  input          28x28 RGB, ToTensor() then Normalize(mean=[.5], std=[.5]), i.e. x/255
                 then (x-0.5)/0.5 -> [-1, 1]. No augmentation of any kind.
  loss           CrossEntropyLoss
  optimizer      Adam, lr 1e-3
  schedule       MultiStepLR, gamma 0.1, milestones [0.5*E, 0.75*E] = [50, 75] at E=100
  epochs         100
  batch size     128
  selection      the epoch with the best VALIDATION AUC; final numbers from that model
  AUC            one-vs-rest, averaged over the 7 classes (their getAUC multi-class branch)
  ACC            accuracy_score(y_true, argmax(y_score)) (their getACC multi-class branch)

Deviations from their script, none of which can change a reported number:

  * Their script has no seed at all. We set one (torch/numpy/random) because the point of
    this run is a mean +/- std over 3 seeds.
  * Data is loaded from the Zenodo .npz straight into GPU tensors and shuffled with
    torch.randperm, instead of going through medmnist's DataClass and a DataLoader. The
    arithmetic is identical, the batch size and per-epoch reshuffling are identical, and
    the dataset is 8,215 28x28 images, so there is nothing for worker processes to hide.
  * They evaluate train/val/test every epoch and log all three; we evaluate val every
    epoch (needed for selection) and run train/val/test once at the end on the selected
    model. Their reported numbers also come from that final pass over the best model, so
    this only drops logging.

Test logits and labels are written to .npy before any metric is computed from them.
"""
import argparse
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             recall_score, roc_auc_score)

from models_cifar_resnet import ResNet18

NUM_CLASSES = 7
CLASS_NAMES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]

p = argparse.ArgumentParser()
p.add_argument("--npz", default="data/dermamnist_corrected_28.npz")
p.add_argument("--out", required=True)
p.add_argument("--seed", type=int, required=True)
p.add_argument("--epochs", type=int, default=100)
p.add_argument("--bs", type=int, default=128)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--gamma", type=float, default=0.1)
p.add_argument("--synth_images", help="C3/C4: .npy of generated images (N,28,28,3) uint8")
p.add_argument("--synth_labels", help="C3/C4: .npy of their intended class labels")
p.add_argument("--synth_drop_flag",
               help="C4: .npy bool mask over the synthetic set; True rows are dropped "
                    "and NOT replaced")
p.add_argument("--target_per_class", type=int, default=0,
               help="C2: duplicate real images so each class has at least this many. "
                    "0 = off, which is C1.")
p.add_argument("--subset", help="json with 'indices' into the train split; train on those only")
args = p.parse_args()

os.makedirs(args.out, exist_ok=True)
random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)
torch.cuda.manual_seed_all(args.seed)
device = torch.device("cuda" if torch.cuda.is_available()
                      else "mps" if torch.backends.mps.is_available() else "cpu")


def load(split, d):
    x = torch.from_numpy(d[f"{split}_images"]).permute(0, 3, 1, 2).float() / 255
    x = (x - 0.5) / 0.5                      # Normalize(mean=[.5], std=[.5])
    y = torch.from_numpy(d[f"{split}_labels"][:, 0]).long()
    return x.to(device), y.to(device)


d = np.load(args.npz)
xtr, ytr = load("train", d)
if args.subset:
    keep = torch.tensor(json.load(open(args.subset))["indices"], device=device)
    xtr, ytr = xtr[keep], ytr[keep]
xva, yva = load("val", d)
xte, yte = load("test", d)
print(f"train {tuple(xtr.shape)} val {tuple(xva.shape)} test {tuple(xte.shape)}", flush=True)
counts_before = torch.bincount(ytr, minlength=NUM_CLASSES).tolist()
print(f"train class counts BEFORE {counts_before}  (n={len(ytr)})", flush=True)

if args.target_per_class > 0:
    # C2: raise every under-represented class to target_per_class by repeating its own
    # images in index order. Exact duplicates, no augmentation. Classes already at or
    # above the target are left untouched. Deterministic, so the only seed-dependence
    # is the shuffling, exactly as in C1.
    parts = []
    for c in range(NUM_CLASSES):
        ci = (ytr == c).nonzero(as_tuple=True)[0]
        need = max(args.target_per_class, len(ci))
        reps = -(-need // len(ci))                 # ceil division
        parts.append(ci.repeat(reps)[:need])
    sel = torch.cat(parts)
    xtr, ytr = xtr[sel], ytr[sel]
    counts_after = torch.bincount(ytr, minlength=NUM_CLASSES).tolist()
    print(f"train class counts AFTER  {counts_after}  (n={len(ytr)})", flush=True)
    print(f"oversampling factor per class "
          f"{[round(a / b, 2) for a, b in zip(counts_after, counts_before)]}", flush=True)
else:
    print(f"train class counts AFTER  {counts_before}  (n={len(ytr)})  [no oversampling]",
          flush=True)

if args.synth_images:
    si = np.load(args.synth_images)
    sl = np.load(args.synth_labels)
    assert len(si) == len(sl), "synthetic images and labels disagree in length"
    kept = np.ones(len(si), dtype=bool)
    if args.synth_drop_flag:
        flag = np.load(args.synth_drop_flag)
        assert len(flag) == len(si), "drop flag does not match the synthetic set"
        kept = ~flag.astype(bool)
        print(f"synthetic drop flag: {int(flag.sum())} of {len(si)} flagged and dropped, "
              f"not replaced", flush=True)
    si, sl = si[kept], sl[kept]
    syn_counts = np.bincount(sl, minlength=NUM_CLASSES).tolist()
    print(f"synthetic kept per class {syn_counts}  (n={len(sl)})", flush=True)
    xs = torch.from_numpy(si).permute(0, 3, 1, 2).float() / 255
    xs = ((xs - 0.5) / 0.5).to(device)
    ys = torch.from_numpy(sl).long().to(device)
    xtr = torch.cat([xtr, xs])
    ytr = torch.cat([ytr, ys])
    final = torch.bincount(ytr, minlength=NUM_CLASSES).tolist()
    print(f"train class counts WITH SYNTH {final}  (n={len(ytr)})", flush=True)

n = len(xtr)

model = ResNet18(in_channels=3, num_classes=NUM_CLASSES).to(device)
criterion = nn.CrossEntropyLoss()
opt = torch.optim.Adam(model.parameters(), lr=args.lr)
milestones = [int(0.5 * args.epochs), int(0.75 * args.epochs)]
sched = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=milestones, gamma=args.gamma)
print(f"params {sum(q.numel() for q in model.parameters()):,} | milestones {milestones}", flush=True)


@torch.no_grad()
def logits_for(x):
    model.eval()
    out = []
    for i in range(0, len(x), 512):
        out.append(model(x[i:i + 512]))
    return torch.cat(out)


def their_auc(y_true, y_score):
    """One-vs-rest AUC averaged over classes -- their getAUC, multi-class branch."""
    auc = 0.0
    for i in range(y_score.shape[1]):
        auc += roc_auc_score((y_true == i).astype(float), y_score[:, i])
    return auc / y_score.shape[1]


t0 = time.time()
best_auc, best_epoch, best_state = -1.0, -1, None
log = open(os.path.join(args.out, "log.csv"), "w", buffering=1)
log.write("epoch,train_loss,val_auc,val_acc,lr,elapsed_s\n")

for epoch in range(args.epochs):
    model.train()
    total = 0.0
    for idx in torch.randperm(n, device=device).split(args.bs):
        opt.zero_grad()
        loss = criterion(model(xtr[idx]), ytr[idx])
        loss.backward()
        opt.step()
        total += loss.item() * len(idx)
    sched.step()

    vs = torch.softmax(logits_for(xva), dim=1).cpu().numpy()
    yv = yva.cpu().numpy()
    va, vacc = their_auc(yv, vs), accuracy_score(yv, vs.argmax(1))
    log.write(f"{epoch},{total / n:.5f},{va:.5f},{vacc:.5f},"
              f"{opt.param_groups[0]['lr']:.2e},{time.time() - t0:.1f}\n")
    if va > best_auc:
        best_auc, best_epoch = va, epoch
        best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    if (epoch + 1) % 10 == 0:
        print(f"epoch {epoch + 1} step {epoch + 1} loss {total / n:.4f} "
              f"val_auc {va:.4f} val_acc {vacc:.4f} best@{best_epoch}", flush=True)

train_seconds = time.time() - t0
print(f"selected epoch {best_epoch} with val AUC {best_auc:.5f} "
      f"after {train_seconds:.0f}s", flush=True)
model.load_state_dict(best_state)
torch.save({"net": best_state, "epoch": best_epoch, "val_auc": best_auc, "seed": args.seed},
           os.path.join(args.out, "best_model.pth"))

# --- raw arrays to disk BEFORE any metric is derived from them -------------------------
te_logits = logits_for(xte).cpu().numpy()
va_logits = logits_for(xva).cpu().numpy()
np.save(os.path.join(args.out, "test_logits.npy"), te_logits)
np.save(os.path.join(args.out, "test_labels.npy"), yte.cpu().numpy())
np.save(os.path.join(args.out, "val_logits.npy"), va_logits)
np.save(os.path.join(args.out, "val_labels.npy"), yva.cpu().numpy())
print("saved test_logits.npy test_labels.npy val_logits.npy val_labels.npy", flush=True)


def metrics(logits, y):
    s = torch.softmax(torch.from_numpy(logits), dim=1).numpy()
    pred = s.argmax(1)
    return {
        "acc": float(accuracy_score(y, pred)),
        "auc": float(their_auc(y, s)),
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "balanced_acc": float(balanced_accuracy_score(y, pred)),
        "recall_per_class": [float(v) for v in recall_score(y, pred, average=None,
                                                            labels=list(range(NUM_CLASSES)),
                                                            zero_division=0)],
    }


res = {
    "seed": args.seed, "best_epoch": best_epoch, "best_val_auc": best_auc,
    "train_seconds": train_seconds, "device": torch.cuda.get_device_name(device) if device.type == "cuda" else device.type,
    "epochs": args.epochs, "bs": args.bs, "lr": args.lr, "milestones": milestones,
    "target_per_class": args.target_per_class, "n_train": int(n),
    "synth_images": args.synth_images, "synth_drop_flag": args.synth_drop_flag,
    "synth_kept_per_class": (np.bincount(np.load(args.synth_labels)[
        ~np.load(args.synth_drop_flag).astype(bool)] if args.synth_drop_flag
        else np.load(args.synth_labels), minlength=NUM_CLASSES).tolist()
        if args.synth_images else None),
    "val": metrics(va_logits, yva.cpu().numpy()),
    "test": metrics(te_logits, yte.cpu().numpy()),
}
json.dump(res, open(os.path.join(args.out, "results.json"), "w"), indent=1)
print(json.dumps(res, indent=1), flush=True)
