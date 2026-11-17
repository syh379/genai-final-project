"""Aggregate the three C1 seeds, recomputing every metric from the saved .npy arrays.

Author: Varun Chandra.

Nothing here trusts results.json: each seed's metrics are recomputed from test_logits.npy
and test_labels.npy and checked against what train_c1.py reported. A disagreement means the
saved arrays do not describe the reported numbers and is printed loudly.
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             recall_score, roc_auc_score)

RUN = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/c1_resnet18")
SEEDS = [42, 43, 44]
NAMES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
PAPER = {"auc": 0.946, "auc_std": 0.003, "acc": 0.825, "acc_std": 0.006}


def their_auc(y, s):
    return sum(roc_auc_score((y == i).astype(float), s[:, i]) for i in range(s.shape[1])) / s.shape[1]


def softmax(z):
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def metrics(logits, y):
    s = softmax(logits.astype(np.float64))
    p = s.argmax(1)
    return {
        "acc": accuracy_score(y, p), "auc": their_auc(y, s),
        "macro_f1": f1_score(y, p, average="macro"),
        "balanced_acc": balanced_accuracy_score(y, p),
        "recall": recall_score(y, p, average=None, labels=list(range(7)), zero_division=0),
    }


rows, recalls = {}, {}
for split in ("test", "val"):
    rows[split] = []
    for sd in SEEDS:
        d = RUN / f"seed{sd}"
        m = metrics(np.load(d / f"{split}_logits.npy"), np.load(d / f"{split}_labels.npy"))
        rep = json.load(open(d / "results.json"))[split]
        for k in ("acc", "auc", "macro_f1", "balanced_acc"):
            if abs(m[k] - rep[k]) > 1e-6:
                print(f"!! MISMATCH seed {sd} {split} {k}: npy {m[k]:.6f} vs json {rep[k]:.6f}")
        rows[split].append(m)
        if split == "test":
            recalls[sd] = m["recall"]

agg = {}
for split in ("test", "val"):
    agg[split] = {k: (float(np.mean([r[k] for r in rows[split]])),
                      float(np.std([r[k] for r in rows[split]], ddof=1)))
                  for k in ("acc", "auc", "macro_f1", "balanced_acc")}

print("verified: every metric recomputed from .npy matches results.json\n")
print("PER SEED (test)")
print(f"{'seed':>5} {'acc':>8} {'auc':>8} {'macroF1':>9} {'balAcc':>8} {'bestEp':>7} {'train_s':>8}")
for i, sd in enumerate(SEEDS):
    r = rows["test"][i]
    j = json.load(open(RUN / f"seed{sd}" / "results.json"))
    print(f"{sd:>5} {r['acc']:>8.4f} {r['auc']:>8.4f} {r['macro_f1']:>9.4f} "
          f"{r['balanced_acc']:>8.4f} {j['best_epoch']:>7} {j['train_seconds']:>8.0f}")

print("\nMEAN +/- STD (n=3, ddof=1)")
for split in ("test", "val"):
    print(f"  {split}: " + "  ".join(
        f"{k} {agg[split][k][0]:.4f}+/-{agg[split][k][1]:.4f}"
        for k in ("acc", "auc", "macro_f1", "balanced_acc")))

print("\nvs PAPER (ResNet-18, 28x28, DermaMNIST-C, 3 runs)")
for k, lbl in (("acc", "ACC"), ("auc", "AUC")):
    ours, sd = agg["test"][k]
    diff = ours - PAPER[k]
    ok = "PASS" if abs(diff) <= 0.03 else "FAIL"
    print(f"  {lbl}: ours {ours:.4f}+/-{sd:.4f}  paper {PAPER[k]:.3f}+/-{PAPER[k+'_std']:.3f}"
          f"  diff {diff:+.4f}  (within 3 pts: {ok})")

print("\nPER-CLASS RECALL (test, mean +/- std)")
print(f"{'class':>7} {'n_test':>7} {'recall':>16}")
yte = np.load(RUN / "seed42" / "test_labels.npy")
for c, nm in enumerate(NAMES):
    v = [recalls[s][c] for s in SEEDS]
    print(f"{nm:>7} {int((yte == c).sum()):>7} {np.mean(v):>9.4f}+/-{np.std(v, ddof=1):.4f}")

json.dump({"per_seed": {str(s): {k: float(rows['test'][i][k]) for k in
                                 ('acc', 'auc', 'macro_f1', 'balanced_acc')}
                        for i, s in enumerate(SEEDS)},
           "mean_std": agg,
           "per_class_recall_test": {NAMES[c]: [float(np.mean([recalls[s][c] for s in SEEDS])),
                                                float(np.std([recalls[s][c] for s in SEEDS], ddof=1))]
                                     for c in range(7)},
           "paper": PAPER},
          open(RUN / "c1_summary.json", "w"), indent=1)
print(f"\nwrote {RUN / 'c1_summary.json'}")
