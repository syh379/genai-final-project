"""Aggregate C1, C2, C3x3 and C4x3 from saved logits. Author: Varun Chandra."""
import json, sys
from pathlib import Path
import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             recall_score, roc_auc_score)

R = Path("/data_new/vchandr2/genai-final-project-c1/runs")
NAMES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
SEEDS = [42, 43, 44]
CONDS = [("C1 real-only", [R/f"c1_resnet18/seed{s}" for s in SEEDS]),
         ("C2 oversample", [R/f"c2_oversample/seed{s}" for s in SEEDS])]
for sch in ("linear", "gap", "cosine"):
    CONDS.append((f"C3 {sch}", [R/f"c3_synth/{sch}_seed{s}" for s in SEEDS]))
for sch in ("linear", "gap", "cosine"):
    CONDS.append((f"C4 {sch}", [R/f"c4_dedup/{sch}_seed{s}" for s in SEEDS]))

def their_auc(y, s):
    return sum(roc_auc_score((y == i).astype(float), s[:, i]) for i in range(s.shape[1])) / s.shape[1]

def softmax(z):
    e = np.exp(z - z.max(1, keepdims=True)); return e / e.sum(1, keepdims=True)

out = {}
for name, dirs in CONDS:
    per, rec = [], []
    for d in dirs:
        lg, y = np.load(d/"test_logits.npy"), np.load(d/"test_labels.npy")
        s = softmax(lg.astype(np.float64)); p = s.argmax(1)
        rep = json.load(open(d/"results.json"))["test"]
        m = {"acc": accuracy_score(y, p), "auc": their_auc(y, s),
             "macro_f1": f1_score(y, p, average="macro"),
             "balanced_acc": balanced_accuracy_score(y, p)}
        for k in m:
            assert abs(m[k]-rep[k]) < 1e-6, f"{d} {k} mismatch"
        per.append(m)
        rec.append(recall_score(y, p, average=None, labels=list(range(7)), zero_division=0))
    out[name] = {k: (float(np.mean([q[k] for q in per])), float(np.std([q[k] for q in per], ddof=1)))
                 for k in per[0]}
    out[name]["recall"] = [(float(np.mean([r[c] for r in rec])),
                            float(np.std([r[c] for r in rec], ddof=1))) for c in range(7)]
    out[name]["n_train"] = json.load(open(dirs[0]/"results.json")).get("n_train")

print("verified: all 24 runs recompute from .npy and match results.json\n")
hdr = f"{'condition':<16}{'n_train':>9}{'accuracy':>18}{'macro-AUC':>18}{'macro-F1':>18}{'balanced acc':>18}"
print(hdr); print("-"*len(hdr))
for n, v in out.items():
    print(f"{n:<16}{str(v['n_train']):>9}" + "".join(
        f"{v[k][0]:>11.4f}+/-{v[k][1]:.3f}" for k in ("acc","auc","macro_f1","balanced_acc")))
print(f"\n{'class':>7}{'n':>5}" + "".join(f"{n:>16}" for n in out))
for c in range(7):
    print(f"{NAMES[c]:>7}{[35,44,105,8,70,948,17][c]:>5}" + "".join(
        f"{v['recall'][c][0]:>9.3f}+/-{v['recall'][c][1]:.2f}" for v in out.values()))
json.dump({k: v for k, v in out.items()}, open(R/"all_conditions_summary.json","w"), indent=1)
