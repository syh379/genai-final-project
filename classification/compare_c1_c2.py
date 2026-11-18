"""Side-by-side C1 vs C2 from the two summary.json files. Author: Varun Chandra."""
import json
from pathlib import Path

NAMES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
N_TEST = {"akiec": 35, "bcc": 44, "bkl": 105, "df": 8, "mel": 70, "nv": 948, "vasc": 17}
c1 = json.load(open("runs/c1_resnet18/summary.json"))
c2 = json.load(open("runs/c2_oversample/summary.json"))

print(f"{'metric (test)':>18} {'C1 real-only':>20} {'C2 oversampled':>20} {'delta':>9}")
for k, lbl in (("acc", "accuracy"), ("auc", "macro-AUC"),
               ("macro_f1", "macro-F1"), ("balanced_acc", "balanced acc")):
    a, sa = c1["mean_std"]["test"][k]
    b, sb = c2["mean_std"]["test"][k]
    print(f"{lbl:>18} {a:>12.4f}+/-{sa:.4f} {b:>12.4f}+/-{sb:.4f} {b - a:>+9.4f}")

print(f"\n{'class':>7} {'n_test':>7} {'C1 recall':>20} {'C2 recall':>20} {'delta':>9}")
for nm in NAMES:
    a, sa = c1["per_class_recall_test"][nm]
    b, sb = c2["per_class_recall_test"][nm]
    print(f"{nm:>7} {N_TEST[nm]:>7} {a:>12.4f}+/-{sa:.4f} {b:>12.4f}+/-{sb:.4f} {b - a:>+9.4f}")

print("\nPREREG criteria")
for k, lbl in (("balanced_acc", "balanced accuracy"),):
    a, b = c1["mean_std"]["test"][k][0], c2["mean_std"]["test"][k][0]
    print(f"  C2 {lbl} {b:.4f} > C1 {a:.4f}: {'PASS' if b > a else 'FAIL'}")
a, b = c1["per_class_recall_test"]["df"][0], c2["per_class_recall_test"]["df"][0]
print(f"  C2 df recall {b:.4f} > C1 {a:.4f}: {'PASS' if b > a else 'FAIL'}")
