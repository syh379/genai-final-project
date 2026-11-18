# Pre-registration: C2 — minority-class oversampling

**Author:** Varun Chandra · **Date:** 2026-11-17 · **Branch:** `varun/c1-resnet18`
**Written before training was launched.**

## Question

C1 reproduced the published benchmark (test ACC 0.8468 ± 0.0083 vs 0.825 ± 0.006; macro-AUC
0.9488 ± 0.0077 vs 0.946 ± 0.003) but did so almost entirely on the majority class: `nv`
recall 0.961 against `df` 0.042, `mel` 0.343 and `akiec` 0.448. Accuracy is close to
meaningless here — 948 of 1,227 test images are `nv`, so predicting `nv` for everything
scores 0.773 on its own.

C2 asks whether the cheapest possible intervention — showing the rare classes more often,
with no new information — recovers minority-class performance. It is the control that C3
and C4 (synthetic augmentation from the DDPM) have to beat. If duplicating real images gets
most of the benefit, generated images have to justify themselves against that, not against
C1.

## Design

Identical to C1 in every respect — CIFAR-style ResNet-18 from scratch, 28×28 RGB in
[-1, 1], no augmentation, cross-entropy, Adam at 1e-3, MultiStepLR ×0.1 at epochs 50 and 75,
100 epochs, batch 128, selection on best validation AUC, seeds 42/43/44 — with **one
change**: the training set is oversampled so that every class holds at least
`--target_per_class = 1000` images.

Oversampling is **exact duplication of real images**, no augmentation, no synthetic data.
Each under-represented class has its own images repeated in index order until it reaches the
target; classes already at or above it are left exactly as they are. It is deterministic, so
the only seed-dependence is the shuffle, as in C1. The same script runs both arms:
`--target_per_class 0` is C1, `1000` is C2.

| class | C1 | C2 | factor |
|---|---|---|---|
| akiec | 273 | 1000 | 3.66× |
| bcc | 448 | 1000 | 2.23× |
| bkl | 944 | 1000 | 1.06× |
| df | 102 | 1000 | 9.80× |
| mel | 1021 | 1021 | 1.00× |
| nv | 5309 | 5309 | 1.00× |
| vasc | 118 | 1000 | 8.47× |
| **total** | **8,215** | **11,330** | 1.38× |

Validation and test splits are untouched. Epoch count is unchanged, so C2 sees ~1.38× more
gradient steps per epoch; that is inherent to oversampling and is not treated as a separate
variable.

## Prediction

**C2 raises balanced accuracy and minority-class recall over C1 — especially `df`, `akiec`
and `mel` — while overall accuracy stays flat or drops slightly.**

The mechanism is just the loss reweighting that duplication implies: rare classes contribute
more gradient, the decision boundary moves off `nv`, and some `nv` images get misclassified
in exchange. Since `nv` is 77% of the test set, even a small loss there offsets large
relative gains elsewhere in the accuracy number — which is why balanced accuracy and
per-class recall are the metrics that matter.

Macro-AUC is predicted to be roughly unchanged. Duplication adds no new information and AUC
is threshold-free, so there is little reason for the ranking quality to shift much.

## Success criterion

**Mean test balanced accuracy strictly above C1's 0.5241 ± 0.0224, and mean `df` recall
strictly above C1's 0.0417 ± 0.0722.**

A null result — duplication changes nothing — is informative too: it would say the rare
classes are not under-weighted but genuinely under-informed, which is the argument for
C3/C4 generating new images rather than reusing old ones.

## Reported

Same as C1: accuracy, macro-F1, balanced accuracy, macro-AUC and per-class recall, mean ± std
over three seeds, on test with val alongside. Test logits and labels written to `.npy` before
any metric is computed. C1 and C2 reported side by side.

## Known deviations

The four from C1's PREREG carry over unchanged (our own seeding; `.npz` into GPU tensors
rather than `medmnist` + `DataLoader`; val-only per-epoch evaluation; shared GPU 1 with the
DDPM scorer, which perturbs wall-clock only). Which seeds overlapped a sampling pass is
recorded with the results.
