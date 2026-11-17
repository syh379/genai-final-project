# Pre-registration: C1 — real-only ResNet-18 baseline on DermaMNIST-C

**Author:** Varun Chandra · **Date:** 2026-11-17 · **Branch:** `varun/c1-resnet18`
**Written before training was launched.**

## Question

Does our ResNet-18 on real DermaMNIST-C training data reproduce the published benchmark?
C1 is the real-only control that C2 (oversampling), C3 and C4 (synthetic augmentation from
the DDPM) are measured against, so it is only useful if it lands on the published number.

The classifier must operate at **28×28**, because the DDPM produces 28×28 images and C3/C4
feed those samples to this same classifier. A 224×224 classifier would make C1
incomparable with the runs it exists to anchor.

## What the paper reports

Abhishek, Jain & Hamarneh, *Investigating the Quality of DermaMNIST and Fitzpatrick17k
Dermatological Image Datasets*, Nature Scientific Data (2025),
doi:10.1038/s41597-025-04382-5. ResNet-18, 28×28, DermaMNIST-C, over 3 repeated runs,
mean ± std:

| | AUC | ACC |
|---|---|---|
| **ResNet-18, 28×28, DermaMNIST-C** | **0.946 ± 0.003** | **0.825 ± 0.006** |

Their AUC is one-vs-rest averaged over the 7 classes; their ACC is plain top-1 accuracy.

## Design

The recipe is taken from their released code
(`kakumarabhishek/Corrected-Skin-Image-Datasets`, `DermaMNIST/DermaMNIST_Training/`), which
the paper's Methods confirms: CIFAR-style ResNet-18 with a 3×3 stride-1 stem and no
max-pool, **trained from scratch, no ImageNet weights**; 28×28 RGB normalised to [-1, 1]
with no augmentation; cross-entropy; Adam at lr 1e-3; MultiStepLR ×0.1 at epochs 50 and 75;
100 epochs; batch size 128; the reported model is the epoch with the best **validation**
AUC.

Full DermaMNIST-C training split, all 8,215 images — not the 2,000-image DDPM subset.
Three seeds: **42, 43, 44**. Their script sets no seed; seeding is ours, required for a
mean ± std.

## Prediction

**Our mean test AUC and ACC each land within 3 points of the published values**, i.e. AUC
in [0.916, 0.976] and ACC in [0.795, 0.855].

## Success criterion

**Mean test accuracy and mean test AUC each within 3 absolute points of the paper's
0.825 and 0.946.** Missing on either means our pipeline differs from the benchmark in a way
we have not identified, and C3/C4 cannot be compared against published work until it is
found.

## Reported

Accuracy, macro-F1, balanced accuracy, macro-AUC and per-class recall, as mean ± std over
the three seeds, on **test**, with **val** alongside. Model selection uses val only; test is
touched once per seed, after selection.

Per seed, the test logits and labels are written to `.npy` before any metric is computed, so
every number below can be recomputed from the saved arrays.

## Known deviations

Logged here so they are not mistaken for a result:

1. **Seeding**, as above — their script has none.
2. **Data path.** Loaded from the Zenodo `.npz` into GPU tensors and shuffled with
   `torch.randperm`, rather than through `medmnist`'s `DataClass` and a `DataLoader`. Same
   arithmetic, same batch size, same per-epoch reshuffle.
3. **Evaluation cadence.** They evaluate train/val/test every epoch; we evaluate val every
   epoch (needed for selection) and run the full set once at the end on the selected model,
   which is where their reported numbers come from too.
4. **Shared GPU.** These runs share GPU 1 with the width-128 DDPM scorer, which samples in
   bursts. That perturbs wall-clock timings only; which seeds overlapped a sampling pass is
   recorded with the results.
