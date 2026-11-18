# Pre-registration: C3 and C4 — synthetic augmentation from the three DDPM schedules

**Author:** Varun Chandra · **Date:** 2026-11-18 · **Branch:** `varun/c1-resnet18`
**Written before training was launched.**

## Question

C1 (real only) reaches test accuracy 0.8468 ± 0.0083 and balanced accuracy 0.5241 ± 0.0224.
C2 showed that simply *duplicating* rare-class images buys balanced accuracy (0.5615) and
minority recall at the cost of overall accuracy. C3 asks whether DDPM samples do better
than duplicates, and C4 asks whether that depends on the samples being copies.

This matters because of what the DDPM runs found. At epoch 4,000 the linear model's samples
are 90.1% near-copies under pixel L2 and **98.4%** under Cady's colour-invariant metric;
cosine is 96.4% / **99.7%**. If synthetic augmentation helps at all for those two, it is
very likely helping *as duplication*, not as new information — C2 by another route. The gap
model is the discriminating case: 4.0% / 16.7%, so its samples are mostly not copies.

## Design

**Synthetic counts are exactly what C2 added as duplicates** — each class filled to 1,000,
`mel` and `nv` untouched because they already exceed it:

| class | real | C2 duplicates | **C3/C4 synthetic** |
|---|---|---|---|
| akiec | 273 | 727 | 727 |
| bcc | 448 | 552 | 552 |
| bkl | 944 | 56 | 56 |
| df | 102 | 898 | 898 |
| mel | 1021 | 0 | 0 |
| nv | 5309 | 0 | 0 |
| vasc | 118 | 882 | 882 |
| **total** | **8,215** | **3,115** | **3,115** |

So C2 and C3 have identical training-set size (11,330) and identical per-class balance. The
only difference is whether the 3,115 added images are copies of real ones or generated. That
is the comparison.

Generated from each schedule's **epoch-4,000** checkpoint with 1,000 denoising steps,
sampling seed 0, reproducing `diffusion/sample.py`'s model and scheduler construction
exactly, via `tools/gen_synth.py` (her script does not expose per-class counts; it is not
modified).

- **C3** — C1's recipe on real + all 3,115 synthetic. Three arms: linear, gap, cosine.
- **C4** — identical, but synthetic images flagged by the **colour-invariant** metric
  (`d1/d2 < 1/3` after removing each image's per-channel mean) are **dropped and not
  replaced**, so C4's training sets are smaller and differently balanced. Counts left per
  class are reported.

Everything else is C1 unchanged: CIFAR-style ResNet-18 from scratch, 28×28 RGB in [-1,1],
no augmentation, cross-entropy, Adam 1e-3, MultiStepLR ×0.1 at 50/75, 100 epochs, batch 128,
selection on best validation AUC, seeds **42/43/44**. Validation and test untouched and
entirely real. The same `classification/train_c1.py` runs all four conditions; C3/C4 differ
only by `--synth_images` and `--synth_drop_flag`.

The flagging code in `tools/gen_synth.py` was checked against Cady's `memorization/ratio.py`
on all 11 linear checkpoints under both metrics and reproduces her published ratios to
within 1e-9, so the per-image flags come from the same computation as her curves.

## Predictions

1. **C3 beats C1 on balanced accuracy and minority recall, and is close to C2** — because
   for linear and cosine the synthetic set is ~98–100% near-copies of the same rare-class
   images C2 duplicated, so C3-linear and C3-cosine should land near C2 rather than clearly
   above it.
2. **C3-gap differs most from C2.** Its samples are mostly not copies, so it is the only arm
   that could add genuine variety — or genuinely hurt, if those samples are poor. Direction
   not predicted.
3. **C4-linear and C4-cosine lose almost all their synthetic data** (98.4% and 99.7% flagged
   → roughly 50 and 9 images left of 3,115) and therefore collapse back towards C1.
4. **C4-gap keeps most of its synthetic data** (16.7% flagged → ~2,595 left) and stays close
   to C3-gap.

## Success criterion

This is a measurement, not a hypothesis test, so the criterion is coverage rather than a
threshold: accuracy, macro-AUC, macro-F1, balanced accuracy and per-class recall as
mean ± std over three seeds for all eight conditions (C1, C2, C3×3, C4×3), plus the
surviving synthetic counts per class for each C4 arm.

The question the table has to answer: **does any synthetic arm beat C2's balanced accuracy
of 0.5615?** If none does, the honest conclusion is that on this dataset a 2,000-image DDPM
at width 128 provides nothing that duplicating real images does not, which is a negative
result worth reporting given how heavily these models memorize.

## Caveats recorded in advance

`df` has 8 test images, so its recall moves in steps of 0.125 and is noisy at ±0.29 — the
same caveat as C1/C2. Accuracy is dominated by `nv` (948 of 1,227 test images), so balanced
accuracy and per-class recall are the metrics to read.

C4's arms differ in training-set size as well as in content, by construction. That is the
point of "no refill", but it means C4-linear vs C4-gap is not a controlled comparison of
image quality.
