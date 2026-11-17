# Pre-registration: R2 at width 128

**Author:** Varun Chandra · **Date:** 2026-11-17 · **Branch:** `varun/r2-width128`
**Written before the run was launched.**

## Question

Is model capacity the reason a 2,000-image class-conditional DDPM does not memorize?

Cady's 70-image positive control reaches a 39.3% memorization ratio by epoch 5,000, so the
pipeline detects copying when copying is there. Her expectation for R2 on the 2,000-image
subset at width 64 is near 0% at epoch 4,000, because the training set is ~30x larger. Her
handoff lists "a wider model (128 base channels)" as one of the candidate levers for getting
the baseline to memorize measurably. This run tests that lever, and only that lever.

## Design

One intended difference from Cady's R2: `--base 128` instead of `--base 64`, which doubles
every `block_out_channels` entry from `(64, 128, 128, 128)` to `(128, 256, 256, 256)` and takes
the model from 8,953,859 to 35,749,891 parameters (3.99x).

Held fixed: the `configs/subset_2k_seed42.json` subset (2,000 images, class counts
`[66, 109, 230, 25, 249, 1292, 29]`), seed 42, batch size 128, AdamW at LR 1e-4 with 500-step
warmup, gradient clipping 1.0, EMA 0.9999 with warmup, linear-beta `DDPMScheduler` over 1,000
timesteps, eps-prediction MSE, 4,000 epochs (64,000 optimizer steps at 16 steps/epoch), fp32,
no data augmentation. Sampling is 100 images per class (700 total) at 1,000 denoising steps
with sampling seed 0. The metric is Cady's `memorization/ratio.py` unchanged: pixel-space L2
between flattened 28x28x3 images in [0, 1], `d1` and `d2` the nearest and second-nearest
training images from the same 2,000-image subset, a sample counted as memorized when
`d1/d2 < 1/3`.

Two deliberate deviations from Cady's defaults, both logged here so they are not mistaken for
the width effect:

1. **Checkpoints at `100,250,500,750,1000,1500,2000,2500,3000,3500,4000`.** This is a superset
   of her `100,250,500,1000,1500,2000,3000,4000`, so every epoch she checkpoints at is also
   checkpointed here and the curves remain directly comparable. The extra epochs only add
   resolution.
2. **TF32 matmuls enabled** via `tools/train_tf32.py`, which sets the flag and then runs her
   `diffusion/train.py` unmodified. This is a matmul precision setting on Ampere, not a change
   of dtype; storage and the optimizer stay fp32. It applies to both of our runs, so the
   width-128 vs width-64 comparison below is unaffected.

Neither of Cady's files is modified by this branch.

## Prediction

**Width 128 shows nonzero memorization in the rare classes by epoch 4,000 — specifically
class 3 (`df`, 25 images), class 6 (`vasc`, 29 images), and class 0 (`akiec`, 66 images) —
while width 64 stays near zero overall.**

The reasoning is the positive control: at 10 images per class the model memorizes heavily, and
the three rare classes here are the closest thing in the 2k subset to that regime. The majority
class 5 (`nv`, 1,292 images) should stay at or near zero at both widths.

## Success criterion

**Any checkpoint with a memorization ratio above 5% in at least one class.**

Per-class ratios come from the `mem_c0`..`mem_c6` columns that `ratio.py` already emits, over
100 samples per class, so 5% is 5 of 100 samples in that class. A clear negative — the curve
stays flat near zero through epoch 4,000 at width 128 too — closes the capacity explanation and
is a result worth reporting, since it would redirect the team to the other levers in Cady's
list (smaller subset, larger batch, more epochs).

## Status of the width-64 comparison

**There is no width-64 R2 result yet, from anyone.** Cady's `results/` holds the 70-image
positive control and `r1_mac_bs128`, which is a 300-step throughput test on MPS, not a trained
model. So the second half of the prediction, "width 64 stays near zero overall", is **a
prediction and not a result**, and must not be cited as a measured baseline until one of these
lands:

- **Cady's width-64 R2**, which she is running on her side; or
- **our own queued width-64 R2** in `runs/r2_width64/`, which will be launched on this same
  GPU immediately after width 128 finishes **if and only if** the measured width-128 time
  projects to under 6 hours. Same flags, same checkpoint list, same TF32 launcher, same
  hardware, `--base 64` the single difference.

Whichever finishes first is the comparison. If it is Cady's, the hardware and the TF32 setting
differ from ours, which is worth a line in the write-up but does not affect the memorization
metric, since that is computed from saved samples in pixel space.

Until then the honest statement of any width-128 result is absolute, not comparative: what
fraction of samples were flagged, overall and per class, at each checkpoint.
