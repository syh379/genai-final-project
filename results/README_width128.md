# Member 3 results: width-128 runs and schedule comparison

**Owner:** Varun · companion to [`results/README.md`](README.md) (Member 2, width 64).

All runs here: class-conditional `UNet2DModel` at **128 base channels**
(`block_out_channels (128, 256, 256, 256)`, **35,749,891 params**, 3.99x Cady's 8,953,859),
on the same fixed `configs/subset_2k_seed42.json` 2,000-image subset, seed 42, batch 128,
AdamW 1e-4 with 500-step warmup, EMA 0.9999, 1,000-step DDPM, fp32 with TF32 matmuls,
4,000 epochs, on an RTX A5000. 700 samples per checkpoint (100 per class) at 1,000
denoising steps, sampling seed 0.

Memorized = nearest training image is < 1/3 the distance of the second nearest, scored with
Cady's `memorization/ratio.py` unchanged, under both her metrics: pixel L2, and
colour-invariant L2 (`--demean`, each image's per-channel mean removed first).

## Capacity: doubling width roughly doubles memorization

![](figures/ours_width_capacity.png)

| Epoch | 1,000 | 1,500 | 2,000 | 2,500 | 3,000 | 3,500 | 4,000 |
|---|---|---|---|---|---|---|---|
| width 64, pixel | 0.6% | 2.1% | 10.0% | 18.1% | 29.1% | 39.0% | 45.0% |
| **width 128, pixel** | 7.3% | 30.0% | 48.3% | 57.9% | 67.9% | 81.6% | **90.1%** |
| width 64, colour-inv. | 1.0% | 6.3% | 22.1% | 42.1% | 56.6% | 69.1% | 75.1% |
| **width 128, colour-inv.** | 19.4% | 62.7% | 86.3% | 91.3% | 95.3% | 98.3% | **98.4%** |

At epoch 4,000 the width-128 model reproduces 631 of 700 samples as near-copies, drawn from
393 distinct training images, with mean nearest-neighbour distance down from 3.781 to 0.726.

**Correction to our own pre-registration.** `runs/r2_width128/PREREG.md` predicted width 64
would stay "near zero overall". Cady's completed run shows 45.0% / 75.1%, so that half of
the prediction is wrong. The supportable claim is that capacity strongly *amplifies*
memorization, not that it is the sole cause — 2k images memorize at width 64 too.

## Noise schedule, at width 128

![](figures/ours_schedules.png)

| Epoch | 1,000 | 2,000 | 3,000 | 4,000 |
|---|---|---|---|---|
| linear | 7.3% / 19.4% | 48.3% / 86.3% | 67.9% / 95.3% | **90.1% / 98.4%** |
| cosine | 25.3% / 63.6% | 54.9% / 95.1% | 78.7% / 99.3% | **96.4% / 99.7%** |
| linear, skip t=100-350 | 0.0% / 0.0% | 0.1% / 0.6% | 1.3% / 6.9% | **4.0% / 16.7%** |

Each cell is pixel / colour-invariant. Cosine memorizes at least as much as linear at every
checkpoint, on both metrics. Withholding timesteps 100-350 during training (inference still
uses all 1,000 steps) suppresses memorization by about 23x on pixel and 6x on
colour-invariant — but the skip curve is still rising at 4,000 and has no plateau, so it
delays and suppresses rather than prevents. This agrees in direction with Cady's 70-image
control, where the skip arm reached 28.6% / 87.9% against linear's 39.3% / 100%.

## Per class

![](figures/ours_per_class_linear.png)
![](figures/ours_per_class_cosine.png)
![](figures/ours_per_class_gap.png)

The early per-class spread is real but transient. At epoch 1,000 linear memorizes `mel`
(249 images) at 13% and `nv` (1,292) at 2%; by 4,000 every class sits between 82% and 94%.
The model ends up memorizing the whole subset, not only the rare classes. The
colour-invariant versions (`*_demean.png`) saturate earlier still.

## Samples drifting into training copies

![](figures/ours_drift_linear.png)

Same starting noise followed across checkpoints, one column per class, bottom row the
nearest training image at epoch 4,000. `ours_drift_gap.png` and `ours_drift_cosine.png` are
the same figure for the other two schedules.

## Does the classifier agree the sample is its class?

![](figures/ours_c1_agreement.png)

An extra axis beyond the distance metric: the C1 real-only ResNet-18 (seed 42, val AUC
0.9618) classifies each sample, and we record the fraction predicted as the class it was
conditioned on. The dashed line is real test data under the same class-balanced reading,
0.5037.

| | epoch 1,000 | 2,000 | 3,000 | 4,000 |
|---|---|---|---|---|
| linear | 0.413 | 0.463 | 0.453 | 0.474 |
| cosine | 0.471 | 0.497 | 0.497 | **0.506** |
| gap | 0.314 | 0.317 | 0.326 | 0.363 |

Agreement tracks memorization: cosine ends marginally above the real-data reference, linear
just below, and the gap run plateaus near 0.33 from epoch 500 onward — about 72% of the
real-data value. Whether that reflects worse images or merely different ones is not settled
by this metric; the sample grids (`samples_ep4000.png` in each run folder) are the evidence.

## Four-way curve, from Cady's `compare.py` run unchanged

![](figures/ours_memorization_compare.png)

## Compute

| Run | GPU | Training | Sampling | s/epoch |
|---|---|---|---|---|
| width 128 linear | A5000 | 6 h 47 m | 11 x 700 | 5.83 |
| width 128 skip t=100-350 | A5000 | 9 h 09 m | 11 x 700 | 7.5-13.9 |
| width 128 cosine | A5000 | 8 h 32 m | 11 x 700 | 7.6-8.0 |

The skip and cosine runs shared their cards with sampling and with each other, so their
s/epoch varied; the linear run had GPU 0 to itself for most of its life.

## Where things live

Figures are produced by `tools/figures_ours.py` (our runs, Cady's style) and by her
`memorization/compare.py` run unchanged. Per-run artefacts — checkpoints, `samples_ep*.npz`,
`memorization.csv`, `memorization_demean.csv`, `memorization_with_c1.csv`,
closest-match figures — live on the three run branches:
`varun/r2-width128`, `varun/r2-width128-gap`, `varun/r2-width128-cosine`.
