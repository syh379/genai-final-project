# Pre-registration: width-128 DDPM with the cosine beta schedule

**Author:** Varun Chandra · **Date:** 2026-11-17 · **Branch:** `varun/r2-width128-cosine`
**Written before the run was launched.**

## Question

RQ3 compares noise schedules on memorization. The linear width-128 run memorizes heavily
(0% to epoch 500, then 7.3% at 1,000, 30.0% at 1,500, 48.3% at 2,000, 57.9% at 2,500), so
the "0 vs 0 vs 0" problem Cady worried about in her handoff is gone and the comparison is
now worth running. This is the cosine arm.

## Design

Identical to `runs/r2_width128` in every respect — same 2,000-image subset, seed 42,
`--base 128` (35,749,891 parameters), fp32 with TF32, batch 128, AdamW 1e-4 with 500-step
warmup, grad clip 1.0, EMA 0.9999, 1,000 training timesteps drawn uniformly with no gap,
eps-prediction MSE, 4,000 epochs, checkpoints at
`100,250,500,750,1000,1500,2000,2500,3000,3500,4000` — with **one change**:

**`DDPMScheduler(beta_schedule="squaredcos_cap_v2")`** instead of `"linear"`.

Her `train.py` already exposes `--schedule cosine` and maps it through
`common.SCHEDULES`, so no code change is required to train it, and **no change is required
to sample it either**: `diffusion/sample.py` reads `ckpt["config"]["schedule"]` and rebuilds
the scheduler from it, so a cosine checkpoint is sampled with cosine.

Verified rather than assumed, in a 1-epoch smoke test before this run:

| t | 0 | 1 | 100 | 250 | 500 | 750 | 999 |
|---|---|---|---|---|---|---|---|
| linear β | 0.000100 | 0.000120 | 0.002092 | 0.005080 | 0.010060 | 0.015040 | 0.020000 |
| cosine β | 0.000041 | 0.000046 | 0.000532 | 0.001327 | 0.003156 | 0.007579 | 0.999000 |

The scheduler actually used in training printed the cosine row, the checkpoint stored
`schedule="cosine"`, and the scheduler `sample.py` builds from that checkpoint printed the
cosine row too.

`tools/train_cosine.py` exists only to enable TF32 and to print the training scheduler's
betas. None of Cady's files are edited.

## Prediction

**Cosine memorizes at least as much as linear at every checkpoint from epoch 1,000 onward**
— that is, cosine ≥ linear, consistent with our proposal's expectation.

Concretely, against the measured linear curve: at or above 0.073 at epoch 1,000, 0.300 at
1,500, 0.483 at 2,000, 0.579 at 2,500, and linear's values at 3,000/3,500/4,000. Epochs
100–750 are excluded because linear is on the floor there and the comparison is not
meaningful.

The reasoning is that the cosine schedule spends more of its trajectory at low noise, where
the model is reconstructing fine detail, which is where copying is expressed.

## Success criterion

The prediction is directional, so the criterion is the comparison itself: **cosine's
memorization ratio at or above linear's at all of 1,000 / 1,500 / 2,000 / 2,500 / 3,000 /
3,500 / 4,000**, same metric and sampling protocol as linear — Cady's
`memorization/ratio.py` unchanged, 700 samples per checkpoint at 1,000 denoising steps,
sampling seed 0, pixel-space L2, `d1/d2 < 1/3`, against the same subset.

Cosine clearly *below* linear is the informative negative: it would make the schedule a
lever on memorization in the opposite direction from the one we assumed, and would need to
be reported as contradicting our proposal.

## Caveats recorded in advance

As with the gap arm, a lower ratio from a model that simply produces worse images is not a
win. Sample grids and closest-match figures must be inspected before any claim. The metric
catches near-exact copies only and is not flip- or shift-invariant.

This run is launched on GPU 0 automatically once the linear width-128 run writes its `DONE`
marker. If that run ends in `FAILED` instead, this run is **not** started.
