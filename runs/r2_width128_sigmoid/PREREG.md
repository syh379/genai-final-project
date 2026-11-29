# Pre-registration: sigmoid beta schedule, width 128

**Author:** Varun Chandra · **Date:** 2026-11-28 · **Branch:** `varun/r2-width128-sigmoid`
**Code:** team repo `main @ 4dbaae6` (Cady's sigmoid commit)
**Written while training was still running, before any sample was drawn or scored.**

## Question

The fourth arm of the schedule comparison. Linear, cosine and the training-time gap are
done; this adds `beta_schedule="sigmoid"`.

## Design

Identical to `runs/r2_width128` in every respect — same 2,000-image subset
(`configs/subset_2k_seed42.json`), seed 42, `--base 128` (35,749,891 params), batch 128,
AdamW 1e-4 with 500-step warmup, grad clip 1.0, EMA 0.9999, 4,000 epochs, fp32 with TF32,
same 11 checkpoint epochs — with **one change**: `--schedule sigmoid`.

Verified before launch: Cady's commit changes exactly two lines (the `SCHEDULES` dict and
the `--schedule` choices list); her `train.py` is otherwise byte-identical to the version
the linear run used, apart from the `--skip` flag, which is a no-op when unset. A
config-by-config comparison against the linear run showed the beta schedule as the only
difference.

## Why sigmoid should memorize more, not less

The schedules differ almost entirely in the middle of the trajectory:

| t | ᾱ linear | ᾱ sigmoid |
|---|---|---|
| 100 | 0.895 | 0.980 |
| 200 | 0.656 | 0.941 |
| **350** | **0.283** | **0.750** |
| 500 | 0.078 | 0.299 |

Endpoints match (0.9999 → 0.00004), so this is the same noising range traversed differently.
Sigmoid keeps far more signal through t ≈ 100–500, peaking at t = 350 where it retains 75%
against linear's 28%.

That is the same band the gap run **removed** from training, and removing it cut
memorization from 90.1% to 4.0% (pixel). Sigmoid leans the other way: it spends more of the
trajectory at low effective noise, where the model is reconstructing fine detail, which is
where copying is expressed.

## Prediction

**Sigmoid memorizes at least as much as linear at every checkpoint from epoch 1,000 on**,
ending at or above linear's 0.9014 pixel / 0.9843 colour-invariant at epoch 4,000.

Against the measured linear curve: at or above 0.0729 (ep 1000), 0.3000 (1500), 0.4829
(2000), 0.5786 (2500), 0.6786 (3000), 0.8157 (3500), 0.9014 (4000).

Secondary: sigmoid reaches a given memorization level at an **earlier epoch** than linear,
mirroring how cosine did (cosine hit 0.4843 at epoch 1,500 where linear was at 0.3000).

## Success criterion

**Sigmoid ≥ linear on the pixel metric at all of 1,000 / 1,500 / 2,000 / 2,500 / 3,000 /
3,500 / 4,000.** Epochs 100–750 are excluded because linear is at or near zero there and
the comparison is not meaningful.

A clear reversal — sigmoid materially *below* linear — would contradict the
intermediate-noise account that the gap result supports, and would be the more interesting
outcome. It must be reported as such rather than explained away.

## Measurement

700 samples per checkpoint (100 per class, full 1,000-step reverse process, sampling seed
0), scored with Cady's `memorization/ratio.py` unchanged: pixel L2 in [0,1], `d1/d2 < 1/3`,
against the same 2,000-image subset, plus `--demean`.

Sampling is deliberately queued to start only after training writes its `DONE` marker.
Running it alongside training on one card cost the gap run a 36% slowdown earlier in this
project, and GPU 1 currently belongs to another user.

## Caveat recorded in advance

A low memorization ratio from a model producing poor images is not evidence about the
schedule. The sample grids and closest-match figures must be inspected before any claim.
