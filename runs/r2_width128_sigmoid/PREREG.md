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

---

# RESULT (added 2026-11-28, after the run completed)

Training `exit=0`, 6 h 34 m 21 s, 4,000/4,000 epochs. All 11 checkpoints sampled (700
images each, full 1,000-step reverse process, seed 0) and scored under both metrics.

| epoch | pixel | colour-inv | copied | linear pixel | linear colour-inv |
|---|---|---|---|---|---|
| 100 | 0.0000 | 0.0000 | 0 | 0.0000 | 0.0000 |
| 250 | 0.0000 | 0.0000 | 0 | 0.0000 | 0.0000 |
| 500 | 0.0000 | 0.0043 | 0 | 0.0000 | 0.0000 |
| 750 | 0.0357 | 0.1300 | 23 | 0.0129 | 0.0371 |
| 1000 | 0.0943 | 0.3500 | 65 | 0.0729 | 0.1943 |
| 1500 | 0.2457 | 0.6943 | 144 | 0.3000 | 0.6271 |
| 2000 | 0.3586 | 0.8686 | 204 | 0.4829 | 0.8629 |
| 2500 | 0.4686 | 0.9343 | 262 | 0.5786 | 0.9129 |
| 3000 | 0.5329 | 0.9614 | 284 | 0.6786 | 0.9529 |
| 3500 | 0.5700 | 0.9700 | 292 | 0.8157 | 0.9829 |
| **4000** | **0.6371** | **0.9729** | **317 / 2,000** | **0.9014** | **0.9843** |

## Verdict: criterion NOT met

The pre-registered claim was "sigmoid >= linear on the pixel metric at all of 1,000 / 1,500
/ 2,000 / 2,500 / 3,000 / 3,500 / 4,000". It holds only at epoch 1,000 (+0.021), then
inverts and widens monotonically, ending **26.4 points below** linear. **Not met.**

The secondary prediction (sigmoid reaches a given level earlier than linear) also fails on
pixel: sigmoid is consistently later from epoch 1,500 on.

## But the two metrics disagree, and that is the finding

On pixel, sigmoid ends far below linear (0.6371 vs 0.9014). On colour-invariant they are
effectively tied (0.9729 vs 0.9843), and sigmoid was *ahead* of linear at every checkpoint
from 750 through 3,000.

So sigmoid is copying about as often as linear. What differs is that its copies carry a
global colour offset, which pixel L2 scores as "not a copy" and the colour-invariant metric
catches. This is the same effect Cady recorded for cosine on the 70-image control -- her
`results/README.md` notes "cosine's low pixel score comes from colour-shifted copies, not
less copying." Same mechanism, a different schedule.

**The supportable statement is that sigmoid memorizes comparably to linear but with a
colour shift -- not that it memorizes less.** Anyone quoting the 0.6371 pixel figure alone
would draw the wrong conclusion.

## Where the PREREG reasoning went wrong

The prediction argued from the alpha-bar table: sigmoid retains 75% of the signal at t=350
where linear retains 28%, so it should copy more. That reasoning was about *copying*, and
on the colour-invariant metric it is roughly borne out. The error was treating pixel L2 as
a measure of copying when it is a measure of copying *without a colour shift*. The
hypothesis was tested against the wrong instrument.

## Four-way ordering at epoch 4,000

| | pixel | colour-invariant |
|---|---|---|
| cosine | 0.9643 | **0.9971** |
| linear | 0.9014 | 0.9843 |
| sigmoid | 0.6371 | 0.9729 |
| **gap (skip t=100-350)** | **0.0400** | **0.1671** |

Changing the beta schedule moves the top three by a couple of points on the
colour-invariant metric. Removing the intermediate noise band changes the outcome by ~6x.
The schedule is not the lever; the band is.

## Verification

700 samples at epoch 4,000, **zero blank** (per-image std 12.5-35.3), both the sample grid
and the closest-match figure non-blank, and the saved `.npy` distances reproduce the
reported 446/700 = 0.6371 exactly. Median d1/d2 = 0.250.
