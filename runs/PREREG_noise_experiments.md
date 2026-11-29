# Pre-registration: compressed-band β schedule and γ noise scaling

**Author:** Varun Chandra · **Date:** 2026-11-28 · **Branch:** `varun/noise-experiments`
**Code:** team repo `main @ de82a20` (Cady's `compress0.5` + `ScaledVarianceDDPMScheduler`)
**Written before training was launched and before any γ sample was drawn.**

## Background this builds on

Four schedules are already measured at width 128 on the 2,000-image subset, epoch 4,000:

| arm | pixel | colour-invariant |
|---|---|---|
| cosine | 0.9643 | 0.9971 |
| **linear** | **0.9014** | **0.9843** |
| sigmoid | 0.6371 | 0.9729 |
| **gap (skip t=100–350 in training)** | **0.0400** | **0.1671** |

The schedule choice moves the top three by a couple of points on the colour-invariant
metric. Deleting the intermediate band from training moves it ~6×. The band, not the
schedule shape, has been the lever so far.

## Experiment 1 — `compress0.5`

A time-warp of the linear ᾱ curve that halves the number of timesteps spent in the
danger band, reallocating the freed steps proportionally to the segments either side.
Verified before launch: 1,000 betas, all in (0, 1), float32, ᾱ monotone decreasing, same
endpoints as linear (0.9999 → 0.00004); Dodson band σ∈[0.55, 1.3] goes **152 → 76**
timesteps; Cady's band σ∈(0.34, 1.595] goes **251 → 126**. Everything else matches
`runs/r2_width128` exactly — only the beta schedule differs.

**Prediction: compress0.5 memorizes *less* than linear at epoch 4,000, but far less
dramatically than the gap run — landing between them and nearer linear.**

Point estimates: **pixel ≈ 0.55–0.80** (linear 0.9014, gap 0.0400) and
**colour-invariant ≈ 0.90–0.97** (linear 0.9843, gap 0.1671).

Reasoning: the gap run *removed* the band entirely and memorization collapsed. This run
only halves the time spent there, and crucially the model still trains on every noise
level — no timestep is excluded. So the mechanism is weakened, not switched off. The
sigmoid result also warns that the pixel metric alone can mislead: sigmoid read 0.6371
pixel but 0.9729 colour-invariant because its copies carry a colour shift. I expect the
colour-invariant number here to stay high for the same reason, and I am treating
colour-invariant as the primary metric.

**Criterion:** colour-invariant at epoch 4,000 strictly between the gap run's 0.1671 and
linear's 0.9843. A value at or below ~0.30 would mean compressing the band is nearly as
effective as deleting it, which would be a stronger and more useful result than predicted.

## Experiment 2 — γ sweep

Sampling only, on the existing linear width-128 epoch-4,000 checkpoint. γ scales the
**noise standard deviation** (so variance scales by γ²), and it is **banded** — applied
only where σ ∈ (0.34, 1.595], not globally. γ = 1.0 was verified bit-identical to plain
`DDPMScheduler` at every timestep tested.

**Prediction: memorization falls monotonically as γ rises above 1, and rises slightly at
γ = 0.8.**

| γ | pixel | colour-invariant |
|---|---|---|
| 0.8 | ≈ 0.90–0.95 | ≈ 0.98–1.00 |
| **1.0 (control)** | **0.9014** | **0.9843** |
| 1.2 | ≈ 0.80–0.90 | ≈ 0.96–0.99 |
| 1.5 | ≈ 0.55–0.80 | ≈ 0.88–0.97 |
| 2.0 | ≈ 0.20–0.50 | ≈ 0.60–0.85 |

Reasoning: extra noise injected in exactly the band the gap run deleted should push
trajectories off the memorized attractor, and more so the larger γ is. γ = 0.8 removes
noise there, which should if anything sharpen convergence onto training images.

**Criterion:** a monotone decrease in colour-invariant memorization across
γ = 1.0 → 1.2 → 1.5 → 2.0, and γ = 0.8 at or above the γ = 1.0 control.

The γ = 1.0 control must reproduce the existing 0.9014 / 0.9843 to within sampling noise.
If it does not, the sweep is invalid and will be reported as such rather than interpreted.

## Caveats recorded in advance

Large γ degrades sample quality, and a low memorization ratio from a model producing noise
is not evidence about the mechanism. The grids must be inspected before any claim — I am
not judging them myself. γ is banded, so this is **not** a test of global sampling
temperature.

---

# RESULT: γ sweep (added 2026-11-29)

Sampling only, on the linear width-128 epoch-4,000 checkpoint. 700 images per γ
(100 per class), 1,000-step reverse process, seed 0 throughout.

| γ | pixel | colour-invariant |
|---|---|---|
| 0.8 | 0.9157 | 0.9914 |
| **1.0 (control)** | **0.9014** | **0.9843** |
| 1.2 | 0.8814 | 0.9857 |
| 1.5 | 0.7329 | 0.8929 |
| **2.0** | **0.0529** | **0.0571** |

## Control validates exactly

γ = 1.0 reproduced the existing epoch-4,000 figures to the digit (0.9014 / 0.9843), and the
generated images are **bit-identical** to `runs/r2_width128/samples_ep4000.npz`. So
`ScaledVarianceDDPMScheduler` at γ = 1 is provably the same sampler as plain
`DDPMScheduler`, and the sweep rests on a valid baseline.

## Verdict: direction right, shape wrong

The criterion was "a monotone decrease in colour-invariant memorization across
γ = 1.0 → 1.2 → 1.5 → 2.0, and γ = 0.8 at or above the γ = 1.0 control."

- γ = 0.8 above the control (0.9914 vs 0.9843): **holds**, as predicted.
- Monotone decrease 1.0 → 2.0: **fails on the detail.** Colour-invariant goes
  0.9843 → 0.9857 → 0.8929 → 0.0571. The 1.2 point is marginally *above* 1.0, not below.

More importantly the predicted shape was wrong. I forecast a gradual decline reaching
0.60–0.85 colour-invariant at γ = 2.0. What happened is **nearly flat to γ = 1.5, then a
cliff**: both metrics collapse together from ~0.89/0.73 to ~0.057/0.053.

## The collapse is not yet evidence of anything

Pixel and colour-invariant falling to the same ~5% simultaneously is the signature of
samples that no longer resemble the training distribution at all, rather than of copying
being selectively avoided. Every other arm in this project separates the two metrics --
sigmoid 0.64 vs 0.97, gap 0.04 vs 0.17 -- because colour-invariant catches copies that
pixel L2 misses. Here they agree, which is what you would expect if the nearest-neighbour
distances have simply become uninformative.

**This must not be reported as "γ = 2.0 prevents memorization" without looking at the
grids.** They are at `runs/gamma_sweep/g2.0_g2.0.png` (and `g0.8_g0.8.png`, `g1.0.png`,
`g1.2_g1.2.png`, `g1.5_g1.5.png`). I am not judging sample quality; Varun is reviewing them.

The honest summary pending that review: **banded γ has almost no effect on memorization up
to 1.5, and at 2.0 something discontinuous happens that the metric alone cannot
characterise.**

## Note on scope

γ is **banded**, applied only where σ ∈ (0.34, 1.595] -- the same window as the gap run --
not globally. This is therefore not a test of overall sampling temperature.

---

# RESULT: compress0.5 (added 2026-11-29)

Training `exit=0`, 6 h 34 m 44 s, 4,000/4,000 epochs, 11 checkpoints sampled (700 each,
1,000 steps, seed 0) and scored under both metrics.

| epoch | pixel | colour-invariant |
|---|---|---|
| 750 | 0.0000 | 0.0014 |
| 1000 | 0.0057 | 0.0200 |
| 1500 | 0.0657 | 0.1786 |
| 2000 | 0.1714 | 0.4471 |
| 2500 | 0.3271 | 0.6971 |
| 3000 | 0.4329 | 0.8157 |
| 3500 | 0.5200 | 0.8800 |
| **4000** | **0.6114** | **0.9314** |

## Verdict: criterion MET, and both point estimates were right

The criterion was "colour-invariant at epoch 4,000 strictly between the gap run's 0.1671 and
linear's 0.9843". Result **0.9314** -- inside, and nearer linear, as predicted.

The point estimates also held: predicted pixel 0.55-0.80 (actual **0.6114**) and
colour-invariant 0.90-0.97 (actual **0.9314**).

## What it says

Halving the time spent in the danger band **delays** memorization substantially but does not
prevent it. compress0.5 trails linear at every checkpoint -- at epoch 2,000 it is 0.447
colour-invariant against linear's 0.863 -- and then closes most of the gap by 4,000
(0.9314 vs 0.9843). The curve is still climbing at the end.

That is the same qualitative behaviour as the gap run, but far weaker: gap ends at 0.1671,
compress0.5 at 0.9314. The difference between them is the difference between *removing* the
band from training and merely *spending less time* in it. Every noise level is still trained
on here, and that appears to be what matters.

## Five-way ordering at epoch 4,000

| | pixel | colour-invariant |
|---|---|---|
| cosine | 0.9643 | 0.9971 |
| linear | 0.9014 | 0.9843 |
| sigmoid | 0.6371 | 0.9729 |
| compress0.5 | 0.6114 | 0.9314 |
| **gap (skip t=100-350)** | **0.0400** | **0.1671** |

Note how misleading pixel L2 is across this set: sigmoid and compress0.5 look nearly
identical on pixel (0.637 vs 0.611) but differ by 4 points on colour-invariant (0.973 vs
0.931), and all four non-gap arms sit between 0.93 and 1.00 once colour shift is accounted
for. **Deleting the band remains the only intervention that changes the outcome.**

## Verification

700 samples at epoch 4,000, **zero blank** (per-image std 12.4-36.3), sample grid and
closest-match figure both non-blank, saved `.npy` distances reproduce the reported
428/700 = 0.6114 exactly, median d1/d2 = 0.281.
