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
