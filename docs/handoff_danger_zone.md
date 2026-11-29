# Handoff: danger-zone noise band for our data

Script: `memorization/danger_zone.py`. Outputs: `results/danger_zone/` (`bands.csv`, `curves.csv`,
`bands.png`, `curves.png`).

## Why
Our band, σ ∈ (0.34, 1.595] (t = 100–350 on linear), came from Dodson et al.'s CelebA skip
experiment. They say the danger zone depends on the dataset, so we measured it on ours.

## What it measures
At each noise level σ (on the DDPM's [−1, 1] pixel scale, σ = √((1−ᾱ)/ᾱ)):
- **Posterior concentration:** noise a training image, then ask how strongly the optimal
  denoiser's posterior picks out one training image. High means a noisy image points back to a
  single training example.
- **Shell coverage:** noise a held-out image, then ask whether it lands in the high-probability
  noise shell of some training image. High means the training set covers where noisy data lives.

The danger zone is where both are high, i.e. min(posterior, coverage) ≥ τ. Dodson doesn't fix τ,
so we report 0.5, 0.75 and 0.9.

Training set is the 2k subset, held-out is the other 6,215 training images (never seen by the
DDPM). Each class is run on its own images only, since the model is class-conditional. All
images, 80 log-spaced σ from 0.05 to 10, 5 seeds. It only looks at the data: no model or schedule.

## Result
| group | n train | band, τ 0.75 | band, τ 0.9 |
|---|---|---|---|
| **all 2k** | 2000 | **σ 0.59–1.90** | 0.74–1.51 |
| nv | 1292 | 0.57–1.92 | 0.72–1.52 |
| mel | 249 | 0.81–2.76 | 1.01–2.15 |
| bkl | 230 | 0.66–2.36 | 0.82–1.79 |
| bcc | 109 | 0.61–2.34 | 0.76–1.80 |
| akiec | 66 | 0.68–2.73 | 0.82–2.04 |
| vasc | 29 | 0.75–3.62 | 0.93–2.81 |
| df | 25 | 0.71–3.48 | 0.84–2.65 |

![bands](../results/danger_zone/bands.png)

- **Our current band is roughly right but starts too low.** At σ 0.34 coverage is only 0.16. For
  the full 2k set the band is about σ 0.59–1.90 (τ 0.75), close to Dodson's CelebA 0.55–1.3 but
  reaching higher.
- **Smaller classes have bands that reach higher noise.** df and vasc (25–29 images) stay in the
  band up to σ ≈ 3.5, nv (1,292) stops at about 1.9. With fewer training images, a noisy image
  stays closest to one of them up to higher noise. That fits these classes memorizing most.
- **mel starts late** (σ 0.81): its images are spread out, so coverage builds more slowly.

**Caveats:** the seed spread is small (about ±0.005) but only reflects the noise draws. For df and
vasc, 25–29 images is the real limit, so treat their bands as rough. The choice of τ moves the
edges a lot, so quote τ with any band.

## Using it
- Rerun: `python memorization/danger_zone.py` (about 2.5 min on a laptop CPU).
- The γ scheduler and `compress0.5` take the band in σ (`noise_start` / `noise_end` in
  `diffusion/common.py`), so σ values go straight in.
- The gap run's `--skip` takes timesteps. On linear, σ 0.59–1.90 is t 168–386, and σ 0.74–1.51
  is t 205–339.

## Suggested next
1. Retrain gap on the data-derived band (`--skip 168,386`) and compare with the current 100–350,
   on memorization and, via the matched-2k setup, on classifier utility.
2. Decide on one τ for the poster (0.75 is a reasonable middle) and say it's our choice.
3. If per-class bands matter for the story, add a bootstrap over images for df, vasc and akiec.
