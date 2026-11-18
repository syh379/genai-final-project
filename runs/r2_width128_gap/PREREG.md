# Pre-registration: width-128 DDPM with a training-time noise gap

**Author:** Varun Chandra · **Date:** 2026-11-17 · **Branch:** `varun/r2-width128-gap`
**Written before the run was launched.**

## Question

The width-128 linear run memorizes heavily: 0% through epoch 500, then 1.3% at 750, 7.3%
at 1,000, 30.0% at 1,500, 48.3% at 2,000, 57.9% at 2,500, drawn from 299 distinct training
images. That establishes capacity as the lever.

Dodson et al. (2026, arXiv:2602.17846) argue that memorization is driven by the
*intermediate* noise levels, and that withholding them during training suppresses copying.
This run tests that on our setup: same model, same data, same budget, with the intermediate
band never trained on.

## Design

Identical to `runs/r2_width128` in every respect — `configs/subset_2k_seed42.json` (2,000
images, class counts `[66,109,230,25,249,1292,29]`), seed 42, `--base 128`
(`block_out_channels (128,256,256,256)`, 35,749,891 parameters), fp32 with TF32 matmuls,
batch 128, AdamW at 1e-4 with 500-step warmup, grad clip 1.0, EMA 0.9999 with warmup,
linear-beta `DDPMScheduler` over 1,000 timesteps, eps-prediction MSE, 4,000 epochs,
checkpoints at `100,250,500,750,1000,1500,2000,2500,3000,3500,4000` — with **one change**:

**Training timesteps never fall in [100, 350].** `t` is drawn uniformly over the 749
remaining values, `{0..99} ∪ {351..999}`.

**Inference is unchanged.** `diffusion/sample.py` builds its scheduler with all 1,000 steps
from the checkpoint's own config, so sampling still traverses the full chain including the
withheld band. The gap is a property of training only.

The gap is applied by `tools/train_gap.py`, which installs a replacement for
`torch.randint` that recognises train.py's single `(0, 1000, size)` call and redraws it
over the allowed set, then runs her `diffusion/train.py` unmodified through `runpy`. None of
Cady's files are edited. The remap is a shift, not reject-and-resample, so it is exactly
uniform. `tools/check_gap_sampling.py` verifies this over 1,000,000 draws through the same
function the run uses: 0 landed in [100, 350], all 749 allowed values were hit, and a
chi-square goodness-of-fit test gave p = 0.8488.

## Prediction

**The gap run's memorization ratio stays below the linear run's at every checkpoint from
epoch 1,000 onward**, following Dodson et al.

Concretely, against the linear numbers already measured: below 0.073 at epoch 1,000, below
0.300 at 1,500, below 0.483 at 2,000, below 0.579 at 2,500, and below whatever linear
reaches at 3,000/3,500/4,000.

Epochs 100–750 are excluded from the claim because linear is at or near zero there, so
"below linear" is not a meaningful test — both arms are on the floor.

## Success criterion

**Gap memorization ratio strictly below linear's at all of 1,000 / 1,500 / 2,000 / 2,500 /
3,000 / 3,500 / 4,000.** Measured with Cady's `memorization/ratio.py` unchanged, 700 samples
per checkpoint (100 per class, 1,000 denoising steps, sampling seed 0), pixel-space L2,
`d1/d2 < 1/3`, against the same 2,000-image subset.

A failure splits two ways, and the distinction matters:

- **Gap ≥ linear throughout** — the intermediate band is not what drives memorization here,
  and the Dodson mechanism does not transfer to this setting.
- **Gap below linear early, catching up later** — the band delays memorization rather than
  preventing it, which is a weaker but still reportable claim.

## Caveats recorded in advance

Sample quality is not measured here, and a gap-trained model may simply generate worse
images. A low memorization ratio from a model that produces noise is not a win, so the
closest-match figures and sample grids must be looked at before any result is claimed. The
metric is explicitly not flip- or shift-invariant and catches near-exact copies only.

Both arms share hardware with other jobs, which affects wall-clock only, not the metric.
