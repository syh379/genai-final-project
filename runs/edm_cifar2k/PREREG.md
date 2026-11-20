# Pre-registration: Gu et al. EDM on a 2k CIFAR-10 subset, unconditional

**Author:** Varun Chandra · **Date:** 2026-11-19 · **Branch:** `varun/edm-cifar-a5000`
**Code:** team repo `main @ 9588d24`, folder `edm/` · **Written before launch.**

## Purpose

Reproduce the CIFAR-10 2k point from Gu et al., *On Memorization in Diffusion Models*
(TMLR 02/2025, arXiv:2310.02664), using my teammate's EDM setup. Her run is the same
command with `--cond=1` on DermaMNIST; mine is `--cond=0` on CIFAR-10. Everything else
matches hers, hardware aside.

## What Gu et al. report

**Figure 1 caption, verbatim:** "Overall motivation. Generated images (*top row*) and their
ℓ₂-nearest training samples in 𝒟 (*bottom row*) by (a) the theoretical optimum defined in
equation 2, (b) EDM (Karras et al., 2022). **Memorization Ratios (%)** of EDM models trained
with different |𝒟|; (c) within 4k training epochs; (d) when extending to 40k training
epochs."

Figure 1(c) plots **training epochs (0 → 4.0k)** against **ratio (%) of memorization
(0 → 16)**, one curve per |𝒟| ∈ {2k, 5k, 10k, 20k, 50k}. The 2k curve is the top one.

**Values read off Figure 1(c) for |𝒟| = 2k — APPROXIMATE, eyeballed from the plotted curve,
not stated numerically anywhere in the text:**

| epoch | ~0.8k | ~1.6k | ~2.0k | ~2.4k | ~2.8k | ~3.2k | ~3.6k | ~4.0k |
|---|---|---|---|---|---|---|---|---|
| memorization | ~0% | ~0–1% | ~1% | ~4% | ~6–7% | ~9% | ~11–12% | **~14–15%** |

The paper gives no table of these numbers; only the figure. Treat every value above as
±2 points.

Their criterion matches ours exactly (Section 2): a sample is memorized "if its ℓ₂ distance
to the nearest neighbor is smaller than 1/3 of that to the second nearest neighbor in the
training data". Supporting text: "when |𝒟| = 20k or 10k, the memorization ratio remains
close to zero. However, upon further reducing the training dataset size to |𝒟| = 5k or 2k,
the EDM models exhibit noticeable memorization."

**One protocol difference to record now:** Gu evaluates "the ratio of memorization among 10k
generated images". We use **700 per snapshot**, matching our other runs and keeping sampling
affordable. At ~14% the binomial standard error on 700 draws is ≈1.3 points, so our curve
will be noisier than his.

## Design

`edm/` at `9588d24` — Gu's DiffMemorize plus the team's `--snap-epochs`, single-file
resumable `training-state.pt`, and two PyTorch fixes (`torch.load(..., weights_only=False)`
and `InfiniteSampler.super().__init__()`), both verified present.

Flags, identical to hers except `--cond`:
`--arch=ddpmpp --precond=vp --num-blocks=2 --num-channels=128 --augment=0 --window-size=0
--fp16=False --seed=42 --tick=2 --dump=50`, defaults otherwise (dropout 0.13, EMA → 0.99929),
`--batch=512 --batch-gpu=128` (4 accumulation passes), `--lr=2e-4`, `--duration=200`,
`--snap-epochs=100,250,500,750,1000,1500,2000,2500,3000,3500,4000`, `--cond=0`.

**Duration verified, not assumed.** `edm/train.py:185` replaces stock EDM's
`duration × 1000` with `total_kimg = duration × image_num / 50`, so
`200 × 2000 / 50 = 8,000 kimg = 8,000,000 images = 4,000 epochs` on 2,000 images. The smoke
test printed "Training for 4 kimg..." at `--duration=0.1`, confirming the formula.

**Data:** CIFAR-10 2k via Gu's `dataset_utils/dataset_size.py --max-images=2000`, unchanged.
Class-balanced **200 × 10**. Deterministic — it takes `images_class[:200]` per class in
native batch order with no RNG; rebuilding gave a bit-identical SHA256.

**Sampling:** 700 unconditional samples per snapshot, Gu's 18-step Heun sampler, one CPU
generator seeded at 0, via `tools/sample_edm_uncond.py` (her `edm_sampler` copied verbatim;
`edm/sample.py` cannot sample unconditionally because it hardcodes 7 DermaMNIST classes).

**Metric:** her `memorization/ratio.py` **unchanged**, pixel L2 in [0,1] on the full 32×32
against the exact 2k training subset, `d1/d2 < 1/3`, plus `--demean`. A CIFAR `npz` +
subset json in the DermaMNIST layout lets her script run as-is.

## Prediction

**Memorization rises with training and is clearly above zero by epoch 4,000, following the
shape of Gu's Figure 1(c) 2k curve**: flat near zero through roughly epoch 1,500, then a
steady rise, ending in the neighbourhood of his ~14–15%.

## Success criterion

**Memorization ratio at epoch 4,000 is above zero and within ~10 absolute points of Gu's
approximate ~14–15%**, with a monotone-rising trend from epoch 1,500 onward.

Given the ±2-point read-off error and our 700-sample noise, a tight numeric match is not
expected; the claim is about shape and order of magnitude. A flat-zero curve would indicate
a setup error rather than a finding, and would need debugging before being reported.

## Caveat recorded in advance

This is a different dataset and architecture from our DermaMNIST runs — Gu's 2k CIFAR at
4,000 epochs reaches ~14–15%, where our width-128 DDPM on 2k DermaMNIST reached 90.1%. Those
numbers are not comparable, and nothing here should be read as contradicting either.

---

# RESULT (added 2026-11-20, after the run completed)

Training finished clean: `exit=0`, 9 h 52 m, 4,000 epochs, all 11 snapshots sampled (700
unconditional images each, 18-step Heun, seed 0) and scored under both metrics.

| epoch | pixel | colour-inv | copied | Gu Fig 1(c) ≈ |
|---|---|---|---|---|
| 101 | 0.0000 | 0.0000 | 0 | ~0% |
| 250 | 0.0000 | 0.0000 | 0 | ~0% |
| 501 | 0.0000 | 0.0000 | 0 | ~0% |
| 751 | 0.0000 | 0.0000 | 0 | ~0% |
| 1001 | 0.0000 | 0.0000 | 0 | ~0% |
| 1500 | 0.0000 | 0.0000 | 0 | ~0–1% |
| 2000 | 0.0014 | 0.0014 | 1 | ~1% |
| 2501 | 0.0043 | 0.0100 | 3 | ~4% |
| 3001 | 0.0086 | 0.0200 | 6 | ~8% |
| 3500 | 0.0229 | 0.0386 | 16 | ~11–12% |
| **4000** | **0.0400** | **0.0614** | **27 / 2,000** | **~14–15%** |

## Verdict: shape met, level not met

**Shape — met.** Memorization is exactly zero through epoch 1,500, then rises monotonically
and is clearly above zero by 4,000. The onset epoch and the curve's form match Gu's
Figure 1(c) 2k curve.

**Level — not met.** The pre-registered criterion was "within ~10 absolute points of Gu's
approximate ~14–15%". We reached **4.0%**, a shortfall of **10–11 points** — on or just
outside the stated boundary. Recorded as **not met** rather than rounded in our favour.

## Causes: unresolved

We do not know why the level is low, and this note does not claim to.

Ruled out: conditioning. Gu's Figure 1 models are unconditional (the base model; conditional
variants appear later in his paper), so our `--cond=0` setting matches his and cannot
explain the gap.

Still open, none tested:

- **Sample count.** Gu evaluates 10,000 generated images per point; we evaluate 700. At
  4.0% that is 27 flagged samples, binomial SE ≈ 0.7 points — too small to explain a
  10-point gap on its own, but it makes our curve coarse.
- **Read-off error.** Gu states no numeric values for the 2k curve anywhere in the text;
  ~14–15% is eyeballed off the plot at ±2 points.
- **Unidentified setup difference** between this repo's EDM configuration and the one behind
  his Figure 1.

Anyone citing this should state 4.0% as our measured value and Gu's ~14–15% as an
approximate read-off, and should not present the pair as a successful reproduction.

## Secondary observation

The colour-invariant metric exceeds pixel by about 1.5x here (6.1% vs 4.0%). On our
DermaMNIST width-128 runs the same metric roughly doubled or tripled the pixel figure, so
CIFAR copies appear to be less colour-shifted than DermaMNIST ones.
