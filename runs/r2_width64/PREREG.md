# Pre-registration: width-64 control on our hardware

**Author:** Varun Chandra · **Date:** 2026-11-19 · **Branch:** `varun/r2-width128`
**Written before the run was launched.**

## Why this run exists

Our capacity claim rests on comparing our width-128 run (90.1% pixel / 98.4%
colour-invariant at epoch 4,000) against Cady's width-64 run (45.0% / 75.1%). Those two were
**not** a controlled pair:

- hers ran on **MPS** (Apple M4 Pro), ours on **CUDA** (RTX A5000) with TF32 matmuls;
- seed 42 does not produce the same stream across backends, so `torch.randperm`,
  `torch.randint` and `torch.randn_like` gave her run different batch orders, different
  timestep draws and different noise than ours.

So the honest description of that comparison is "two draws from the same training
distribution on different hardware", not "the same run with width changed". The 45 → 90 gap
is far too large to be seed noise, but the claim deserves a matched control.

This run is width 64 on **our** card with **our** launcher, making a strictly controlled
pair with `runs/r2_width128`: same machine, same TF32 setting, same RNG backend, same code
path, one variable.

## Design

Identical to `runs/r2_width128` in every respect — `configs/subset_2k_seed42.json`, seed 42,
batch 128, AdamW 1e-4 with 500-step warmup, grad clip 1.0, EMA 0.9999 with warmup,
linear-beta `DDPMScheduler` over 1,000 timesteps, eps-prediction MSE, 4,000 epochs, fp32
with TF32 via `tools/train_tf32.py`, checkpoints at
`100,250,500,750,1000,1500,2000,2500,3000,3500,4000` — with **one change**:

**`--base 64`**, giving `block_out_channels (64, 128, 128, 128)` and 8,953,859 parameters
against width 128's 35,749,891 (3.99x).

Scored afterwards with Cady's `memorization/ratio.py` unchanged under both metrics, 700
samples per checkpoint (100 per class, 1,000 denoising steps, sampling seed 0).

## Prediction

**This run lands close to Cady's width-64 numbers, and well below our width-128 run, at
every checkpoint from epoch 1,000 on.**

Concretely: within about 10 absolute points of her 45.0% pixel / 75.1% colour-invariant at
epoch 4,000, and below our 90.1% / 98.4% throughout.

## Success criterion

**Agreement with Cady's width-64 curve to within 10 absolute points at epoch 4,000 on both
metrics**, with the width-64 < width-128 ordering holding at every checkpoint from 1,000.

If it agrees, the capacity comparison becomes a controlled one and the hardware caveat can
be dropped from the writeup. If it lands far from hers, that tells us the MPS/CUDA
difference matters more than assumed, which would be a finding about the earlier comparison
rather than about capacity — and would need reporting either way.

## What this does not change

Our three width-128 runs were already strictly controlled against each other (same card,
same TF32, same seed, one variable each), so the schedule comparison — linear vs cosine vs
gap — does not depend on this run.
