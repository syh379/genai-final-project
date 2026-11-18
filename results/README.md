# Member 2 results

All runs: class-conditional `UNet2DModel` (9.0M params, 64 base channels), 1,000-step DDPM, AdamW 1e-4, EMA 0.9999, seed 42, Apple M4 Pro (MPS). Memorized = nearest training image is < 1/3 the distance of the second nearest. Pixel L2 is the metric from the proposal; colour-invariant L2 removes each image's mean colour first. Figures are made by `memorization/figures.py`.

## R2: linear baseline, 2k images, 4,000 epochs

700 samples per checkpoint (100 per class).

| Epoch | ≤750 | 1,000 | 1,500 | 2,000 | 2,500 | 3,000 | 3,500 | 4,000 |
|---|---|---|---|---|---|---|---|---|
| Pixel | 0% | 0.6% | 2.1% | 10.0% | 18.1% | 29.1% | 39.0% | 45.0% |
| Colour-invariant | 0% | 1.0% | 6.3% | 22.1% | 42.1% | 56.6% | 69.1% | 75.1% |
| Train images copied (pixel) | 0 | 4 | 15 | 60 | 113 | 159 | 211 | 237 / 2,000 |

![](figures/r2_memorization.png)

![](figures/r2_per_class.png)

![](figures/r2_samples_over_training.png)

## 70-image positive control: schedule comparison

140 samples per checkpoint (20 per class), 5,000 epochs, batch 70.

| Epoch | Linear | Cosine | Skip t=100–350 |
|---|---|---|---|
| 1,000 | 0% / 0% | 2.1% / 15.0% | 0% / 0% |
| 2,000 | 2.9% / 47.9% | 2.9% / 51.4% | 0.7% / 9.3% |
| 3,000 | 12.9% / 84.3% | 2.1% / 71.4% | 7.9% / 53.6% |
| 5,000 | 39.3% / 100% | 5.0% / 91.4% | 28.6% / 87.9% |

Each cell is pixel / colour-invariant. Cosine's low pixel score comes from colour-shifted copies, not less copying.

![](figures/pc70_schedules.png)

## Compute

| Run | Steps | Training | Sampling | s/step |
|---|---|---|---|---|
| R2 linear, 2k | 64,000 | 14.2 h | 4.5 h (11 × 700) | 0.80 |
| Control, linear | 5,000 | 0.55 h | 0.41 h (6 × 140) | 0.40 |
| Control, cosine | 5,000 | 1.12 h | 0.78 h (6 × 140) | 0.81 |
| Control, skip | 5,000 | 1.13 h | 0.78 h (6 × 140) | 0.81 |
| **Total** | | **17.0 h** | **6.5 h** | |

The cosine and skip runs shared the GPU, so they ran at half speed. R2 slowed down for a while when the laptop was on battery.
